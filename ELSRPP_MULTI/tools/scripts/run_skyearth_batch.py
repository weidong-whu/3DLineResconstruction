#!/usr/bin/env python3
"""Modular resumable batch runner for skyearth_city multi-block reconstruction + fusion (ELSRPP v10)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

DEFAULT_SCENES = [
    "03_Europe_PortCity",
    "02_Europe_RiverCity",
    "08_Xiangcun_Rural",
    "04_Europe_DanubeHill",
    "01_Shanghai",
    "06_HongKong",
    "05_NewYork",
    "07_Chongqing",
]

BLOCK_REQUIRED = ("spaceLines.txt", "elsrpp.obj", "line_observations.csv")
FUSED_REQUIRED = (
    "spaceLines_fused.txt",
    "elsrpp_fused.obj",
    "line_fusion_meta.npz",
    "line_fusion_members.npz",
    "fusion_summary.json",
)

_log_lock = threading.Lock()


def make_logger(log_file: Path):
    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        with _log_lock:
            print(line, flush=True)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
    return log


def valid_files(folder: Path, required: tuple[str, ...]) -> bool:
    return all((folder / r).exists() and (folder / r).stat().st_size > 0 for r in required)


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b""))


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path.anchor or path).free / (1024 ** 3)


def parse_summary(log_path: Path) -> tuple[str, str, str]:
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    omp = re.search(r"\[OpenMP\]\s+requested=(\d+)\s+active_threads=(\d+)", txt)
    filt = re.search(r"Final geometric filter:.*", txt)
    exp = re.search(r"Exported \d+ 3D lines.*", txt)
    prev = -1
    ooo = 0
    for mm in re.finditer(r"matched out (\d+)", txt):
        v = int(mm.group(1))
        if prev >= 0 and v < prev:
            ooo += 1
        prev = v
    omp_s = f"omp={omp.group(1)}/{omp.group(2)} ooo={ooo}" if omp else f"ooo={ooo}"
    return omp_s, filt.group(0) if filt else "", exp.group(0) if exp else ""


def read_nvm_cam_basenames(nvm_path: Path) -> list[str]:
    names: list[str] = []
    with nvm_path.open("r", encoding="utf-8", errors="ignore") as f:
        while not f.readline().startswith("NVM"):
            pass
        ln = f.readline().strip()
        while not ln:
            ln = f.readline().strip()
        nc = int(ln.split()[0])
        for _ in range(nc):
            raw = f.readline().split()[0]
            names.append(os.path.basename(raw.replace("\\", "/")))
    return names


def copy_lsd_into_cache(src_lsd: Path, dst_cache: Path, cache_lock: threading.Lock) -> int:
    if not src_lsd.exists():
        return 0
    moved = 0
    with cache_lock:
        dst_cache.mkdir(parents=True, exist_ok=True)
        for f in src_lsd.glob("*.bin"):
            m = src_lsd / (f.name + ".meta")
            if m.exists() and not (dst_cache / f.name).exists():
                shutil.copy2(f, dst_cache / f.name)
                shutil.copy2(m, dst_cache / m.name)
                moved += 1
    return moved


def run_scene(
    scene: str,
    src_root: Path,
    out_root: Path,
    exe: Path,
    fuse_bin: Path,
    budget: int,
    max_workers: int,
    max_img_size: int,
    max_line_num: int,
    min_free_gb: float,
    in_place: bool,
    log,
) -> None:
    t_scene0 = time.monotonic()
    scene_src = src_root / scene / "01_Aerial_Reconstruction"
    manifest = json.loads((scene_src / "LineCloud_Blocks" / "blocks_manifest.json").read_text(encoding="utf-8"))
    all_blocks = [b["block"] for b in manifest["blocks"]]
    images_dir = scene_src / "Images"

    scene_out = scene_src if in_place else (out_root / scene)
    blocks_out = scene_out / "LineCloud_Blocks"
    fused_out = scene_out / "LineCloud_Fused"
    shared_lsd = scene_out / "_lsd_cache_win"
    blocks_out.mkdir(parents=True, exist_ok=True)
    fused_out.mkdir(parents=True, exist_ok=True)
    cache_lock = threading.Lock()

    if (fused_out / "_done.ok").exists() and valid_files(fused_out, FUSED_REQUIRED):
        log(f"[SCENE SKIP] {scene} already fused and complete.")
        return

    pending = [
        b for b in all_blocks
        if not ((blocks_out / b / "_done.ok").exists() and valid_files(blocks_out / b, BLOCK_REQUIRED))
    ]
    log(f"[SCENE START] {scene}: pending={len(pending)}/{len(all_blocks)} free={free_gb(scene_out):.2f}GB")

    def run_block(bname: str, threads: int) -> dict:
        b_out = blocks_out / bname
        b_out.mkdir(parents=True, exist_ok=True)
        b_lsd = b_out / "lsd"
        b_lsd.mkdir(parents=True, exist_ok=True)
        nvm_path = scene_src / "LineCloud_Blocks" / bname / f"{bname}.nvm"

        seeded = 0
        with cache_lock:
            if shared_lsd.exists():
                for nm in read_nvm_cam_basenames(nvm_path):
                    sb = shared_lsd / f"{nm}.bin"
                    sm = shared_lsd / f"{nm}.bin.meta"
                    db = b_lsd / f"{nm}.bin"
                    dm = b_lsd / f"{nm}.bin.meta"
                    if sb.exists() and sm.exists() and not db.exists():
                        shutil.copy2(sb, db)
                        shutil.copy2(sm, dm)
                        seeded += 1

        cmd = [
            str(exe),
            "-i", str(images_dir),
            "-m", str(nvm_path),
            "-o", str(b_out),
            "-l", "lsd",
            "-s", str(max_img_size),
            "-n", str(max_line_num),
            "-t", str(threads),
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(threads)
        lp = b_out / "reconstruction.log"
        ep = b_out / "reconstruction.err.log"
        log(f"[BLOCK START] {scene}/{bname} threads={threads} seeded={seeded} free={free_gb(scene_out):.2f}GB")
        t0 = time.monotonic()
        with lp.open("w", encoding="utf-8") as fo, ep.open("w", encoding="utf-8") as fe:
            rc = subprocess.run(cmd, env=env, stdout=fo, stderr=fe).returncode
        dt = time.monotonic() - t0
        err_sz = ep.stat().st_size
        if rc != 0 or err_sz != 0 or not valid_files(b_out, BLOCK_REQUIRED):
            raise RuntimeError(f"{scene}/{bname} FAILED rc={rc} err_bytes={err_sz} ({ep})")

        moved = copy_lsd_into_cache(b_lsd, shared_lsd, cache_lock)
        shutil.rmtree(b_lsd, ignore_errors=True)

        stats = {
            "lines_3d": count_lines(b_out / "spaceLines.txt"),
            "observations_2d": max(0, count_lines(b_out / "line_observations.csv") - 1),
            "seconds": round(dt, 2),
        }
        (b_out / "_done.ok").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        omp_s, filt_s, exp_s = parse_summary(lp)
        log(f"[BLOCK DONE] {scene}/{bname} sec={dt:.1f} lines={stats['lines_3d']:,} moved_cache={moved} | {omp_s} | {exp_s}")
        log(f"             {filt_s}")
        return stats

    idx = 0
    while idx < len(pending):
        fg = free_gb(scene_out)
        if fg < min_free_gb:
            raise RuntimeError(f"Low disk space ({fg:.2f} GB < {min_free_gb:.1f} GB) before wave in {scene}")
        wave = pending[idx : idx + max_workers]
        idx += len(wave)
        wave_threads = min(14, max(4, budget // len(wave)))
        log(f"[WAVE] {scene}: {wave} x -t {wave_threads} (budget={budget}, free={fg:.2f}GB)")
        if len(wave) == 1:
            run_block(wave[0], wave_threads)
        else:
            with ThreadPoolExecutor(max_workers=len(wave)) as ex:
                futs = [ex.submit(run_block, b, wave_threads) for b in wave]
                for fut in as_completed(futs):
                    fut.result()

    blocks_map = {}
    raw_total = 0
    obs_total = 0
    for b in all_blocks:
        info = json.loads((blocks_out / b / "_done.ok").read_text(encoding="utf-8"))
        blocks_map[b] = info
        raw_total += int(info["lines_3d"])
        obs_total += int(info["observations_2d"])
    recon_summary = {
        "version": "v10_baseline",
        "scene": scene,
        "executable": str(exe),
        "params": f"-l lsd -s {max_img_size} -n {max_line_num}",
        "blocks_count": len(all_blocks),
        "raw_total_lines": raw_total,
        "total_observations_2d": obs_total,
        "blocks": blocks_map,
    }
    (blocks_out / "reconstruction_summary.json").write_text(json.dumps(recon_summary, indent=2) + "\n", encoding="utf-8")

    fuse_cmd = [str(fuse_bin), scene, str(fused_out)]
    for b in all_blocks:
        fuse_cmd.extend([b, str(blocks_out / b)])
    fuse_env = os.environ.copy()
    fuse_env["OMP_NUM_THREADS"] = str(max(1, budget))
    log(f"[FUSE START] {scene}...")
    t0 = time.monotonic()
    subprocess.run(fuse_cmd, env=fuse_env, check=True)
    if not valid_files(fused_out, FUSED_REQUIRED):
        raise RuntimeError(f"Fused outputs missing/empty for {scene}")
    (fused_out / "_done.ok").write_text(
        json.dumps({"scene": scene, "seconds": round(time.monotonic() - t_scene0, 2)}, indent=2) + "\n",
        encoding="utf-8",
    )
    if shared_lsd.exists():
        shutil.rmtree(shared_lsd, ignore_errors=True)
        log(f"[CLEANUP] Removed {shared_lsd} (free={free_gb(scene_out):.2f}GB)")
    fs = json.loads((fused_out / "fusion_summary.json").read_text(encoding="utf-8"))
    log(
        f"[SCENE DONE] {scene}: raw={fs['raw_total_lines']:,} fused={fs['fused_total_lines']:,} "
        f"red={fs['reduction_pct']:.2f}% fuse_sec={time.monotonic()-t0:.1f} scene_sec={time.monotonic()-t_scene0:.1f}"
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Batch-reconstruct and fuse skyearth_city scenes using ELSRPP v10.")
    ap.add_argument("--src-root", type=Path, default=Path(r"F:\skyearth_city"))
    ap.add_argument("--out-root", type=Path, default=Path(r"F:\skyearth_city_linecloud_v10"))
    ap.add_argument("--in-place", action="store_true", help="Write directly into <src-root>/<scene>/01_Aerial_Reconstruction.")
    ap.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES)
    ap.add_argument("--exe", type=Path, default=repo_root / "build" / "photoscan" / "Release" / "PhotoScanNVM.exe")
    ap.add_argument("--fuse-bin", type=Path, default=repo_root / "build" / "tools" / "fuse_blocks" / "Release" / "fuse_blocks.exe")
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-image-size", type=int, default=9000)
    ap.add_argument("--max-line-num", type=int, default=10000)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    args = ap.parse_args()

    log_file = (args.src_root if args.in_place else args.out_root) / "batch_v10.log"
    log = make_logger(log_file)
    t0 = time.monotonic()
    log(f"=== ELSRPP v10 BATCH START scenes={args.scenes} budget={args.budget} workers={args.workers} in_place={args.in_place} ===")
    for scene in args.scenes:
        run_scene(
            scene=scene,
            src_root=args.src_root,
            out_root=args.out_root,
            exe=args.exe,
            fuse_bin=args.fuse_bin,
            budget=args.budget,
            max_workers=args.workers,
            max_img_size=args.max_image_size,
            max_line_num=args.max_line_num,
            min_free_gb=args.min_free_gb,
            in_place=args.in_place,
            log=log,
        )
    log(f"=== ELSRPP v10 BATCH COMPLETE in {time.monotonic()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
