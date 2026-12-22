#!/usr/bin/env python3
"""Official CLI runner for UAVD4L 3D line reconstruction using the frozen ELSRPP v10 baseline."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ws_root = repo_root.parent

    ap = argparse.ArgumentParser(description="Run UAVD4L reconstruction with ELSRPP v10.")
    ap.add_argument("--images", type=Path, default=Path(r"F:\data_ori\location\lod2loc\dataset_upload\UAVD4L-LoD\inTraj\Query_image"))
    ap.add_argument("--nvm", type=Path, default=ws_root / "data" / "uavd4l" / "intraj_photoscan.nvm")
    ap.add_argument("--calibration", type=Path, default=Path(r"F:\data_processed\UAVD4L\uvad4l_in.xml"))
    ap.add_argument("--out", type=Path, default=ws_root / "result" / "lod2loc_intraj_v10")
    ap.add_argument("--exe", type=Path, default=repo_root / "build" / "photoscan" / "Release" / "PhotoScanNVM.exe")
    ap.add_argument("--line-method", default="lsd")
    ap.add_argument("--max-image-size", type=int, default=9000)
    ap.add_argument("--max-line-num", type=int, default=10000)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.exe),
        "-i", str(args.images),
        "-m", str(args.nvm),
        "-c", str(args.calibration),
        "-o", str(args.out),
        "-l", args.line_method,
        "-s", str(args.max_image_size),
        "-n", str(args.max_line_num),
        "-t", str(args.threads),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    lp = args.out / "reconstruction.log"
    ep = args.out / "reconstruction.err.log"

    print(f"[UAVD4L v10] Running: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    with lp.open("w", encoding="utf-8") as fo, ep.open("w", encoding="utf-8") as fe:
        rc = subprocess.run(cmd, env=env, stdout=fo, stderr=fe).returncode
    dt = time.monotonic() - t0
    if rc != 0:
        raise SystemExit(f"UAVD4L v10 failed with rc={rc}; see {ep}")
    print(f"[UAVD4L v10] Done in {dt:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
