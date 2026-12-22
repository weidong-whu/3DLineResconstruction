#!/usr/bin/env python3
"""Quantitative evaluator for skyearth_city fused line clouds and UAVD4L building ROIs (uses cv2.flann)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SCENES = [
    "01_Shanghai",
    "02_Europe_RiverCity",
    "03_Europe_PortCity",
    "04_Europe_DanubeHill",
    "05_NewYork",
    "06_HongKong",
    "07_Chongqing",
    "08_Xiangcun_Rural",
]

UAVD4L_ROIS = {
    "BldgB_roof": (3.2, 5.5, 13.8, 15.2, 1.35, 1.95),
    "BldgC_roof": (13.5, 14.8, 15.0, 16.0, 0.10, 0.85),
    "BldgD_roof": (-8.6, -7.4, 5.5, 6.75, 0.45, 1.25),
}
UAVD4L_SUB_A = {
    "BldgA_all": (-18.2, -15.8, -5.8, -3.2, -0.5, 1.60),
    "BldgA_skylight": (-17.4, -16.4, -5.4, -4.6, 0.0, 0.70),
}


def load_nvm_points(nvm_path: Path) -> np.ndarray:
    pts: list[list[float]] = []
    with nvm_path.open("r", encoding="utf-8", errors="ignore") as f:
        while not f.readline().startswith("NVM"):
            pass
        ln = f.readline().strip()
        while not ln:
            ln = f.readline().strip()
        nc = int(ln.split()[0])
        for _ in range(nc):
            f.readline()
        ln = f.readline().strip()
        while not ln:
            ln = f.readline().strip()
        npt = int(ln.split()[0])
        for _ in range(npt):
            sp = f.readline().split(None, 3)
            pts.append([float(sp[0]), float(sp[1]), float(sp[2])])
    return np.array(pts, dtype=np.float64)


def eval_skyearth(root: Path, scenes: list[str], use_dataset_layout: bool) -> None:
    print(f"{'Scene':<22} {'FusedLines':>11} {'VERT>=60':>10} {'VERT%':>7} {'EDGE5%':>7} {'Dedup%':>7}")
    total = 0
    for scene in scenes:
        fd = (root / scene / "01_Aerial_Reconstruction" / "LineCloud_Fused") if use_dataset_layout else (root / scene / "LineCloud_Fused")
        lines_p = fd / "spaceLines_fused.txt"
        sum_p = fd / "fusion_summary.json"
        arr = np.loadtxt(lines_p, dtype=np.float64, usecols=(0, 1, 2, 3, 4, 5))
        m = 0.5 * (arr[:, :3] + arr[:, 3:6])
        v = arr[:, 3:6] - arr[:, :3]
        ln = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
        vert = (np.abs(v[:, 2]) / ln) >= math.sin(math.radians(60.0))
        x0, x1 = np.percentile(m[:, 0], [0.5, 99.5])
        y0, y1 = np.percentile(m[:, 1], [0.5, 99.5])
        dx = max(float(x1 - x0), 1e-9)
        dy = max(float(y1 - y0), 1e-9)
        e5 = (m[:, 0] < x0 + 0.05 * dx) | (m[:, 0] > x1 - 0.05 * dx) | (m[:, 1] < y0 + 0.05 * dy) | (m[:, 1] > y1 - 0.05 * dy)
        dedup = json.loads(sum_p.read_text(encoding="utf-8")).get("reduction_pct", 0.0) if sum_p.exists() else 0.0
        total += len(arr)
        print(f"{scene:<22} {len(arr):>11,} {int(vert.sum()):>10,} {100.0*vert.mean():>6.1f}% {100.0*e5.mean():>6.1f}% {dedup:>6.2f}%")
    print(f"{'TOTAL':<22} {total:>11,}")


def eval_uavd4l(result_dir: Path, nvm_path: Path) -> None:
    pts = load_nvm_points(nvm_path)
    n_up = np.array([-0.003, 0.6859, 0.7276])
    n_up /= np.linalg.norm(n_up)
    u_ax = np.array([1.0, 0.0, 0.0])
    u_ax -= np.dot(u_ax, n_up) * n_up
    u_ax /= np.linalg.norm(u_ax)
    v_ax = np.cross(n_up, u_ax)
    sfm_mean = pts[::4].mean(axis=0)

    def to_uvh(x: np.ndarray) -> np.ndarray:
        d = x - sfm_mean
        return np.stack([d @ u_ax, d @ v_ax, d @ n_up], axis=-1)

    sfm_uvh = to_uvh(pts[::4])
    l3d = np.loadtxt(result_dir / "spaceLines.txt", dtype=np.float64)[:, :6]
    dv = l3d[:, 3:6] - l3d[:, :3]
    dv_n = np.maximum(np.linalg.norm(dv, axis=1), 1e-9)
    vert60 = int((np.abs(dv @ n_up) / dv_n >= math.sin(math.radians(60.0))).sum())
    muvh = to_uvh(0.5 * (l3d[:, :3] + l3d[:, 3:6]))

    print(f"UAVD4L ({result_dir}): N={len(l3d):,}, vert>=60={vert60:,}")
    for rn, (u0, u1, v0, v1, h0, h1) in UAVD4L_ROIS.items():
        sm = (sfm_uvh[:, 0] >= u0 - 0.2) & (sfm_uvh[:, 0] <= u1 + 0.2) & (sfm_uvh[:, 1] >= v0 - 0.2) & (sfm_uvh[:, 1] <= v1 + 0.2) & (sfm_uvh[:, 2] >= h0 - 0.2) & (sfm_uvh[:, 2] <= h1 + 0.2)
        lm = (muvh[:, 0] >= u0) & (muvh[:, 0] <= u1) & (muvh[:, 1] >= v0) & (muvh[:, 1] <= v1) & (muvh[:, 2] >= h0) & (muvh[:, 2] <= h1)
        rs = sfm_uvh[sm]
        q = muvh[lm]
        if len(q) == 0 or len(rs) < 10:
            print(f"  {rn:<14}: insufficient points")
            continue
        ut = cv2.flann.Index()
        ut.build(np.ascontiguousarray(rs[:, :2], dtype=np.float32), dict(algorithm=1, trees=2))
        idx, _ = ut.knnSearch(np.ascontiguousarray(q[:, :2], dtype=np.float32), min(25, len(rs)), params=dict(checks=32))
        dhs = []
        for k in range(len(q)):
            nb = rs[idx[k]]
            A = np.column_stack([nb[:, 0], nb[:, 1], np.ones(len(nb))])
            y = nb[:, 2]
            w = np.ones(len(y))
            for _ in range(4):
                c, _, _, _ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
                res = np.abs(y - A @ c)
                w = 1.0 / np.maximum(1.0, res / (1.5 * (np.median(res) + 1e-6)))
            dhs.append(abs(q[k, 2] - (c[0] * q[k, 0] + c[1] * q[k, 1] + c[2])) / math.sqrt(1.0 + c[0] ** 2 + c[1] ** 2))
        ad = np.array(dhs)
        print(f"  {rn:<14}: N={len(ad):4d} p50={np.median(ad):.4f} >0.04: {(ad>0.04).sum():3d} ({100*(ad>0.04).mean():4.1f}%) >0.08: {(ad>0.08).sum():3d} ({100*(ad>0.08).mean():4.1f}%)")
    for rn, (u0, u1, v0, v1, h0, h1) in UAVD4L_SUB_A.items():
        cnt = int(((muvh[:, 0] >= u0) & (muvh[:, 0] <= u1) & (muvh[:, 1] >= v0) & (muvh[:, 1] <= v1) & (muvh[:, 2] >= h0) & (muvh[:, 2] <= h1)).sum())
        print(f"  {rn:<14}: N={cnt:4d}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ELSRPP v10 outputs.")
    sub = ap.add_subparsers(dest="mode", required=True)

    ps = sub.add_parser("skyearth", help="Evaluate fused skyearth_city scenes.")
    ps.add_argument("--root", type=Path, default=Path(r"F:\skyearth_city"))
    ps.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES)
    ps.add_argument("--flat-layout", action="store_true", help="Use <root>/<scene>/LineCloud_Fused instead of dataset layout.")

    pu = sub.add_parser("uavd4l", help="Evaluate UAVD4L building roof/skylight ROIs.")
    pu.add_argument("--result-dir", type=Path, required=True)
    pu.add_argument("--nvm", type=Path, required=True)

    args = ap.parse_args()
    if args.mode == "skyearth":
        eval_skyearth(args.root, args.scenes, use_dataset_layout=not args.flat_layout)
    else:
        eval_uavd4l(args.result_dir, args.nvm)


if __name__ == "__main__":
    main()
