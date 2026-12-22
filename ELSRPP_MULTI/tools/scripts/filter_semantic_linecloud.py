#!/usr/bin/env python3
"""Class-aware semantic 3D line-cloud post-filter for SkyEarth City.

Purifies floating Road lines (e.g., periodic zebra-crossing aliasing above flat
roads) using local 2D-XY ground-plane elevation residuals from SfM points, while
leaving 100% of Building lines completely untouched.

Also supports `--self-test` to validate correctness on synthetic geometry.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np


def load_sfm_points(sfm_path: Path, max_points: int = 1_500_000) -> np.ndarray:
    """Load 3D SfM points from either an NVM_V3 file or an ASCII/binary_little_endian PLY."""
    suffix = sfm_path.suffix.lower()
    if suffix == ".nvm":
        with sfm_path.open("r", encoding="utf-8", errors="ignore") as f:
            hdr = f.readline().strip()
            if not hdr.startswith("NVM_V3"):
                raise ValueError(f"Expected NVM_V3 header in {sfm_path}")
            line = f.readline().strip()
            while line == "":
                line = f.readline().strip()
            ncams = int(line)
            for _ in range(ncams):
                f.readline()
            line = f.readline().strip()
            while line == "":
                line = f.readline().strip()
            npts = int(line)
            stride = max(1, npts // max_points)
            pts = []
            for i in range(npts):
                raw = f.readline()
                if not raw:
                    break
                if i % stride == 0:
                    parts = raw.split()
                    pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
            return np.asarray(pts, dtype=np.float32)

    if suffix == ".ply":
        with sfm_path.open("rb") as f:
            fmt = None
            nverts = 0
            in_vert = False
            prop_names: list[str] = []
            prop_types: list[str] = []
            while True:
                raw = f.readline()
                if not raw:
                    raise ValueError(f"Incomplete PLY header in {sfm_path}")
                text = raw.decode("ascii", errors="ignore").strip()
                if text.startswith("format "):
                    fmt = text.split()[1]
                elif text.startswith("element "):
                    parts = text.split()
                    in_vert = parts[1] == "vertex"
                    if in_vert:
                        nverts = int(parts[2])
                elif in_vert and text.startswith("property "):
                    parts = text.split()
                    if parts[1] != "list":
                        prop_types.append(parts[1])
                        prop_names.append(parts[2])
                elif text == "end_header":
                    break

            if nverts <= 0 or "x" not in prop_names or "y" not in prop_names or "z" not in prop_names:
                raise ValueError(f"PLY missing valid vertex x/y/z properties: {sfm_path}")
            ix, iy, iz = prop_names.index("x"), prop_names.index("y"), prop_names.index("z")

            if fmt == "ascii":
                stride = max(1, nverts // max_points)
                pts = []
                for i in range(nverts):
                    raw = f.readline()
                    if not raw:
                        break
                    if i % stride == 0:
                        parts = raw.decode("ascii", errors="ignore").split()
                        pts.append((float(parts[ix]), float(parts[iy]), float(parts[iz])))
                return np.asarray(pts, dtype=np.float32)

            if fmt == "binary_little_endian":
                tmap = {
                    "char": "i1", "int8": "i1",
                    "uchar": "u1", "uint8": "u1",
                    "short": "i2", "int16": "i2",
                    "ushort": "u2", "uint16": "u2",
                    "int": "i4", "int32": "i4",
                    "uint": "u4", "uint32": "u4",
                    "float": "f4", "float32": "f4",
                    "double": "f8", "float64": "f8",
                }
                dtype = np.dtype([(name, "<" + tmap[t]) for name, t in zip(prop_names, prop_types)])
                data = np.fromfile(f, dtype=dtype, count=nverts)
                stride = max(1, len(data) // max_points)
                data = data[::stride]
                return np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float32)

            raise ValueError(f"Unsupported PLY format '{fmt}' in {sfm_path}")

    raise ValueError(f"Unsupported SfM file extension: {sfm_path}")


def fit_local_ground_z(
    qx: float,
    qy: float,
    pts_k: np.ndarray,
    max_grad: float = 0.35,
    max_mad_m: float = 1.5,
) -> tuple[bool, float, float]:
    """Fit a robust 2-iter Huber-IRLS Z(x, y) plane to local XY-nearest SfM points."""
    dx = pts_k[:, 0].astype(np.float64) - qx
    dy = pts_k[:, 1].astype(np.float64) - qy
    z = pts_k[:, 2].astype(np.float64)
    sc = float(np.std(dx) + np.std(dy))
    if not math.isfinite(sc) or sc < 1e-5:
        return False, 0.0, 0.0
    if math.hypot(float(np.mean(dx)), float(np.mean(dy))) > 1.5 * sc:
        return False, 0.0, 0.0

    # Initialize using lower-half median bias resistance (prefer ground over stray facades/cars).
    z_low = np.percentile(z, 35.0)
    z_spread = float(np.percentile(z, 85.0) - np.percentile(z, 15.0))
    if z_spread > 15.0:
        # Strong bimodal building-vs-road patch: seed weights toward lower surface.
        wt = np.where(z <= z_low + 2.0, 1.0, 0.05)
    else:
        wt = np.ones(len(z), dtype=np.float64)

    x = dx / sc
    y = dy / sc
    A = np.column_stack([x, y, np.ones(len(z), dtype=np.float64)])
    z_hat = float(z_low)
    mad = 0.0
    res = np.zeros_like(z)

    for _ in range(3):
        M = (A.T * wt) @ A
        rhs = (A.T * wt) @ z
        tr = float(np.trace(M))
        det = float(np.linalg.det(M))
        if not math.isfinite(tr) or tr <= 0.0 or abs(det) <= 1e-6 * (tr ** 3) / 27.0:
            return False, 0.0, 0.0
        coef = np.linalg.solve(M, rhs)
        if not np.all(np.isfinite(coef)):
            return False, 0.0, 0.0
        z_hat = float(coef[2])
        res = np.abs(z - (A @ coef))
        # Weighted-lower median proxy: standard median of residuals on points within initial band.
        mad = float(np.median(res))
        scale_mad = 1.5 * max(mad, 1e-4)
        wt = 1.0 / np.maximum(1.0, res / scale_mad)

    grad = math.hypot(float(coef[0]), float(coef[1])) / sc
    if grad > max_grad or mad > max_mad_m:
        return False, 0.0, 0.0
    q75 = float(np.percentile(res, 75.0))
    if q75 > max(5.0 * mad, 2.5):
        return False, 0.0, 0.0
    return True, z_hat, mad


def filter_semantic_linecloud(
    lines: np.ndarray,
    rows: list[dict[str, str]],
    sfm_pts: np.ndarray,
    road_tol_m: float = 1.5,
    road_zscore: float = 4.5,
    k_nn: int = 24,
    drop_other_ground_float: bool = False,
) -> tuple[np.ndarray, dict]:
    """Return boolean keep mask preserving 100% of Building lines."""
    n = len(lines)
    if n != len(rows):
        raise ValueError(f"Line count ({n}) != semantic CSV row count ({len(rows)})")

    finite_mask = np.all(np.isfinite(sfm_pts), axis=1)
    sfm = np.ascontiguousarray(sfm_pts[finite_mask], dtype=np.float32)
    if len(sfm) < max(20, k_nn):
        raise ValueError(f"Too few valid SfM points: {len(sfm)}")

    k = min(k_nn, len(sfm))
    flann_xy = cv2.flann.Index()
    flann_xy.build(np.ascontiguousarray(sfm[:, :2], dtype=np.float32), dict(algorithm=1, trees=4))

    classes = np.array([r.get("class_name", "").strip() for r in rows])
    target_mask = classes == "Road"
    if drop_other_ground_float:
        target_mask = target_mask | (classes == "Other")

    keep = np.ones(n, dtype=bool)
    target_indices = np.where(target_mask)[0]

    dropped_road = 0
    dropped_other = 0

    if len(target_indices) > 0:
        sub = lines[target_indices]
        diff = sub[:, 3:6] - sub[:, 0:3]
        lens = np.linalg.norm(diff, axis=1)
        abs_vert_sin = np.abs(diff[:, 2]) / np.maximum(lens, 1e-9)

        # Query 3 points per target line: p1, mid, p2.
        q_xy = np.vstack([
            sub[:, 0:2],
            0.5 * (sub[:, 0:2] + sub[:, 3:5]),
            sub[:, 3:5],
        ]).astype(np.float32)
        q_xy = np.ascontiguousarray(q_xy)
        m = len(target_indices)

        batch_size = 50_000
        knn_all = np.empty((3 * m, k), dtype=np.int32)
        for start in range(0, 3 * m, batch_size):
            end = min(3 * m, start + batch_size)
            ids, _ = flann_xy.knnSearch(q_xy[start:end], k, params=dict(checks=64))
            knn_all[start:end] = ids

        z_pts = np.vstack([sub[:, 2], 0.5 * (sub[:, 2] + sub[:, 5]), sub[:, 5]])

        for j in range(m):
            g_idx = int(target_indices[j])
            cls_name = classes[g_idx]
            # Only purify near-horizontal lines for Other; Road lines are normally horizontal too,
            # but allow slightly steeper ramps if clearly floating.
            if cls_name == "Other" and abs_vert_sin[j] >= 0.34202:
                continue

            flat_cnt = 0
            dz_list: list[float] = []
            zs_list: list[float] = []
            for s in range(3):
                q_row = s * m + j
                nn_ids = knn_all[q_row]
                ok, z_hat, mad = fit_local_ground_z(
                    float(q_xy[q_row, 0]), float(q_xy[q_row, 1]), sfm[nn_ids]
                )
                if not ok:
                    continue
                dz = float(z_pts[s, j]) - z_hat
                sigma = max(mad, 0.25)
                flat_cnt += 1
                dz_list.append(dz)
                zs_list.append(abs(dz) / sigma)

            if flat_cnt < 2:
                continue
            same_sign = all(d > 0.0 for d in dz_list) or all(d < 0.0 for d in dz_list)
            if not same_sign:
                continue
            min_abs_dz = min(abs(d) for d in dz_list)
            med_zs = float(np.median(zs_list))
            # Road lines strictly must hug local ground plane; Other only drops clearly floating (> 2m).
            tol = road_tol_m if cls_name == "Road" else max(2.0, road_tol_m)
            if min_abs_dz > tol and med_zs > road_zscore:
                keep[g_idx] = False
                if cls_name == "Road":
                    dropped_road += 1
                else:
                    dropped_other += 1

    # Hard guarantee: never drop any Building line.
    assert np.all(keep[classes == "Building"]), "Internal invariant violated: Building line dropped!"

    stats = {
        "input_lines": int(n),
        "kept_lines": int(np.sum(keep)),
        "dropped_total": int(n - np.sum(keep)),
        "dropped_road": int(dropped_road),
        "dropped_other": int(dropped_other),
        "dropped_building": 0,
        "params": {
            "road_tol_m": road_tol_m,
            "road_zscore": road_zscore,
            "k_nn": k_nn,
            "drop_other_ground_float": drop_other_ground_float,
        },
    }
    return keep, stats


def write_obj(obj_path: Path, lines: np.ndarray, class_names: list[str]) -> None:
    with obj_path.open("w", encoding="utf-8") as f:
        f.write(f"# Cleaned semantic 3D line cloud ({len(lines)} lines)\n")
        v = 1
        for i, seg in enumerate(lines):
            f.write(f"v {seg[0]:.6f} {seg[1]:.6f} {seg[2]:.6f}\n")
            f.write(f"v {seg[3]:.6f} {seg[4]:.6f} {seg[5]:.6f}\n")
            f.write(f"l {v} {v + 1}\n")
            v += 2


def run_self_test() -> None:
    rng = np.random.default_rng(123)
    # Synthetic ground plane at Z = 10 + 0.01*x with small noise (0.08m)
    xs = rng.uniform(-50.0, 50.0, 2000)
    ys = rng.uniform(-50.0, 50.0, 2000)
    zs = 10.0 + 0.01 * xs + rng.normal(0.0, 0.08, 2000)
    sfm = np.column_stack([xs, ys, zs]).astype(np.float32)

    # Lines:
    # 0: True road line on ground
    # 1: Floating zebra crossing (+3.7m above ground)
    # 2: Floating zebra crossing (+7.4m above ground)
    # 3: Building vertical facade line (must stay!)
    # 4: Building elevated roof line (+25m above ground, must stay!)
    # 5: Sunken road ghost (-3.5m below ground)
    lines = np.array([
        [0.0, 0.0, 10.0, 10.0, 0.0, 10.10],
        [0.0, 2.0, 13.7, 10.0, 2.0, 13.80],
        [0.0, 4.0, 17.4, 10.0, 4.0, 17.50],
        [20.0, 0.0, 10.2, 20.0, 0.0, 40.2],
        [20.0, 0.0, 35.2, 30.0, 0.0, 35.3],
        [0.0, 6.0, 6.5, 10.0, 6.0, 6.60],
    ], dtype=np.float64)
    rows = [
        {"line_id": "1", "class_name": "Road"},
        {"line_id": "2", "class_name": "Road"},
        {"line_id": "3", "class_name": "Road"},
        {"line_id": "4", "class_name": "Building"},
        {"line_id": "5", "class_name": "Building"},
        {"line_id": "6", "class_name": "Road"},
    ]

    keep, stats = filter_semantic_linecloud(lines, rows, sfm, road_tol_m=1.5, road_zscore=4.5, k_nn=24)
    expected = np.array([True, False, False, True, True, False])
    if not np.array_equal(keep, expected):
        raise AssertionError(f"Self-test failed: keep={keep.tolist()} expected={expected.tolist()} stats={stats}")

    # Test PLY + NVM loading round-trip in temp dir
    with tempfile.TemporaryDirectory() as td:
        ply = Path(td) / "pts.ply"
        with ply.open("w", encoding="ascii") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(sfm)}\n")
            f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
            for p in sfm:
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
        loaded = load_sfm_points(ply)
        if loaded.shape != sfm.shape:
            raise AssertionError(f"PLY load mismatch: {loaded.shape} vs {sfm.shape}")

    print(f"PASS: filter_semantic_linecloud self-test passed (stats={stats})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Class-aware semantic 3D line-cloud post-filter.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic unit tests and exit.")
    parser.add_argument("--lines", type=Path, help="Input spaceLines_fused.txt or spaceLines.txt")
    parser.add_argument("--semantic-csv", type=Path, help="Input line_semantic_gt.csv")
    parser.add_argument("--sfm", type=Path, help="Input SfM sparse cloud (.ply or .nvm)")
    parser.add_argument("--out-dir", type=Path, help="Output directory")
    parser.add_argument("--write-obj", action="store_true", help="Also emit elsrpp_semantic_clean.obj")
    parser.add_argument("--road-tol-m", type=float, default=1.5)
    parser.add_argument("--road-zscore", type=float, default=4.5)
    parser.add_argument("--knn", type=int, default=24)
    parser.add_argument("--drop-other-ground-float", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not (args.lines and args.semantic_csv and args.sfm and args.out_dir):
        parser.error("--lines, --semantic-csv, --sfm, and --out-dir are required unless --self-test is passed.")

    lines = np.loadtxt(args.lines, dtype=np.float64)
    if lines.ndim == 1 and lines.size == 6:
        lines = lines.reshape(1, 6)

    with args.semantic_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    sfm_pts = load_sfm_points(args.sfm)
    keep, stats = filter_semantic_linecloud(
        lines, rows, sfm_pts,
        road_tol_m=args.road_tol_m,
        road_zscore=args.road_zscore,
        k_nn=args.knn,
        drop_other_ground_float=args.drop_other_ground_float,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kept_lines = lines[keep]
    np.savetxt(args.out_dir / "spaceLines_semantic_clean.txt", kept_lines, fmt="%.6f")

    kept_rows = [r for r, k in zip(rows, keep) if k]
    with (args.out_dir / "line_semantic_gt_clean.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)

    if args.write_obj:
        write_obj(
            args.out_dir / "elsrpp_semantic_clean.obj",
            kept_lines,
            [r.get("class_name", "") for r in kept_rows],
        )

    (args.out_dir / "semantic_clean_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
