# 3DLineResconstruction (`ELSRPP_V2`)

> **Version Note**: This version (branch `ELSRPP_V2`) fixes bugs present in the original release and introduces several scene-adaptive strategies, achieving higher 3D line reconstruction accuracy with fewer erroneous line segments.

This repository is an enhanced release based on [weidong-whu/3DLineResconstruction](https://github.com/weidong-whu/3DLineResconstruction). It covers 2D line segment extraction with caching, two-view matching (supporting `--top-k`), triangulation, multi-view clustering, modular geometric filtering, cross-block line cloud fusion, and companion scripts for batch processing, evaluation, and semantic post-filtering.

---

## Key Improvements

1. **Bug Fixes & Stability**
   - Improved numerical robustness for large-coordinate scenes, zero-length/divide-by-zero/NaN handling, and 32-bit index safety;
   - Fixed multi-core OpenMP scaling (added `-t / --threads`, fixed `cv::setNumThreads(1)` and `omp_set_dynamic(0)`, and removed console logging lock contention);
   - Added `CameraCalibration` supporting Metashape XML / JSON intrinsics parsing and Newton-Raphson undistortion (with automatic splitting for curved distorted segments);
   - Fixed clipping of tall buildings near survey boundaries by adaptively incorporating `0.0005 / 0.9995` quantile bounds;
   - Cleaned up CMake configuration: unified project name `3DLineReconstruction`, added `BUILD_LEGACY_TARGETS`, `BUILD_TOOLS`, and `BUILD_TESTING` options, dynamically copied version-matched OpenCV world DLLs on Windows, and removed redundant OpenMP linkage.

2. **Scene-Adaptive Geometric Filtering (`ELSRPP/include/geom_filter/`)**
   - `BoundsAndCamera.h`: scale-invariant adaptive bounding box, focal-normalized depth scaling, and view-direction compatibility checks;
   - `SupportAndReproj.h`: tiered projection-plane support (`planeSupportTier`) and strict two-plane interior gating (`shouldRejectTwoPlaneInterior`)—preserving pure near-nadir strips and low-overlap boundaries while rejecting weak two-plane tracks inside high-overlap multi-angle interiors—along with 2D line reprojection error and `sfm_support` checks;
   - `DepthPlaneFilter.h`: sparsity-aware inverse-depth Huber-IRLS local plane fitting with foreground discontinuity protection (`secondMaxRes`)—keeping tight constraints on dense roofs while falling back to full untrimmed envelopes on sparse aerial SfM so low buildings and facades are preserved;
   - `HorizontalSurfaceFilter.h`: 3D local horizontal-surface consistency filter with altitude-capped adaptive thresholds and robust `q90` estimation to suppress floating zebra crossings and periodic-roof ghosts without affecting facades.

3. **Cross-Block Fusion & Utility Scripts (`tools/`)**
   - `tools/fuse_blocks/`: C++17 + OpenMP cross-block duplicate line fusion tool (`fuse_blocks`);
   - `tools/scripts/run_skyearth_batch.py`: resumable multi-scene block reconstruction and fusion runner (with basename-based LSD cache reuse);
   - `tools/scripts/run_uavd4l.py`: one-command CLI runner for calibrated UAVD4L aerial imagery;
   - `tools/scripts/evaluate_linecloud.py`: quantitative evaluation script (using `cv2.flann`);
   - `tools/scripts/filter_semantic_linecloud.py`: class-aware semantic cleanup script (filters floating `Road` lines while preserving `Building`).

---

## Directory Layout

```text
.
├── CMakeLists.txt
├── ELSRPP/
│   ├── include/
│   │   ├── GeomFilter.h                     # Umbrella header (backward compatible)
│   │   └── geom_filter/                     # 4 cohesive filtering modules
│   │       ├── BoundsAndCamera.h
│   │       ├── SupportAndReproj.h
│   │       ├── DepthPlaneFilter.h
│   │       └── HorizontalSurfaceFilter.h
│   └── src/                                 # Matching, sweep, clustering, and calibration
├── photoscan/                               # PhotoScan / Metashape NVM_V3 entry point and unit tests
├── visualSFM/                               # VisualSfM NVM entry point (VSFM)
├── pixel4D/                                 # Pix4D entry point (pixel4d)
└── tools/
    ├── fuse_blocks/                         # Cross-block fusion tool (CMake + OpenMP)
    └── scripts/                             # Python batch, evaluation, and semantic cleanup scripts
```

---

## Requirements

- **Compiler & Build System**: CMake >= 3.15, C++17 compiler with OpenMP support (Windows: Visual Studio 2022; Linux: GCC >= 9 or Clang >= 10)
- **C++ Dependencies**:
  - OpenCV 4.x
  - Eigen3
  - NLopt
  - Boost (`filesystem`, `math`)
  - TCLAP (header-only)
  - OpenMP
- **Python Dependencies** (optional, for `tools/scripts/` only): Python 3.9+, `numpy`, `opencv-python`

---

## Build & Verification

### CMake Options

| Option | Default | Description |
| --- | --- | --- |
| `BUILD_LEGACY_TARGETS` | `ON` | Build `VSFM` and `pixel4d` executables |
| `BUILD_TOOLS` | `ON` | Build the cross-block fusion tool `fuse_blocks` |
| `BUILD_TESTING` | `ON` | Register unit check targets under `photoscan/tests/` |

### Windows x64 (Visual Studio 2022 + vcpkg)

```powershell
# 1. Install dependencies (skip if already installed)
$vcpkgRoot = "C:\src\vcpkg"
& (Join-Path $vcpkgRoot "vcpkg.exe") install opencv4 eigen3 nlopt boost-filesystem boost-math tclap --triplet x64-windows

# 2. Configure (pass -DOpenCV_DIR="<opencv>/build/x64/vc15/lib" if using prebuilt OpenCV)
$toolchain = Join-Path $vcpkgRoot "scripts\buildsystems\vcpkg.cmake"
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DBUILD_LEGACY_TARGETS=ON -DBUILD_TOOLS=ON -DBUILD_TESTING=ON `
  "-DCMAKE_TOOLCHAIN_FILE=$toolchain" `
  "-DVCPKG_TARGET_TRIPLET=x64-windows"

# 3. Build Release (--parallel 1 is recommended on MSVC to avoid occasional ICE)
cmake --build build --config Release `
  --target PhotoScanNVM VSFM pixel4d fuse_blocks BoundedRasterCheck LineExportCheck PairTopKCheck SafetyCheck CalibrationCheck GeomFilterCheck `
  --parallel 1
```

### Linux (Ubuntu/Debian)

```bash
sudo apt install cmake build-essential libopencv-dev libeigen3-dev libnlopt-cxx-dev libboost-filesystem-dev libtclap-dev libomp-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### Run Unit Checks (Windows Example)

```powershell
$rel = ".\build\photoscan\Release"
foreach ($t in @("BoundedRasterCheck.exe","LineExportCheck.exe","PairTopKCheck.exe","SafetyCheck.exe","CalibrationCheck.exe","GeomFilterCheck.exe")) {
  & (Join-Path $rel $t)
}
```

---

## Usage

| SfM Input Format | Release Executable |
| --- | --- |
| PhotoScan / Metashape `NVM_V3` | `build/photoscan/Release/PhotoScanNVM.exe` |
| VisualSfM NVM | `build/visualSFM/Release/VSFM.exe` |
| Pix4D calibration & tie-point files | `build/pixel4D/Release/pixel4d.exe` |
| Cross-block line cloud fusion | `build/tools/fuse_blocks/Release/fuse_blocks.exe` |

### 1. PhotoScan / Metashape Reconstruction (Recommended Defaults)

- **Distorted aerial imagery (with `-c` calibration file)**:

```powershell
.\build\photoscan\Release\PhotoScanNVM.exe `
  -i "<images_dir>" `
  -m "<scene.nvm>" `
  -c "<calibration.xml_or_json>" `
  -o "<out_dir>" `
  -l lsd -s 9000 -n 10000 -t 24
```

- **Undistorted pinhole imagery (without `-c`)**:

```powershell
.\build\photoscan\Release\PhotoScanNVM.exe `
  -i "<images_dir>" `
  -m "<block.nvm>" `
  -o "<out_block_dir>" `
  -l lsd -s 9000 -n 10000 -t 16
```

Common CLI options:
- `-l, --line_ext_method`: `lsd` (default), `ag3line`, or `edline`; extracted features are cached under `<out_dir>/lsd/*.bin` and `.bin.meta`;
- `-s, --max_image_size`: maximum image dimension for detection (recommended: `9000`);
- `-n, --max_line_num`: maximum number of 2D lines retained per image (recommended: `10000`);
- `-c, --calibration`: optional camera calibration file (Metashape BlocksExchange `.xml` or `.calibration.json`);
- `--top-k`: maximum match hypotheses per 2D line and image pair (default: `1`);
- `-t, --threads`: explicit OpenMP thread count (`0` uses runtime default).

### 2. Cross-Block Fusion & Utility Scripts

```powershell
# Fuse multiple block outputs
.\build\tools\fuse_blocks\Release\fuse_blocks.exe <scene_name> <fused_out_dir> Block_r0_c0 <dir0> Block_r0_c1 <dir1>

# Resumable multi-scene batch reconstruction and fusion
python tools\scripts\run_skyearth_batch.py --src-root "<dataset_root>" --out-root "<out_root>" --budget 24 --workers 3

# Quantitative evaluation on fused line clouds or UAVD4L ROIs
python tools\scripts\evaluate_linecloud.py skyearth --root "<dataset_root>"
```

### 3. Main Output Files

- `elsrpp.obj`: reconstructed 3D line segments (Wavefront OBJ)
- `spaceLines.txt`: 3D line segment endpoints (`x1 y1 z1 x2 y2 z2`)
- `line_observations.csv`: 3D-line to 2D-observation mapping table
- `cams.txt` / `camName.txt`: camera parameters and image name mapping
- `lsd/`: cached 2D line detections (reusable across runs with the same OS and OpenCV version)

---

## Acknowledgements & Citation

Upstream repository: [3DLineResconstruction](https://github.com/weidong-whu/3DLineResconstruction). If you use this code in your research, please cite:
- *Clustering, Triangulation, and Evaluation of 3D Lines in Multiple Images* (ISPRS Journal of Photogrammetry and Remote Sensing, 2024)
- *ELSR: Efficient Line Segment Reconstruction with Planes and Points Guidance* (CVPR 2022)

See `LICENSE` and third-party notices for licensing details.
