# 3DLineResconstruction (`ELSRPP_V2`)

> **Version Note**: This version (branch `ELSRPP_V2`) fixes bugs present in the original release and introduces several scene-adaptive strategies, achieving higher 3D line reconstruction accuracy with fewer erroneous line segments.

Some reconstruction examples are presented in [results.md](results.md). The original `main` branch remains untouched.

For full build options, CLI parameters, unit tests, and companion scripts, see [`ELSRPP_MULTI/README.md`](ELSRPP_MULTI/README.md).

---

## Key Improvements in `ELSRPP_V2`

1. **Bug Fixes & Stability**
   - Improved numerical robustness for large-coordinate scenes, divide-by-zero/zero-length/NaN checks, and 32-bit index safety;
   - Fixed multi-core OpenMP scaling (added `-t / --threads`, fixed `cv::setNumThreads(1)` and `omp_set_dynamic(0)`);
   - Added `CameraCalibration` for Metashape XML / JSON intrinsics parsing and Newton-Raphson undistortion;
   - Fixed clipping of tall buildings near survey boundaries;
   - Polished all `CMakeLists.txt` files: renamed project to `3DLineReconstruction`, added `BUILD_LEGACY_TARGETS`, `BUILD_TOOLS`, and `BUILD_TESTING` options, dynamically copied version-matched OpenCV world DLLs on Windows, and removed redundant OpenMP linkage.

2. **Scene-Adaptive Geometric Filtering (`ELSRPP_MULTI/ELSRPP/include/geom_filter/`)**
   - `BoundsAndCamera.h`: scale-invariant adaptive bounding box, focal-normalized depth scaling, and view-direction compatibility checks;
   - `SupportAndReproj.h`: tiered projection-plane support (`planeSupportTier`), two-plane interior gating (`shouldRejectTwoPlaneInterior`), 2D reprojection error, and `sfm_support` checks;
   - `DepthPlaneFilter.h`: sparsity-aware inverse-depth Huber-IRLS local plane constraint with foreground discontinuity protection (`secondMaxRes`);
   - `HorizontalSurfaceFilter.h`: 3D local horizontal-surface consistency filter suppressing floating zebra crossings and periodic-roof ghosts while preserving facades.

3. **Cross-Block Fusion & Utility Scripts (`ELSRPP_MULTI/tools/`)**
   - `tools/fuse_blocks/`: C++17 + OpenMP cross-block duplicate line fusion tool (`fuse_blocks`);
   - `tools/scripts/`: `run_skyearth_batch.py`, `run_uavd4l.py`, `evaluate_linecloud.py`, and `filter_semantic_linecloud.py`.

---

## Dependencies & Build

- **Dependencies**: CMake >= 3.15, C++17, OpenMP, OpenCV 4.x, Eigen3, NLopt, Boost (`filesystem`, `math`), TCLAP

### Windows x64 (Visual Studio 2022 + vcpkg)

```powershell
$vcpkgRoot = "C:\src\vcpkg"
& (Join-Path $vcpkgRoot "vcpkg.exe") install opencv4 eigen3 nlopt boost-filesystem boost-math tclap --triplet x64-windows

$toolchain = Join-Path $vcpkgRoot "scripts\buildsystems\vcpkg.cmake"
cmake -S ELSRPP_MULTI -B build -G "Visual Studio 17 2022" -A x64 `
  -DBUILD_LEGACY_TARGETS=ON -DBUILD_TOOLS=ON -DBUILD_TESTING=ON `
  "-DCMAKE_TOOLCHAIN_FILE=$toolchain" `
  "-DVCPKG_TARGET_TRIPLET=x64-windows"

cmake --build build --config Release `
  --target PhotoScanNVM VSFM pixel4d fuse_blocks BoundedRasterCheck LineExportCheck PairTopKCheck SafetyCheck CalibrationCheck GeomFilterCheck `
  --parallel 1
```

### Linux (Ubuntu/Debian)

```bash
sudo apt install cmake build-essential libopencv-dev libeigen3-dev libnlopt-cxx-dev libboost-filesystem-dev libtclap-dev libomp-dev
cmake -S ELSRPP_MULTI -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

---

## Quick Usage

```powershell
# PhotoScan / Metashape NVM_V3 (pass -c calibration.xml/json for distorted imagery)
.\build\photoscan\Release\PhotoScanNVM.exe -i "<images_dir>" -m "<scene.nvm>" -o "<out_dir>" -l lsd -s 9000 -n 10000 -t 24

# VisualSfM / Pix4D
.\build\visualSFM\Release\VSFM.exe -i "<images_dir>" -m "<res.nvm>" -o "<out_dir>" -l lsd -s 9000 -n 10000
.\build\pixel4D\Release\pixel4d.exe -i "<images_dir>" -b "<params_dir>" -f "<prefix>" -o "<out_dir>" -l lsd -s 9000 -n 10000

# Cross-block line cloud fusion
.\build\tools\fuse_blocks\Release\fuse_blocks.exe <scene_name> <fused_out_dir> Block_r0_c0 <dir0> Block_r0_c1 <dir1>
```

Supported 2D line detectors: `lsd` (default), `ag3line`, and `edline`. For full CLI options and unit tests, see [`ELSRPP_MULTI/README.md`](ELSRPP_MULTI/README.md).

---

## Citation

- *Clustering, Triangulation, and Evaluation of 3D Lines in Multiple Images* (ISPRS 2024)
- *ELSR: Efficient Line Segment Reconstruction with Planes and Points Guidance* (CVPR 2022)

See [LICENSE](LICENSE) and third-party notices for licensing details.
