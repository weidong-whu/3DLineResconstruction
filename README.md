# 3DLineResconstruction (`ELSRPP_V2`)

> **版本说明**：本版本（`ELSRPP_V2` 分支）在原版本的基础上修改了 bug，同时引入了一些场景自适应的策略，重建的线段精度更高，错误线段更少。

部分重建效果展示见 [results.md](results.md)（原分支 `main` 保持不变）。

详细构建、参数与脚本说明亦可查看 [`ELSRPP_MULTI/README.md`](ELSRPP_MULTI/README.md)。

---

## 本分支主要改进

1. **Bug 修复与稳定性增强**
   - 修复大坐标数值精度、除零/零长度/NaN 防护及 32 位索引越界风险；
   - 修复 OpenMP 真多核并行生效问题（新增 `-t / --threads`，固定 `cv::setNumThreads(1)` 与 `omp_set_dynamic(0)`）；
   - 新增 `CameraCalibration`，支持 Metashape XML / JSON 内参解析与 Newton-Raphson 精确去畸变；
   - 修复测区边缘高楼被 `XY` 包围盒裁切的问题；
   - 优化全部 `CMakeLists.txt`：统一项目名 `3DLineReconstruction`，提供 `BUILD_LEGACY_TARGETS`、`BUILD_TOOLS`、`BUILD_TESTING` 开关，动态拷贝对应版本 OpenCV world DLL，移除重复 OpenMP 链接。

2. **场景自适应几何滤波（模块化于 `ELSRPP_MULTI/ELSRPP/include/geom_filter/`）**
   - `BoundsAndCamera.h`：尺度无关自适应包围盒、焦距归一化深度尺度与视角方向兼容判断；
   - `SupportAndReproj.h`：分层平面支撑（`planeSupportTier`）、2-平面内区门控（`shouldRejectTwoPlaneInterior`）、2D 重投影与 `sfm_support`；
   - `DepthPlaneFilter.h`：稀疏感知逆深度 Huber-IRLS 局部平面约束与前景不连续保护（`secondMaxRes`）；
   - `HorizontalSurfaceFilter.h`：3D 局部水平表面一致性滤波，抑制浮空斑马线/周期屋顶幽灵线并豁免立面。

3. **跨块融合与配套脚本（`ELSRPP_MULTI/tools/`）**
   - `tools/fuse_blocks/`：C++17 + OpenMP 跨块重叠线段去重融合工具 `fuse_blocks`；
   - `tools/scripts/`：`run_skyearth_batch.py`、`run_uavd4l.py`、`evaluate_linecloud.py`、`filter_semantic_linecloud.py`。

---

## 环境依赖与编译

- **依赖**：CMake >= 3.15、C++17、OpenMP、OpenCV 4.x、Eigen3、NLopt、Boost (`filesystem`, `math`)、TCLAP

### Windows x64（Visual Studio 2022 + vcpkg）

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

### Linux（Ubuntu/Debian）

```bash
sudo apt install cmake build-essential libopencv-dev libeigen3-dev libnlopt-cxx-dev libboost-filesystem-dev libtclap-dev libomp-dev
cmake -S ELSRPP_MULTI -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

---

## 使用示例

```powershell
# PhotoScan / Metashape NVM_V3（带畸变可传 -c calibration.xml/json）
.\build\photoscan\Release\PhotoScanNVM.exe -i "<images_dir>" -m "<scene.nvm>" -o "<out_dir>" -l lsd -s 9000 -n 10000 -t 24

# VisualSfM / Pix4D
.\build\visualSFM\Release\VSFM.exe -i "<images_dir>" -m "<res.nvm>" -o "<out_dir>" -l lsd -s 9000 -n 10000
.\build\pixel4D\Release\pixel4d.exe -i "<images_dir>" -b "<params_dir>" -f "<prefix>" -o "<out_dir>" -l lsd -s 9000 -n 10000

# 跨块线云融合
.\build\tools\fuse_blocks\Release\fuse_blocks.exe <scene_name> <fused_out_dir> Block_r0_c0 <dir0> Block_r0_c1 <dir1>
```

支持 `lsd`（默认）、`ag3line`、`edline` 线段检测器。详细参数与 6 项 C++ 单元测试运行方式见 [`ELSRPP_MULTI/README.md`](ELSRPP_MULTI/README.md)。

---

## 引用

- *Clustering, Triangulation, and Evaluation of 3D Lines in Multiple Images*（ISPRS 2024）
- *ELSR: Efficient Line Segment Reconstruction with Planes and Points Guidance*（CVPR 2022）

许可与第三方声明见 [LICENSE](LICENSE)。
