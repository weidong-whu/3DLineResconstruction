# 3DLineResconstruction (`ELSRPP_V2`)

> **版本说明**：本版本（`ELSRPP_V2` 分支）在原版本的基础上修改了 bug，同时引入了一些场景自适应的策略，重建的线段精度更高，错误线段更少。

本项目是基于 [weidong-whu/3DLineResconstruction](https://github.com/weidong-whu/3DLineResconstruction) 的三维线段重建增强版，包含二维线段提取与缓存、双视图匹配（支持 `--top-k`）、三角化、多视图聚类、模块化几何滤波、跨块线云融合及配套批跑/评测/语义净化工具。

---

## 主要改进

1. **Bug 修复与稳定性增强**
   - 修复大坐标数值精度、零长度/除零/NaN 防护及 32 位索引越界风险；
   - 修复真多核 OpenMP 并行生效问题（新增 `-t / --threads` 控制，固定 `cv::setNumThreads(1)` 与 `omp_set_dynamic(0)`，移除日志锁争用）；
   - 修复无畸变/大畸变相机建模误差，新增 `CameraCalibration` 支持 Metashape XML / JSON 内参解析与 Newton-Raphson 精确去畸变（长弯曲线段自动分段）；
   - 修复测区边缘高楼被 `XY` 包围盒裁切的问题（自适应纳入 `0.0005 / 0.9995` 外缘点）；
   - 完善 CMake 构建配置：统一项目名 `3DLineReconstruction`，提供 `BUILD_LEGACY_TARGETS`、`BUILD_TOOLS`、`BUILD_TESTING` 开关，动态匹配 OpenCV world DLL 版本，移除冗余 OpenMP 链接。

2. **场景自适应几何滤波体系（模块化重构于 `ELSRPP/include/geom_filter/`）**
   - `BoundsAndCamera.h`：尺度无关自适应包围盒、焦距归一化深度尺度与视角方向兼容判断；
   - `SupportAndReproj.h`：分层投影平面支撑（`planeSupportTier`）与严格 2-平面内区门控（`shouldRejectTwoPlaneInterior`）——保留纯近垂视航带与低重叠测区外缘，拦截高重叠多视角内部的弱 2-平面杂线；同时包含 2D 线重投影误差与 `sfm_support` 支撑校验；
   - `DepthPlaneFilter.h`：稀疏感知逆深度 Huber-IRLS 局部平面约束与前景不连续保护（`secondMaxRes`）——在密点云屋顶上保持紧凑约束防混叠，在稀疏航测场景上自动退回完整无截断深度包络避免误删低矮建筑与立面；
   - `HorizontalSurfaceFilter.h`：3D 局部水平表面一致性滤波，基于航高自适应阈值与 `q90` 稳健估计抑制浮空斑马线/周期纹理幽灵线，同时豁免立面线。

3. **跨块融合与工具链（`tools/`）**
   - `tools/fuse_blocks/`：C++17 + OpenMP 跨块重叠线段去重融合程序 `fuse_blocks`；
   - `tools/scripts/run_skyearth_batch.py`：可断点续跑的多场景分块重建与融合脚本（支持 LSD 缓存按文件名复用）；
   - `tools/scripts/run_uavd4l.py`：真实航拍（含去畸变标定）一键运行脚本；
   - `tools/scripts/evaluate_linecloud.py`：定量评测脚本（使用 `cv2.flann`）；
   - `tools/scripts/filter_semantic_linecloud.py`：类别感知语义净化后处理脚本（仅净化 `Road` 漂浮线，保留 `Building`）。

---

## 目录结构

```text
.
├── CMakeLists.txt
├── ELSRPP/
│   ├── include/
│   │   ├── GeomFilter.h                     # 统一伞状头文件（向后兼容）
│   │   └── geom_filter/                     # 4 个独立内聚过滤模块
│   │       ├── BoundsAndCamera.h
│   │       ├── SupportAndReproj.h
│   │       ├── DepthPlaneFilter.h
│   │       └── HorizontalSurfaceFilter.h
│   └── src/                                 # 核心匹配、Sweep、聚类与标定源码
├── photoscan/                               # PhotoScan / Metashape NVM_V3 入口与 C++ 单元测试
├── visualSFM/                               # VisualSfM NVM 入口 (VSFM)
├── pixel4D/                                 # Pix4D 入口 (pixel4d)
└── tools/
    ├── fuse_blocks/                         # 跨块融合工具 (CMake + OpenMP)
    └── scripts/                             # Python 批跑、评测与语义净化脚本
```

---

## 环境依赖

- **编译器与构建工具**：CMake >= 3.15，支持 C++17 与 OpenMP（Windows 推荐 Visual Studio 2022；Linux 推荐 GCC >= 9 或 Clang >= 10）
- **C++ 依赖库**：
  - OpenCV 4.x
  - Eigen3
  - NLopt
  - Boost (`filesystem`, `math`)
  - TCLAP（仅头文件）
  - OpenMP
- **Python 脚本依赖**（可选，仅 `tools/scripts/`）：Python 3.9+，`numpy`，`opencv-python`

---

## 编译与自检

### CMake 选项

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `BUILD_LEGACY_TARGETS` | `ON` | 是否编译 `VSFM` 与 `pixel4d` |
| `BUILD_TOOLS` | `ON` | 是否编译跨块融合工具 `fuse_blocks` |
| `BUILD_TESTING` | `ON` | 是否生成 `photoscan/tests/` 中的单元测试目标 |

### Windows x64（Visual Studio 2022 + vcpkg）

```powershell
# 1. 安装依赖（如已安装可跳过）
$vcpkgRoot = "C:\src\vcpkg"
& (Join-Path $vcpkgRoot "vcpkg.exe") install opencv4 eigen3 nlopt boost-filesystem boost-math tclap --triplet x64-windows

# 2. 配置（若使用预编译 OpenCV，可额外指定 -DOpenCV_DIR="<opencv>/build/x64/vc15/lib"）
$toolchain = Join-Path $vcpkgRoot "scripts\buildsystems\vcpkg.cmake"
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DBUILD_LEGACY_TARGETS=ON -DBUILD_TOOLS=ON -DBUILD_TESTING=ON `
  "-DCMAKE_TOOLCHAIN_FILE=$toolchain" `
  "-DVCPKG_TARGET_TRIPLET=x64-windows"

# 3. 编译 Release（MSVC 建议 --parallel 1 避免偶发 ICE）
cmake --build build --config Release `
  --target PhotoScanNVM VSFM pixel4d fuse_blocks BoundedRasterCheck LineExportCheck PairTopKCheck SafetyCheck CalibrationCheck GeomFilterCheck `
  --parallel 1
```

### Linux（Ubuntu/Debian）

```bash
sudo apt install cmake build-essential libopencv-dev libeigen3-dev libnlopt-cxx-dev libboost-filesystem-dev libtclap-dev libomp-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### 运行单元测试（Windows 示例）

```powershell
$rel = ".\build\photoscan\Release"
foreach ($t in @("BoundedRasterCheck.exe","LineExportCheck.exe","PairTopKCheck.exe","SafetyCheck.exe","CalibrationCheck.exe","GeomFilterCheck.exe")) {
  & (Join-Path $rel $t)
}
```

---

## 使用方法

| SfM 输入格式 | Release 可执行程序 |
| --- | --- |
| PhotoScan / Metashape `NVM_V3` | `build/photoscan/Release/PhotoScanNVM.exe` |
| VisualSfM NVM | `build/visualSFM/Release/VSFM.exe` |
| Pix4D 标定与连接点文件 | `build/pixel4D/Release/pixel4d.exe` |
| 多块线云融合 | `build/tools/fuse_blocks/Release/fuse_blocks.exe` |

### 1. PhotoScan / Metashape 单块重建（推荐默认参数）

- **带畸变/主点偏移的真实航拍数据（传入 `-c` 标定文件）**：

```powershell
.\build\photoscan\Release\PhotoScanNVM.exe `
  -i "<images_dir>" `
  -m "<scene.nvm>" `
  -c "<calibration.xml_or_json>" `
  -o "<out_dir>" `
  -l lsd -s 9000 -n 10000 -t 24
```

- **无畸变针孔影像（不传 `-c`）**：

```powershell
.\build\photoscan\Release\PhotoScanNVM.exe `
  -i "<images_dir>" `
  -m "<block.nvm>" `
  -o "<out_block_dir>" `
  -l lsd -s 9000 -n 10000 -t 16
```

常用参数说明：
- `-l, --line_ext_method`：`lsd`（默认）、`ag3line` 或 `edline`，结果自动缓存至输出目录 `lsd/*.bin` 与 `.bin.meta`；
- `-s, --max_image_size`：检测用影像最大边（推荐 `9000`）；
- `-n, --max_line_num`：单图保留最大 2D 线段数（推荐 `10000`）；
- `-c, --calibration`：可选相机标定文件（支持 Metashape BlocksExchange `.xml` 或 `.calibration.json`）；
- `--top-k`：每条 2D 线段在单个像对中的最大匹配假设数（默认 `1`）；
- `-t, --threads`：显式指定 OpenMP 并行线程数（`0` 表示跟随环境默认）。

### 2. 跨块融合与脚本工具

```powershell
# 直接融合多个分块目录
.\build\tools\fuse_blocks\Release\fuse_blocks.exe <scene_name> <fused_out_dir> Block_r0_c0 <dir0> Block_r0_c1 <dir1>

# 批跑多场景分块重建与融合
python tools\scripts\run_skyearth_batch.py --src-root "<dataset_root>" --out-root "<out_root>" --budget 24 --workers 3

# 评测融合线云或 UAVD4L 屋顶指标
python tools\scripts\evaluate_linecloud.py skyearth --root "<dataset_root>"
```

### 3. 主要输出文件

- `elsrpp.obj`：三维线段模型（Wavefront OBJ）
- `spaceLines.txt`：三维线段端点文本（`x1 y1 z1 x2 y2 z2`）
- `line_observations.csv`：3D 线段与 2D 影像观测关联表
- `cams.txt` / `camName.txt`：相机参数及影像名映射
- `lsd/`：2D 线段检测缓存（同一环境与 OpenCV 版本下可直接复用）

---

## 致谢与引用

上游项目：[3DLineResconstruction](https://github.com/weidong-whu/3DLineResconstruction)。算法详见：
- *Clustering, Triangulation, and Evaluation of 3D Lines in Multiple Images*（ISPRS Journal of Photogrammetry and Remote Sensing, 2024）
- *ELSR: Efficient Line Segment Reconstruction with Planes and Points Guidance*（CVPR 2022）

许可与第三方声明见 `LICENSE` 及对应源码目录。
