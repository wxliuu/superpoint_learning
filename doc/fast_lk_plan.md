# FAST+LK 光流演示工程实施方案（遵循《SLAM_AI_Rules1.1.md》）

## 背景与目标
在当前仓库下新建独立C++/CMake工程，使用OpenCV加载`assets/image1a.png`与`assets/image2a.png`，对首帧提取FAST角点并在次帧用金字塔LK光流跟踪，实时显示并将可视化结果保存到文件，提供脚本自动验证输出。

## 工程结构
- `fast_lk_demo/`
  - `CMakeLists.txt`：设置C++17，`find_package(OpenCV REQUIRED)`，生成可执行文件`fast_lk_demo`；可选`BUILD_TESTS`开关。
  - `src/main.cpp`：主流程实现；如有需要可新增`include/`放置参数结构体与工具函数，头文件使用`#pragma once`。
  - `scripts/run_demo.sh`：构建并运行可执行程序，解析stdout并校验输出文件与匹配计数。
  - `scripts/run_full_test.sh`：CI/本地一键入口，复用`run_demo.sh`参数，默认关闭GUI。
  - `output/`：运行时自动创建，用于保存结果图`fast_lk_matches.png`。

## 核心流程（main.cpp）
1) 读取图像：从`assets/`加载两张图，彩色+灰度版本（避免重复转换），校验读取成功。
2) FAST角点提取：使用`cv::FAST`，参数可配置（阈值、nonmaxSuppression、类型）；对角点按响应排序并截断到最大数（默认300）。
3) 光流跟踪：`cv::calcOpticalFlowPyrLK`，参数默认：窗口25×25，3层金字塔，迭代30，`epsilon=0.01`；`TermCriteria`组合COUNT+EPS。
4) 结果过滤：依据`status`和`err`阈值（默认5.0像素）保留有效匹配，同时检查点是否在图像边界内。
5) 可视化与保存：在第二张彩色图上绘制起止连线与圆点（成功用绿色，失败可选红色），叠加文字统计；保存到`output/fast_lk_matches.png`，可通过命令行修改输出路径；默认关闭窗口，需要GUI时显式传`--show`。

## 参数与配置
- 结构体封装：`DetectorParams{int fast_threshold; bool nonmax; int max_keypoints; int fast_type;}`（默认`cv::FastFeatureDetector::TYPE_9_16`，`fast_threshold`默认25），`OpticalFlowParams{cv::Size win_size; int max_level; cv::TermCriteria termcrit; double err_thresh;}`（默认`win_size=25x25`、`max_level=3`、`err_thresh=5.0`）。
- 命令行可选项：`--fast-th`、`--max-kp`、`--fast-type`、`--win`、`--levels`、`--iter`、`--eps`、`--err-th`、`--show`（默认关闭）、`--output`、`--stats`、`--img1`、`--img2`。

## 测试与验证
- `scripts/run_demo.sh`：
  - 若`build/fast_lk_demo`不存在则自动配置+编译（CMake + make）。
  - 运行可执行文件，检查退出码。
  - 验证`output/fast_lk_matches.png`存在且大小>0。
  - 从标准输出读取`detected_kp`与`valid_tracks`，计算阈值`required=max(20, 0.3*detected_kp)`，要求`valid_tracks >= required`。
  - 打印检测角点数、有效跟踪数与结果路径，返回0表示通过。
- `scripts/run_full_test.sh`：在CI或本地一键调用`run_demo.sh`，默认关闭GUI；可透传参数以调整阈值或窗口显示。
- 可在CMake中添加`add_custom_target(run_demo ...)`方便调用（可选）。

## 性能与健壮性
- 预分配角点与跟踪向量容量；复用灰度Mat引用减少拷贝。
- 异常处理：读图失败、无角点、无有效跟踪时输出中文错误并返回非零；命令行参数不合法时提示默认值。
- 留好扩展：可选RANSAC单应性筛内点、彩色输出控制、日志级别。

## 里程碑（执行顺序）
1) 创建目录与CMake骨架。
2) 编写`main.cpp`实现流程与参数解析。
3) 实现可视化与文件保存。
4) 编写并调通`scripts/run_demo.sh`，确保自动验证通过。
5) 本地运行自测，确认输出文件与匹配阈值满足验收。
