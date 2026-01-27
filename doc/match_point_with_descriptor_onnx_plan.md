desc_testing 双输入 ONNX 描述子匹配 Demo 方案
===============================================

目标
----
- 在 `desc_testing/src/` 新增一个 C++ demo，实现与 `superpoint_cpp/src/match_point_with_descriptor.cpp` 相同的配准/匹配功能，但基于双输入描述子 ONNX (`superpoint_desc_kp.onnx`)。
- 封装 ORT 调用为独立类，直接输出已归一化的描述子，与 Python 基线保持一致。

类设计：`DescOnlyOnnxRunner`
---------------------------
- 负责加载并执行双输入 ONNX。
- 构造参数：`model_path`、`use_cuda`(可选)、`align_corners`(与模型一致，默认 False)、`do_post_norm`(列归一化兜底)。
- 成员：`Ort::Env`、`Ort::Session`、`Ort::SessionOptions`、`Ort::MemoryInfo`、输入/输出名固定 `input`、`keypoints`、`desc`。
- 方法：
  - `run(const cv::Mat& gray, const std::vector<cv::Point2f>& pts, cv::Mat& desc_out)`：
    - 灰度 float32 [0,1]，连续内存；pts 为像素坐标。
    - 构造 `input` 张量 [1,1,H,W]（零拷贝或最小拷贝）。
    - 构造 `keypoints` 张量 [1,1,M,2]，float32，像素坐标；归一化在图里完成。
    - `session.Run` 得到 `desc` [1,256,M]，重排为列主序 `256 x M`，可选再次 L2 归一化。
    - 若 M=0，返回空矩阵。
  - 可选：`setProviders` / CUDA fallback（若启用）。

Demo 程序：`match_point_with_descriptor_onnx.cpp`
-------------------------------------------------
- 依赖：OpenCV + `DescOnlyOnnxRunner` + `Matcher`（从 superpoint_cpp 复用或复制）。
- 流程：
  1) 读取两张灰度图（默认 `assets/image1a.png`、`image2a.png`，可通过命令行覆盖）。
  2) FAST 检测：`threshold=25`，`type=9_16`，`nonmax=True`；排序 `response↓, x↑, y↑`；`border_remove=4` 过滤；截断 `max_points`（默认 200）。
  3) 用 `DescOnlyOnnxRunner` 分别提取两图描述子。
  4) 用 `Matcher` 进行匹配，输出匹配数/耗时；可视化/保存可选。
  5) 命令行参数：模型路径、img1/img2、`max_points`、`border_remove`、`fast_thresh`、`align_corners` flag、`use_cuda` flag、是否显示、可选基线 bin 输入。

基线对比（可选）
---------------
- 支持读取 Python 导出的 `*_desc.bin`、`*_kp.bin` 基线文件，对当前 C++ 输出做 max_abs_diff / mean_abs_diff / max_cos_diff / mean_cos_diff 统计，阈值 1e-3，打印 PASS/FAIL。
- `align_corners` 必须与导出 ONNX 时保持一致（当前默认 False）；如需改为 True，导出、C++ 运行参数和比对基线需同步调整。
- 处理 `desc` 输出时需将 `[1,256,M]` 的通道主序重排为列主序 `256 x M`，再进行列 L2 归一化，确保与 Python 基线一致。

CMake 集成（desc_testing/CMakeLists.txt）
----------------------------------------
- 添加可执行：`match_point_with_descriptor_onnx`，源文件包括 `DescOnlyOnnxRunner.cpp`、`Matcher.cpp`、`match_point_with_descriptor_onnx.cpp`。
- 链接：OpenCV，onnxruntime（路径 `/root/dev/superpoint_learning/common/onnxruntime-linux-x64-1.20.1`，`include` + `include/onnxruntime`，`lib64`），pthread。
- 设置 RPATH 指向 ORT `lib64`，与现有 `desc_kp_demo` 一致。

验证与记录
----------
- 构建：`cmake -S desc_testing -B build && cmake --build build -j`。
- 运行示例：  
  `./match_point_with_descriptor_onnx --model desc_testing/output/superpoint_desc_kp.onnx --img1 assets/image1a.png --img2 assets/image2a.png --max_points 200 --border_remove 4 --fast_thresh 25`
- 若提供基线：  
  `... --ref_desc desc_testing/output/cpp_ref_desc.bin --ref_kp desc_testing/output/cpp_ref_kp.bin`，期望 PASS（误差 < 1e-3）。
- 将构建与运行结果更新回文档“测试结果与结论”或新增一行记录。

基线文件说明
------------
- `cpp_ref_kp.bin`：Python 基线导出的关键点坐标文件，float32，形状 (N,2)，单位像素，通道顺序 `[x, y]`，用于保证 C++ 对比时点序一致。
- `cpp_ref_desc.bin`：对应关键点的基线描述子，float32，形状 (256, N)，存储顺序为通道主序（先 256 维，再 N），与导出/比较代码一致。
- 作用：锁定关键点和描述子，供 C++ 或其他实现与 Python 基线做数值一致性对比（max_abs_diff、max_cos_diff），避免 FAST 检测顺序差异影响结果，便于回归/调试。
- 生成方式：运行  
  `python desc_testing/tests/compare_pytorch_onnx_desc.py --image assets/image1a.png --onnx desc_testing/output/superpoint_desc_kp.onnx --weights SuperPointPretrainedNetwork/superpoint_v1.pth --max_points 200 --seed 12345 --dump_prefix desc_testing/output/cpp_ref`  
  会在 `desc_testing/output/` 下生成 `cpp_ref_kp.bin` 与 `cpp_ref_desc.bin`。
- 日常使用说明：基线 bin 文件仅用于数值一致性回归/调试；实际业务流程（提点、取描、匹配）可直接运行 ONNX/C++ 流水，不必生成或对比这些 bin。
