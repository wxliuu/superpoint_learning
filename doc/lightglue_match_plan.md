# LightGlue 匹配实现方案（仅新增可执行）

## 目标
- 保留现有示例不动，仅新增一个基于 LightGlue 的匹配可执行程序。
- 仍然使用 FAST 角点 + SuperPoint 描述子提取。
- LightGlue 推理使用 ONNX Runtime，GPU 可用时优先 CUDA EP，不可用时回退 CPU（逻辑仿照 SuperPointOnnx）。
- 默认参数：`max_keypoints=200`，`fast_threshold=25`。

## 约束与性能要求
- 数据流尽量使用引用/指针，避免不必要内存拷贝。
- 预分配输入/输出缓冲区，减少实时阶段的动态内存分配。
- 关注时间复杂度并给出更低复杂度替代方案。

## 方案步骤
### 1) 模型接口确认（运行时自动读取）
- 在 LightGlue 封装类初始化中，通过 ONNX Runtime API 读取模型输入/输出名称、类型和形状。
- 确认模型是否需要 `keypoints0/1`、`descriptors0/1`、`scores0/1`、`image0/1` 或 `image_size` 等输入。
- 明确 keypoints 的归一化方式（如归一化到 `[0,1]` 或 `[-1,1]`），并在代码中统一处理。

### 2) 新增 LightGlue 封装类（GPU 优先，回退 CPU）
- 新增文件：
  - `superpoint_cpp/src/LightGlueOnnx.h`
  - `superpoint_cpp/src/LightGlueOnnx.cpp`
- Session 初始化逻辑：
  - 参照 `SuperPointOnnx` 的 GPU 初始化方式，优先启用 CUDA EP；
  - CUDA EP 不可用或初始化失败时，自动回退 CPU EP。
- 接口设计（草案）：
  - `bool match(const std::vector<cv::Point2f>& kpts0, const cv::Mat& desc0, const std::vector<cv::Point2f>& kpts1, const cv::Mat& desc1, std::vector<cv::DMatch>& matches, std::vector<float>& scores);`
- 性能策略：
  - 成员内预分配输入/输出 buffer（`std::vector<float>` / `std::vector<int64_t>`），按 `max_keypoints=200` 固定容量。
  - 输入 `cv::Mat` 仅使用只读引用，避免额外拷贝。
  - 若 ONNX Runtime 版本支持，优先使用 `Ort::IoBinding` 降低 Host↔Device 拷贝；否则使用 `CreateTensor` + 预分配内存。

### 3) 数据准备与输入打包
- FAST 角点检测流程保持不变，按响应排序截断 Top-K。
- 使用 `SuperPointOnnx::extractDescriptors` 生成描述子。
- 将 keypoints/descriptor 打包为模型所需的张量布局（常见为 `[1, N, 2]` 与 `[1, N, 256]`）。
- 按模型要求完成 keypoints 归一化。
- 若模型需要 `scores` 输入，则使用 FAST 响应值或常量 `1.0` 进行填充（以模型接口要求为准）。
- 当 `N < max_keypoints` 时，缓冲区保持预分配容量，只填充前 `N` 项，并用真实 `N` 设置张量形状，避免额外内存拷贝。

### 4) 输出解析与匹配结果构建
- 解析 LightGlue 输出（常见为 `matches0/1` 或 `indices + scores`），生成 `std::vector<cv::DMatch>` 与 `scores`。
- 与现有可视化/计时逻辑兼容。

### 5) 新增示例可执行程序
- 新增 `superpoint_cpp/src/match_point_with_lightglue.cpp`：
  - 复用 FAST + SuperPoint 描述子提取；
  - 调用 `LightGlueOnnx::match` 进行匹配；
  - 复用可视化与计时逻辑。
- 不改动 `match_point_with_descriptor.cpp`。

### 6) CMake 新目标
- 在 `superpoint_cpp/CMakeLists.txt` 新增可执行目标（如 `match_point_with_lightglue`），链接 OpenCV 与 ONNX Runtime（含 CUDA 支持）。

### 7) 复杂度说明与替代方案
- LightGlue 注意力匹配复杂度约 O(N^2)。
- 更低复杂度替代方案（可选优化，不改变当前主流程）：
  1) 先用 ANN/kNN 粗匹配，再对子集做 LightGlue 精匹配；
  2) 网格均匀采样或按 FAST 响应限制 K；
  3) 分层/金字塔匹配减少有效 N。

## 交付物
- 新增：`superpoint_cpp/src/LightGlueOnnx.h`
- 新增：`superpoint_cpp/src/LightGlueOnnx.cpp`
- 新增：`superpoint_cpp/src/match_point_with_lightglue.cpp`
- 更新：`superpoint_cpp/CMakeLists.txt`
- 本方案文档：`doc/lightglue_match_plan.md`

## 风险与注意事项
- 不同 LightGlue ONNX 导出版本的输入/输出命名可能不同，需要运行时读取并做兼容处理。
- GPU 环境依赖于 onnxruntime-gpu 与 CUDA 运行时配置，如不可用需可靠回退 CPU。

## 追加：输出顺序与 shape 可靠性改进方案
- 在 LightGlue 推理后，不再假设输出顺序固定；按输出名建立映射获取 `matches0/1` 与 `mscores0/1`。
- 读取每个输出的真实 `shape` 与 `element_count`，允许 `[1, N]` 或 `[N]`（动态 `-1` 亦可），但必须与 `n0/n1` 对齐。
- 增加 `std::cout` 输出真实 shape 与 element_count，便于快速确认模型导出一致性。
