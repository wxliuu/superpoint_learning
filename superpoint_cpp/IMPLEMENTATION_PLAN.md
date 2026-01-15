# SuperPoint_cpp 优化实施方案（固定 480×640，CPU，IoBinding，BFMatcher，max_kpts≈800）

面向 25 Hz 视频流的落地步骤，按块执行可独立验证。

## 1) ONNX 导出
- 固定输入尺寸 H=480, W=640，取消 dynamic_axes，opset=13。
- 在 Torch 中加入 softmax + 去 dustbin + 64 通道重排，直接输出：
  - `heatmap`：1×1×H×W
  - `desc`：1×256×Hc×Wc（Hc=60, Wc=80）
- 导出后用 onnxruntime/onnxsim 检查形状和输出名 `["heatmap","desc"]`。

## 2) SuperPointOnnx（C++）
- SessionOptions：`ORT_ENABLE_ALL`，`SetIntraOpNumThreads(std::thread::hardware_concurrency())`，开启 MemoryPattern。
- 启用 Ort::IoBinding：
  - 预分配输入/输出 OrtValue（指向外部灰度 Mat、heatmap 缓冲、desc 缓冲）。
  - 每帧 `BindInput/BindOutput` 后直接 `session_.Run(run_opts_, binding_)`，不重复分配。
- 移除 C++ 侧 softmax/dustbin 逻辑，直接用 heatmap 做阈值和 NMS。
- NMS：建议在 coarse 网格 60×80 上，半径 `ceil(nms_dist/8)`；边界直接判断，不再 copyMakeBorder；坐标乘 8 还原。按置信度排序后截断到 `max_kpts=800`（推荐区间 600–800，可按需调低）。
- 描述子采样：复用 `cv::Mat::create` 缓冲；预计算 scale 与插值索引；归一化单次遍历完成。

## 3) Matcher
- 用 `cv::BFMatcher(cv::NORM_L2, true)` 替代自研实现。
- 描述子由 256×N 转置为 N×256 后匹配；过滤 `distance < nn_thresh`，输出匹配与距离。
- 复用单个 BFMatcher 实例以获得 OpenCV 多线程/SIMD。

## 4) main 默认与输入尺寸
- 若未指定尺寸，强制 resize 到 480×640 以匹配固定模型；若用户指定其他尺寸，警告并覆盖。
- 默认 `max_kpts=800`，CLI 注明推荐 600–800 在鲁棒性与速度间折中。
- SuperPointOnnx 与 Matcher 在视频循环外构造并复用；保留计时打印。

## 5) 测试与验证
- `scripts/run_full_test.sh` 设置：`H=480 W=640 MAX_KPTS=800 NO_DISPLAY=1`；跑 ≥100 帧记录 infer/match/total 的均值与 90P。
- 与 Python 参考比对：检查 heatmap 最大值、关键点数量、匹配数在相同阈值下的一致性。

## 6) max_kpts 选择理由
- 640×480 下常见有效点数 500–1200；600–800 覆盖更均匀、重定位/大视差更稳。
- 计算量：800×800 匹配仍在 2–3 ms（BFMatcher 多线程）；若性能更紧，可降到 200–400，但需评估跟踪稳定性。
