SuperPoint 描述子双输入导出与一致性校验方案
===========================================

目标
----
- 导出支持第二输入“关键点坐标”的 SuperPoint 描述子 ONNX（跳过 detector 分支）。
- 提供 Python / C++ demo，验证 ONNX 与原 PyTorch 描述子数值一致，服务于 “FAST 取点 + SuperPoint 取描” 流水线。

导出脚本（Python）
-----------------
- 在/root/dev/superpoint_learning 目录下新建工程目录 desc_testing，内建 scripts 目录，编写 `export_superpoint_desc_kp_onnx.py`。
- 网络：复用 `SuperPointNet` 共享编码器 + 描述子头，完全去掉 `semi` 输出；保持 `desc = desc / ||desc||`，并在 `grid_sample` 之后**再次对每个描述子列做 L2 归一化**，与 `demo_superpoint.py:281-283` 行为一致；`model.eval()` 并包裹 `torch.inference_mode()`（或 `no_grad`）以匹配推理路径。
- 第二输入 `keypoints`：像素坐标 `[x, y]`，形状固定为 `1x1xMx2`（M 动态）。前向按 `demo_superpoint.py:273-276` 归一化为 `x_norm = x/(W/2)-1`，`y_norm = y/(H/2)-1`，网格顺序是 `(x_norm, y_norm)`，保持与原脚本一致；导出与运行时均使用 `float32`，避免整型/双精度带来的取样漂移。
- `grid_sample` 参数：`mode='bilinear'`，`padding_mode='zeros'`，`align_corners=False`（与当前 PyTorch 默认保持一致）；如需复刻旧版 torch0.4/1.0 行为，可改为 True，但导出/对照/推理三处必须同值并记录。
- 导出前基线对齐：用当前环境的 `demo_superpoint.py` 跑一张基线图，比较 `align_corners=False/True` 下描述子差异，确认最终采用值并在日志中注明（以防老权重训练于 align_corners=True）。
- 输出：`grid_sample` 得到 `1x256x1xM`，`squeeze(2)` 后导出为 `1x256xM`，并在图中保留列归一化。导出时统一形状与动态轴：`dynamic_axes={'input':{2:'H',3:'W'}, 'keypoints':{2:'M'}, 'desc':{2:'M'}}`，`opset_version=16`，`do_constant_folding=False`，I/O 名称固定为 `input`、`keypoints`、`desc` 便于 C++ 绑定。
- 运行时需求：ONNXRuntime 需支持 `GridSample`（opset 16）。推荐版本：CPU/CUDA 场景统一为 ≥1.16，并在文档记录实际版本。
- 兼容性：推荐在模型定义中删除 detector（`convPa/convPb`），加载权重前先滤掉相关键，再用 `strict=True`；仅在必须保留 detector 又不调用时才改用 `strict=False`，并在实现与文档中注明。
- 兼容性示例（推荐做法）：
  ```python
  state = torch.load(weights_path, map_location='cpu')
  state = {k: v for k, v in state.items() if not k.startswith(('convPa', 'convPb'))}
  model.load_state_dict(state, strict=True)
  ```
- 导出提示：dummy keypoints 需至少包含 1 个点（避免 M=0 导出错误）；`torch.onnx.export(..., training=TrainingMode.EVAL)`，并在文档记录使用的 `align_corners=False`。
- 导出后检查 ONNX：确认算子域为 `ai.onnx::GridSample`（而非 `aten::grid_sampler`/`com.microsoft::GridSample`），使用 onnxruntime ≥1.16 成功加载并跑一次前向；若失败，优先升级 ORT 或提升 opset18/19。
- 版本记录：在导出日志或 README 中写明实际使用的 `torch` 版本、`opset`、`onnxruntime` 版本，便于后续复现。
- 尺寸约束：H、W 建议为 8 的倍数（网络 stride=8）；否则需在前处理阶段 pad 或 resize 以对齐特征格点。

Python 一致性对照
----------------
- 新建 `desc_testing/tests/compare_pytorch_onnx_desc.py`：
  1) 读灰度图（或随机图），归一化到 `[0,1]`，形状 `1x1xH xW`。
  2) FAST 提取 N 个点（默认 200）：OpenCV `cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True, type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)`；设定固定随机种子（如 `np.random.seed(12345)` / `cv::theRNG().state=12345`），排序键为 `response↓, x↑, y↑`，截断 N，过滤越界点及距边界 <4px 的点（与 `demo_superpoint.py` 的 `border_remove=4` 对齐），保持与 C++ 相同顺序。说明：FAST 本身输出确定性，种子用于后续随机采样或测试复现。
  3) PyTorch 路径：`SuperPointNet` 前向出 `coarse_desc`，用相同归一化坐标和 `grid_sample` 取 `D x N` 描述子，并在采样后再次 L2 归一化。
  4) ONNXRuntime 路径：同一输入与坐标运行 `superpoint_desc_kp.onnx`，输出应已列归一化；若为旧模型需手动归一化再比对。
  5) 误差检查：计算余弦相似度差值与 L2 误差，建议阈值 `max_cos_diff < 1e-3` 且 `max_abs_diff < 1e-3`；输出均值/最大值，并打印最差索引及点坐标。
  6) 若失败，保存首个不一致的描述子对与对应坐标（含索引），便于排查。
  7) 若 FAST 未检出（M=0），跳过推理并提示，避免零维张量导致运行时错误。

C++ ONNX demo
-------------
- 使用CMake来构建
- 建议位置：`desc_testing/src/desc_kp_demo.cpp`（或更新已有示例）。
- 输入准备：OpenCV 读灰度，FAST 取点（同 Python 参数与排序，含 `border_remove=4` 过滤）；构造
  - 图像张量：float32，形状 `1x1xH xW`，/255 归一化，复用预分配 buffer。
  - 关键点张量：float32，形状 `1x1xMx2`，`x_norm = x/(W/2)-1`，`y_norm = y/(H/2)-1`（顺序 `(x,y)` 保持一致）。
- 推理：使用 `superpoint_desc_kp.onnx`，输出 `1x256xM`，通过 `Ort::Value::CreateTensor` 直接映射到预分配的 `std::vector<float>`；保证输入输出张量为 float32 且 NCHW 连续内存，避免 strides 警告。若 ONNX 未内置列归一化，可在 C++ 端按列再做 L2 归一化，确保与 PyTorch 完全一致。
- 性能：复用 `Ort::Session`、`Ort::MemoryInfo`、`Ort::Allocator`; 预分配输入/关键点/输出 buffer，避免反复分配；FAST 数量上限可配置（如 500）以控制 O(M) 采样开销。
- 验证：同一张图、相同顺序的 FAST 点，与 Python 输出（前 5 个或全量）对比；阈值沿用 `max_cos_diff < 1e-3` 且 `max_abs_diff < 1e-3`，打印 PASS/FAIL，并在必要时额外对输出按列 L2 归一化以确保一致。
- 边界：若 `M=0` 直接返回并提示，不调用 Session 以避免无效输入。

时间/复杂度与优化
-----------------
- 卷积部分 O(HW) 不变；采样 O(M)。可通过限制 FAST 数量或下采样输入（H、W 保持 8 倍数）降低总量。
- 内存：循环复用图像与 keypoints buffer；输出 `desc` 使用连续缓存便于后续匹配；尽量使用引用/指针避免拷贝；Python 前向使用 `torch.inference_mode()`（较 `no_grad` 更省开销）。

实施顺序
---------------
1. 编写并运行导出脚本，生成 `superpoint_desc_kp.onnx`（opset16，动态轴对齐）。  
2. 完成 Python 对照脚本，实测随机图与真实图，确认数值一致并记录典型误差。  
3. 实现 C++ demo，构建/运行并与 Python 输出对比。  
4. 文档化运行命令、FAST 参数与阈值；必要时切换主流程到双输入 ONNX。  
5. 在 CI/脚本中加入快速数值一致性检查，防回归。

形状与动态轴汇总
----------------
- 输入图：`input` 形状 `1x1xH xW`，动态轴 H/W。
- 关键点：`keypoints` 形状 `1x1xMx2`（最后一维顺序 `[x_norm, y_norm]`），动态轴 M。
- 输出：`desc` 形状 `1x256xM`，动态轴 M；若保留四维则用 `1x256x1xM`，可选动态轴 `{'desc':{2:'Hc',3:'M'}}` 且约定 Hc=1，需与实现一致。

测试结果与结论
--------------
- 环境记录：导出与对照时的 `torch` / `opset` / `onnxruntime` 版本，`align_corners` 取值，FAST 参数（threshold=25, nonmaxSuppression=True, type=9_16, seed=12345），`border_remove=4`。
- 测试图片：`assets/image1a.png`，输入尺寸请注明（若有调整到 8 的倍数需说明）。
- Python 对比命令示例：  
  ```
  cd /root/dev/superpoint_learning
  python desc_testing/tests/compare_pytorch_onnx_desc.py \
    --image assets/image1a.png \
    --onnx desc_testing/output/superpoint_desc_kp.onnx \
    --torch_align_corners False \
    --max_points 200 \
    --seed 12345
  ```
- 需抄录的指标：有效点数 N，`max_abs_diff`、`mean_abs_diff`、`max_cos_diff`，是否再做列 L2 归一化，FAST/seed/边界过滤是否启用；若 M=0 需注明跳过。
- C++ 对比：用相同图和 ONNX 跑 `desc_testing/src/desc_kp_demo.cpp`，输出前 5 个或全量的最大/均值误差（同上指标），给出 PASS/FAIL。
- 结论模板：若各阈值均 < 1e-3，记为“ONNX/C++ 描述子与 PyTorch 基线一致（PASS）”；否则记录失败的指标和下一步排查方向（检查 align_corners、GridSample 域、列归一化等）。
- 维护要求：更换测试图或阈值时，同步更新命令与结果表；若使用旧 torch 需 `align_corners=True`，在结果表中明确标注。

本次实测（已执行）
------------------
- 环境：torch 1.13.1+cpu，onnxruntime 1.16.3，opset 16，align_corners=False，FAST 参数 threshold=25, nonmaxSuppression=True, type=9_16, seed=12345，border_remove=4。
- 导出：`python desc_testing/scripts/export_superpoint_desc_kp_onnx.py` -> `desc_testing/output/superpoint_desc_kp.onnx`。
- Python 对比：  
  `python desc_testing/tests/compare_pytorch_onnx_desc.py --image assets/image1a.png --onnx desc_testing/output/superpoint_desc_kp.onnx --max_points 200 --seed 12345`  
  结果：H×W=480×640，N=200，max_abs_diff=0.0，mean_abs_diff=0.0，max_cos_diff=0.0，mean_cos_diff≈0.0，判定 PASS。
- C++ 构建：`cmake -S desc_testing -B build && cmake --build build -j`，ORT 路径 `/root/dev/superpoint_learning/common/onnxruntime-linux-x64-1.20.1` (lib64)。
- 基线导出供 C++ 对比：  
  `python desc_testing/tests/compare_pytorch_onnx_desc.py --image assets/image1a.png --onnx desc_testing/output/superpoint_desc_kp.onnx --max_points 200 --seed 12345 --dump_prefix desc_testing/output/cpp_ref`
- C++ 对比命令：  
  `/tmp/desc_testing_build/bin/desc_kp_demo desc_testing/output/superpoint_desc_kp.onnx assets/image1a.png 0 desc_testing/output/cpp_ref_desc.bin desc_testing/output/cpp_ref_kp.bin`  
  结果：points=200，max_abs_diff≈4.77e-07，mean_abs_diff≈7.43e-08，max_cos_diff≈1.80e-08，mean_cos_diff≈1.04e-08，判定 PASS。
