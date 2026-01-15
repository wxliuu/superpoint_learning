# superpoint_cpp GPU 加速实施方案（方案1 + CPU/GPU 可切换）

目标：在保留现有功能的基础上，接入 GPU 版 ONNX Runtime（1.19.2），实现推理层面的 GPU 加速，并通过命令行开关在 CPU/GPU 间切换。

## 依赖与环境
- 已提供 GPU 版 ONNX Runtime：`../common/onnxruntime-linux-x64-gpu-1.19.2`
- 需匹配的 CUDA/cuDNN 运行时（在部署环境中预装）

## 代码与配置改动清单
1) **CMakeLists.txt**
   - 将 `ONNXRUNTIME_ROOT` 指向 GPU 包：  
     `set(ONNXRUNTIME_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../common/onnxruntime-linux-x64-gpu-1.19.2)`
   - 若链接时报找不到库，检查发行包是 `lib/` 还是 `lib64/`，酌情调整 `link_directories` 指向正确目录；GPU 包库名通常仍为 `libonnxruntime.so`。

2) **命令行开关**
   - `Options` 结构新增 `bool use_gpu = false;`
   - `printUsage` 增加说明行：`--use_gpu              use CUDA EP if available`
   - `parseArgs` 解析 `--use_gpu`（无参数布尔）
   - 创建 `SuperPointOnnx` 时传入 `use_gpu`

3) **SuperPointOnnx 构造函数（启用 CUDA EP）**
   - 头文件声明增加参数：  
     `SuperPointOnnx(const std::string& model_path, int nms_dist=4, float conf_thresh=0.015f, float nn_thresh=0.7f, int max_kpts=0, bool use_gpu=false);`
   - 构造实现中，在 `Session` 创建前添加：  
     ```cpp
     if (use_gpu) {
         OrtCUDAProviderOptions cuda_opts{};
         cuda_opts.device_id = 0;
         cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
         cuda_opts.arena_extend_strategy = 1; // kNextPowerOfTwo
         cuda_opts.gpu_mem_limit = SIZE_MAX;
         cuda_opts.do_copy_in_default_stream = 1;
         session_options_.AppendExecutionProvider_CUDA(cuda_opts);
     }
     ```
   - 可将 `SetGraphOptimizationLevel(ORT_ENABLE_BASIC)` 调高为 `ORT_ENABLE_ALL`
   - 可将 `SetIntraOpNumThreads(1)` 改为 `0` 让 ORT 自调度（对 GPU EP 影响很小，但更通用）

4) **构建与运行示例**
   - 构建：`cmake -S . -B build && cmake --build build -j`
   - CPU（默认）：  
     `./build/superpoint_match --img1 ../../assets/image1.png --img2 ../../assets/image2.png --model ../models/superpoint.onnx`
   - GPU：  
     `./build/superpoint_match --img1 ../../assets/image1.png --img2 ../../assets/image2.png --model ../models/superpoint.onnx --use_gpu`

## 验证要点
- 一致性：同一输入下 CPU/GPU 的点数、匹配数应一致（浮点微差可忽略）
- 性能：查看程序打印的 `Timing (ms)`，GPU 推理显著下降；总耗时仍受 CPU 后处理影响
- 若 `CUDA provider not found`：检查 CUDA 运行时/驱动，或去掉 `--use_gpu` 回退 CPU

## 后续可选项（不在本次提交范围）
- 将 softmax+dustbin 去除逻辑放入 ONNX，减少一次 CPU 循环
- 若需更高性能，可进一步尝试 TensorRT EP 或全 GPU 后处理（NMS/采样/匹配）

## 本次修改落地总结
- CMake 已指向 GPU 版 ORT 1.19.2，并补充 `libonnxruntime.so/.so.1` 链接以便链接/运行。
- CLI 增加 `--use_gpu`，`SuperPointOnnx` 构造附加 CUDA EP（GraphOpt ALL、IntraOp 0），GPU 不可用时自动降级 CPU 并打印原因。
- 修复编译告警：成员初始化顺序调整、移除未用变量。
- 实际运行因驱动版本不足触发 CUDA 错误，已自动回退 CPU 完成推理与匹配，输出结果图。
- 作用范围：仅加速模型推理；后处理（NMS、描述子采样、匹配、可视化）仍在 CPU，如需端到端 GPU 需另行优化。

## 本次gpu版本是否只是针对推理做了改进？
是的。当前改动只把 SuperPoint 的 ONNX 推理阶段切到 GPU（通过 CUDA EP），并在驱动不符时自动回退 CPU。前处理、NMS、描述子采样、匹配和可视化仍在 CPU 上执行，逻辑未改。若需要端到端 GPU，还需另行把后处理和匹配迁移到 GPU 或放入模型图中。

## superpoint 的gpu推理，包含了提点，和提取描述子吗？
是的，GPU 推理部分会跑完整个 SuperPoint 网络的前向，输出 semi（提点的 65 通道 logits/概率图）和 desc（256 维描述子特征图），也就是“提点”和“提取描述子”的核心计算都在 GPU 完成。随后仍在 CPU 上做 softmax/dustbin、NMS、边界过滤以及从特征图双线性采样得到最终关键点列表和对应描述子矩阵，所以最终落盘的关键点/描述子是经过 CPU 后处理得到的。
