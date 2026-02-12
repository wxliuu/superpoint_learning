# superpoint_cpp

基于 SuperPoint 的 C++/ONNX Runtime 兴趣点提取与匹配示例。流程与 `SuperPointPretrainedNetwork/demo_superpoint.py` 保持一致，包括：
- softmax 得分图、去 dustbin、重排生成全分辨率热力图
- 置信度阈值、整数网格 NMS、边界剔除
- 双线性插值采样 256 维描述子并归一化
- 互为最近邻 + 距离阈值的匹配（L2 距离 `sqrt(2-2*dot)`）

## 目录结构
```
superpoint_cpp/
  CMakeLists.txt
  models/superpoint.onnx           # 由 scripts/export_superpoint_onnx.py 生成
  scripts/export_superpoint_onnx.py
  src/
    SuperPointOnnx.{h,cpp}
    Matcher.{h,cpp}
    main.cpp                       # CLI 入口
  results/                         # 运行时输出匹配可视化
```

## 构建
```bash
cd /root/dev/DL/superpoint_cpp
cmake -S . -B build
cmake --build build -j
```
依赖：OpenCV（已通过 pkg-config 找到 4.x），ONNX Runtime（使用 `../common/onnxruntime-linux-x64-1.20.1`）。

## 导出 ONNX
```bash
cd /root/dev/DL/superpoint_cpp/scripts
./export_superpoint_onnx.py \
  --weights /root/dev/DL/SuperPointPretrainedNetwork/superpoint_v1.pth \
  --output /root/dev/DL/superpoint_cpp/models/superpoint.onnx \
  --H 240 --W 320
```
默认导出动态 H、W（需为 8 的倍数）。

## 运行示例（使用原始 PNG 尺寸）
```bash
cd /root/dev/DL/superpoint_cpp/build
./superpoint_match \
  --img1 ../../assets/image1.png \
  --img2 ../../assets/image2.png \
  --model ../models/superpoint.onnx \
  --max_kpts 0 \
  --no_display                # 远程无 GUI 时可加
```
输出：
- 终端打印检测点数和匹配数
- 结果保存到 `../results/match_YYYYmmdd_HHMMSS.png`

## 性能注意
- 单例 ONNX Session，重复复用输入/输出缓冲
- 使用引用/指针避免拷贝，预分配点集和描述子矩阵
- 匹配复杂度 O(N·M)，已与原 demo 保持一致；若需更快可替换为 KD-tree/FLANN（未启用以保持一致性）

## 测试记录（2026-01-06）
- 命令：`./superpoint_match --img1 ../../assets/image1.png --img2 ../../assets/image2.png --model ../models/superpoint.onnx --no_display`
- 结果：img1=171, img2=188, matches=93，保存于 `results/match_20260106_153825.png`

## 新增参数
- `--max_kpts <int>`：限制每张图像最多保留的兴趣点数量；0 表示不限制（默认）。如果阈后/NMS 点数少于该值则全保留，若多于则按置信度从高到低截断到 `max_kpts`。

## 测试脚本（包含全部参数）
运行 `scripts/run_full_test.sh`，脚本会在缺少可执行文件时自动编译，并用以下完整参数运行：
```bash
./scripts/run_full_test.sh
```
你可在脚本顶部修改：H、W、NMS_DIST、CONF_THRESH、NN_THRESH、MAX_KPTS、DISPLAY_SCALE、NO_DISPLAY 等变量，覆盖所有配置选项。


## TODO:针对superpoint_lightglue.onnx模型，可以进行互检 + 去重

互检：仅接受满足 matches0[i]=j 且 matches1[j]=i 的匹配；
或者 对同一个 j 做去重：若发现多个 i 指向同一 j，只保留 mscores0 最大的那条。