SuperPoint 仅提取描述子（FAST 提点）实施方案
===========================================

目标
----
- 使用 FAST 检测关键点，SuperPoint 只负责插值提取描述子，避免传回/处理 `semi` 热力图，减少数据搬运和部分推理开销，同时保持原有 `run()` 全流程可用。

代码改动点
---------
1) SuperPointOnnx 输出选择开关  
   - 新增成员 `bool descriptors_only_`（默认 `false`）。  
   - 保留现有 `output_names_full_ = {"semi", "desc"}`，新增 `output_names_desc_only_ = {"desc"}`。  
   - 构造函数接受可选布尔参数或提供 setter，用于选择模式。

2) 调整 `extractDescriptorsAt` 只取 desc  
   - `session_.Run` 改为使用 desc-only 输出列表。  
   - 不再解析 `semi`；从返回的 `desc` 张量形状获取 `Hc/Wc` 传给 `sampleDescriptors`。  
   - 维持输入张量零拷贝与空点集的早退。

3) 便捷接口（可选）  
   - 新增 `cv::Mat extractDescriptors(const cv::Mat& gray, const std::vector<cv::Point2f>& pts)`，内部调用改造后的 `extractDescriptorsAt`，调用方无需自己创建输出矩阵。

4) 示例程序更新  
   - `match_point_with_descriptor.cpp` 构造 `SuperPointOnnx` 时启用 desc-only 模式。  
   - 保留 FAST 检测与匹配流程，增加一行日志提示当前运行在 “desc-only” 路径。

5)（可选进一步优化）  
   - 重新导出仅包含描述子头的 ONNX，彻底跳过 `semi` 分支计算；若导出后验证精度/兼容性 OK，再切换默认模型。

验证与回归
---------
- 编译 superpoint_cpp（若已有构建可直接复用）。  
- 运行 `match_point_with_descriptor`，确认日志显示 desc-only，且匹配数量与基线一致或接近。  
- 记录运行时间，期望 host 端内存拷贝减少（semi 不再回传），总耗时小幅下降；若换用 desc-only ONNX，再评估推理时间变化。

迁移/兼容性
---------
- `run()` 原接口不变，保持完整输出以兼容现有脚本。  
- desc-only 模式为向后兼容的可选配置；旧调用无需修改。
- 实现时务必让 `run()` 继续使用全量输出列表，只在 `extractDescriptorsAt`/便捷接口中切换 desc-only，避免影响现有调用路径。

性能预期说明
-----------
- 仅切换输出列表时：模型编码器仍会同时计算检测与描述子分支，减少的是 `semi` 张量从设备/内存搬运和 CPU 侧解析，性能提升为“小幅”，需以实测为准。  
- 若改用仅描述子头的 ONNX：可进一步减少推理算力与带宽开销，预期提升更明显，但需重新导出模型并做精度对比。

实施顺序
-------
1. 修改头文件/实现文件以支持 desc-only 列表与开关。  
2. 更新 `extractDescriptorsAt` 逻辑。  
3. （可选）添加便捷接口。  
4. 更新示例程序构造与日志。  
5. 编译运行示例，记录结果。  
6. （可选）导出 desc-only ONNX 并重新验证。
