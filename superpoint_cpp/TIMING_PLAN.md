# SuperPoint C++ 计时方案（待实现说明）

目标：在不改变现有推理/匹配逻辑的前提下，统计单次流程的耗时（两次推理、一次匹配、总耗时），便于后续扩展到视频多帧。

## 时钟选择
- 使用 `std::chrono::steady_clock`（单调递增、不受系统时间调整影响）。`high_resolution_clock` 可能是 `system_clock` 的别名，耗时统计不稳定，故不采用。
- 可在 `main.cpp` 顶部靠近辅助函数处增加别名：`using Clock = std::chrono::steady_clock;`

## 插入位置（基于当前 `main.cpp`）
1. 在创建 `SuperPointOnnx` 之后、首帧推理前：
   - `auto t0 = Clock::now();`
2. 首帧推理后：
   - 紧跟 `auto res1 = sp.run(img1_f);` 之后：`auto t1 = Clock::now();`
3. 次帧推理后：
   - 紧跟 `auto res2 = sp.run(img2_f);` 之后：`auto t2 = Clock::now();`
4. 匹配后：
   - 紧跟 `auto matches = matcher.match(...);` 之后：`auto t3 = Clock::now();`
5. 可视化生成后（保存前）：
   - 紧跟 `cv::Mat vis = drawMatchesImage(...);` 之后：`auto t4 = Clock::now();`

## 耗时计算与打印
在现有统计输出（检测点数/匹配数）后追加：
```cpp
double infer1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
double infer2_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
double match_ms  = std::chrono::duration<double, std::milli>(t3 - t2).count();
double total_ms  = std::chrono::duration<double, std::milli>(t4 - t0).count();
std::cout << "Timing (ms): infer1=" << infer1_ms
          << ", infer2=" << infer2_ms
          << ", match="  << match_ms
          << ", total="  << total_ms << std::endl;
```

## 多帧复用提示
- 若后续改为视频循环，请将 `SuperPointOnnx` 与 `Matcher` 实例移到循环外，只在循环体内刷新 `t0..t4`；打印即可得每帧耗时。无需修改本方案的计时代码。
