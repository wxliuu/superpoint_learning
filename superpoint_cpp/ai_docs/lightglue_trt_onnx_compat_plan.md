# LightGlue TRT-ONNX 兼容改造实施方案（方案A-2.1）

更新时间：2026-02-03

## 背景与问题

将模型文件从 `superpoint_lightglue.onnx` 更换为 `superpoint_lightglue.trt.onnx` 后，程序在初始化阶段报错：

```
what():  [LightGlueOnnx] Failed to resolve output names
```

当前实现中，`LightGlueOnnx` 会在 `resolveIoNames()` 里按固定输出名解析：

- `matches0` / `matches1`
- `mscores0`（或 `matching_scores0`）/ `mscores1`（或 `matching_scores1`）

TRT/优化后的 ONNX 常见变化是：graph output 名称被重写（如 `output_0`…），甚至输出数量从 4 路缩减为 2 路，导致上述“按名字解析”失败。

本方案目标：

1) 兼容旧模型（输出名稳定时不改行为）
2) 兼容新模型（输出名变化 / 仅2路输出时仍可运行）
3) 若模型确实提供 4 路输出，则启用 `matches0<->matches1` 的 mutual check（互为验证）
4) mutual check 下 score 融合采用：`min(scores0, scores1)`
5) 当 `output_count==2` 时，允许索引兜底 `0=matches, 1=scores`，并退化为单向匹配 + 打印 warning

## 现状（关键代码位置）

文件：`superpoint_cpp/src/LightGlueOnnx.cpp`

- 输出名解析失败直接抛异常：`resolveIoNames()`（约 `#L117`）
- 推理阶段固定绑定 4 路输出：`BindOutput(matches0/matches1/mscores0/mscores1)`（约 `#L220`）
- 最终匹配仅使用 `matches0 + mscores0` 生成 `cv::DMatch`（约 `#L317`）

文件：`superpoint_cpp/src/LightGlueOnnx.h`

- 当前没有“模型是否提供反向输出”的状态变量

## 总体改造点

改动主要集中在两处：

1) IO 名称解析与输出绑定：支持 4 路/2 路两种模型形态
2) 匹配输出后处理：若存在反向输出则做 mutual check，否则单向匹配

并建议同时增强：

- 输出 dtype 兼容：`scores` 可能为 FP16，`matches` 可能为 INT32
- 诊断日志：打印实际 outputs 列表，避免盲猜

## 详细实施步骤

### Step 1：引入“反向输出可用性”状态

文件：`superpoint_cpp/src/LightGlueOnnx.h`

新增成员变量：

- `bool has_reverse_outputs_ = true;`

含义：

- `true`：模型提供 `matches1/mscores1`，启用 mutual check
- `false`：模型仅提供 2 路输出（或无法解析反向输出），退化为单向匹配

### Step 2：改造 `resolveIoNames()`（4路优先 + 数量兜底）

文件：`superpoint_cpp/src/LightGlueOnnx.cpp`

#### 2.1 输入名解析保持不变

继续沿用：

- `kpts0/kpts1/desc0/desc1`（兼容 `keypoints0/keypoints1/descriptors0/descriptors1`）

#### 2.2 输出名解析改为分支策略

伪代码：

```cpp
bool ok_by_name =
  selectName(outputs, {"matches0"}, name_matches0_) &&
  selectName(outputs, {"matches1"}, name_matches1_) &&
  selectName(outputs, {"mscores0", "matching_scores0"}, name_mscores0_) &&
  selectName(outputs, {"mscores1", "matching_scores1"}, name_mscores1_);

if (ok_by_name) {
  has_reverse_outputs_ = true;
} else {
  // 打印 outputs 列表（name）
  warn("resolve by name failed; fallback by output_count");

  // 稳健做法：不要假设 output 的顺序就是 matches0/matches1/mscores0/mscores1。
  // 只要能把“实际输出名”都绑定出来，语义映射可以在拿到 tensor 后（结合 dtype/shape/n0/n1）再推断。
  if (output_count == 4) {
    has_reverse_outputs_ = true;
    enable_fallback_output_binding(outputs);  // 绑定 outputs[0..3]，语义在 Step 4 推断
  } else if (output_count == 2) {
    has_reverse_outputs_ = false;             // 无反向输出，后处理退化为单向
    enable_fallback_output_binding(outputs);  // 绑定 outputs[0..1]，并在 Step 4 推断 matches/scores
    warn("only 2 outputs; mutual check disabled; one-way matching");
  } else {
    throw runtime_error("unsupported output_count=N; print outputs list");
  }
}
```

#### 2.3 `output_names_` 也要动态构造

当前实现固定 4 路输出名（会导致 2 路模型在 BindOutput 阶段失败）。

改为：

- 永远包含：`matches0, mscores0`
- 仅当 `has_reverse_outputs_==true` 时追加：`matches1, mscores1`

说明（稳健4路映射的关键点）：

- 当 `ok_by_name==true` 时，`matches0/mscores0/matches1/mscores1` 的“语义名”是可靠的，可以继续沿用上述动态构造方式。
- 当 `ok_by_name==false` 时，不再依赖 `output_names_`（语义名），而是进入“fallback 输出绑定模式”：
  - 绑定模型真实的 outputs 名称列表（2路或4路）
  - `match()` 运行后再用 dtype/shape/n0/n1 做语义映射（见 Step 4 的“语义推断”）

重要澄清（与当前代码结构对齐）：

- 在当前 `LightGlueOnnx.cpp` 的实现里，实际推理走的是 `Ort::IoBinding` 的 `BindOutput(...)` 路径；`output_names_` 变量本身并不会直接参与 `Run()`。
- 因此，为了兼容 2 路/4 路输出，必须改的是“BindOutput 绑定哪些输出名”的集合；`output_names_` 的动态构造仅用于内部一致性/未来可能的 `Run(..., output_names_)` 路径（可选）。

### Step 3：改造推理绑定（BindOutput 按可用输出绑定）

文件：`superpoint_cpp/src/LightGlueOnnx.cpp`

`run_with_binding` lambda 中：

- 总是绑定：
  - `BindOutput(name_matches0_)`
  - `BindOutput(name_mscores0_)`
- 仅当 `has_reverse_outputs_` 为真时，再绑定：
  - `BindOutput(name_matches1_)`
  - `BindOutput(name_mscores1_)`

补充：fallback 输出绑定模式

- 若 Step 2 进入 fallback 模式，则不使用 `name_matches0_...` 这些语义名来绑定。
- 而是直接遍历 `output_name_storage_`（或缓存的 `fallback_output_names_`）：
  - `for each out_name: binding.BindOutput(out_name.c_str(), memory_info_)`
- 这样无论模型把输出名改成 `output_0` 还是其它形式，都能确保拿到所有输出 tensor，供 Step 4 推断语义。

注：文档中出现的 `enable_fallback_output_binding(outputs)` 为“概念性伪代码”，落地实现建议是：

- 增加一个成员 `fallback_mode_`（bool）与 `fallback_output_names_`（vector<string>）
- 当按名解析失败且 `output_count` 为 2/4 时：
  - `fallback_mode_ = true`
  - `fallback_output_names_ = output_name_storage_`（按 session 实际输出名缓存）
- 推理时：
  - `if (fallback_mode_)` 走“遍历 fallback_output_names_ 绑定输出”的路径

### Step 4：改造输出映射与 shape/elem 校验

文件：`superpoint_cpp/src/LightGlueOnnx.cpp`

输出 tensor 取回后：

- 必须拿到：`matches0_tensor`、`mscores0_tensor`
- 若 `has_reverse_outputs_==true`：
  - 必须再拿到：`matches1_tensor`、`mscores1_tensor`（缺则返回 `false`）

`element_count` 校验：

- 必检：
  - `matches0_elem == n0`
  - `mscores0_elem == n0`
- 仅在 `has_reverse_outputs_` 时必检：
  - `matches1_elem == n1`
  - `mscores1_elem == n1`

补充：fallback 模式下的“语义推断（稳健4路映射）”

当 Step 2 进入 fallback 输出绑定模式时，`output_tensors + output_tensor_names` 的顺序/名称均不可信，需要在运行后推断：

1) 先按 dtype 将输出分组（需要通过 `tensor.GetTensorTypeAndShapeInfo().GetElementType()` 获取）：
   - `matches` 候选：`INT64` 或 `INT32`
   - `scores` 候选：`FLOAT` 或 `FLOAT16`
2) 对于 4 路输出：
   - 期望恰好得到：2 个 `matches` 候选 + 2 个 `scores` 候选
   - 利用 `element_count` 与 `n0/n1` 做方向分配：
     - `matches0`：`elem == n0` 的那一个（若存在）
     - `matches1`：`elem == n1` 的那一个（若存在）
     - `mscores0`：`elem == n0` 的那一个（若存在）
     - `mscores1`：`elem == n1` 的那一个（若存在）
   - 若出现 `n0==n1` 导致 `elem` 无法区分：
     - 进一步用内容自洽性做判别（抽样若干元素即可）：
       - matches 中 `-1` 通常表示 unmatched，判别时应忽略 `-1`，只对 `v>=0` 的元素做统计
       - 对每个候选 matches tensor，计算一个“值域合法性得分”（示例）：
         - `valid = count(v>=0)`
         - `in_range = count((v>=0) && (v < n_other))`
         - `score = in_range / max(valid, 1)`
       - 候选 A 作为 `matches0` 时使用 `n_other=n1`，候选 B 作为 `matches1` 时使用 `n_other=n0`（反之亦然）
       - 先选择能最大化 `score(matches0) + score(matches1)` 的分配方式，并打印 warning（说明因 `n0==n1` 发生歧义，已使用内容判别）
     - tie-breaker（更稳健，建议实现）：
       - 若两种分配的 `score(matches0) + score(matches1)` 非常接近（例如差值 < 1e-3），再用“互检可行性”打破平局：
         - 对每种分配，计算一个 mutual 计数 `mutual_cnt`：
           - 遍历 `i in [0, n0)`，令 `j = matches0[i]`
           - 若 `j<0` 跳过；若 `j>=n1` 跳过
           - 若 `matches1[j] == i` 则 `mutual_cnt++`
         - 选择 `mutual_cnt` 更大的那种分配
         - 若仍平局：
           - 维持默认分配（例如按候选列表顺序），并打印强 warning（提示无法可靠区分，mutual check 结果可能偏低）
     - mscores 归属 tie-breaker（最终口径，建议实现）：
       - 背景：当 `n0==n1` 且两个 `mscores` 候选都是 float 且长度相同，仅靠 dtype/element_count 可能无法区分 `mscores0` 与 `mscores1` 的归属。
       - 前置：先通过上述规则确定 `matches0` 与 `matches1` 的归属（必要时已用 mutual_cnt 破局）。
       - 对两个 float 候选（记为 `S_a`、`S_b`），存在两种分配：
         - 分配A：`mscores0 = S_a`，`mscores1 = S_b`
         - 分配B：`mscores0 = S_b`，`mscores1 = S_a`
       - 对每种分配，计算一个“matched/unmatched 可分性”指标（示例）：
         - 对 `mscores0`：
           - `M0 = { mscores0[i] | matches0[i] >= 0 }`
           - `U0 = { mscores0[i] | matches0[i] < 0 }`
           - 统计稳定性小约束（建议实现）：
             - 仅当 `|M0| >= min_sep_samples` 且 `|U0| >= min_sep_samples` 时才计算可分性，否则记 `sep0=0` 并打印 warning
             - 建议默认：`min_sep_samples = 16`
           - `sep0 = mean(M0) - mean(U0)`（忽略 NaN/Inf；集合为空或样本不足则 sep0=0）
         - 对 `mscores1`（同理）：
           - `M1 = { mscores1[j] | matches1[j] >= 0 }`
           - `U1 = { mscores1[j] | matches1[j] < 0 }`
           - 同样应用 `min_sep_samples` 的样本数约束
           - `sep1 = mean(M1) - mean(U1)`（忽略 NaN/Inf；集合为空或样本不足则 sep1=0）
         - 总分：`sep = sep0 + sep1`
       - 选择 `sep` 更大的分配作为 `mscores0/mscores1` 的归属，并打印 warning（说明在 `n0==n1` 下使用分数可分性做归属判别）。
       - 若 `sep` 也几乎相同（例如差值 < 1e-4）：
         - 维持默认分配（例如按候选列表顺序），并打印强 warning（提示无法可靠区分 mscores 归属，可能影响最终阈值筛选与 mean_score 统计）。

实现增强（可选但推荐）：

- 为降低离群点对 mean 的影响，可将 `mean(M) - mean(U)` 替换为更稳健的统计量（择一实现即可）：
  - `median(M) - median(U)`（更抗离群点）
  - 或“截尾均值差”：对 M/U 各自去掉两端 p%（例如 10%）后再求均值
3) 对于 2 路输出：
   - 按你指定的“索引兜底默认值”先分配（两种候选分配都要尝试）：
     - 分配A：`out[0] -> matches`，`out[1] -> scores`
     - 分配B：`out[0] -> scores`，`out[1] -> matches`（当 dtype 不符合时自动交换）
   - 2 路输出存在两种常见语义表示（需要二选一推断）：

     - 模式A：index-vector matches（与旧实现一致）
       - 期望：
         - `matches` dtype 为 int（INT64/INT32），`scores` dtype 为 float（FLOAT/FLOAT16）
         - `matches.element_count == n0`，`scores.element_count == n0`
       - 解释：
         - `matches[i] = j`（或 -1），`scores[i]` 与 `matches[i]` 对应

     - 模式B：pairs matches（最终需要支持的 TRT-ONNX 形态）
       - 触发条件：模式A验证失败后，继续尝试模式B（并打印一次 warning：启用 pairs 模式）
       - 期望：
         - `matches` dtype 为 int（INT64/INT32），`scores` dtype 为 float（FLOAT/FLOAT16）
         - `matches` 的 shape 末尾维度为 2（例如 `[K, 2]`、`[1, K, 2]` 等），且 `matches.element_count == 2*K`
         - `scores.element_count == K`（与 pairs 的 K 对齐）
       - 解释：
         - `matches[k] = (i, j)`，`scores[k]` 为该 pair 的置信度
       - 输出生成规则（后处理）：
         - 对每个 k：
           - 读取 `(i, j)`；若 `i` 或 `j` 越界则丢弃（`0<=i<n0` 且 `0<=j<n1`）
           - `sc = scores[k]`，若 `sc < score_thresh_` 则丢弃
           - 生成 `cv::DMatch(queryIdx=i, trainIdx=j, distance=1-sc)`
         - 去重建议（保持与旧 index-vector 行为尽量一致）：
           - 若同一个 `i` 出现多个候选 `j`，保留 `sc` 最大的那个（best-per-queryIdx）

   - 若模式A/B都无法通过基本验证：
     - 打印强 warning + 输出列表（name/dtype/shape/elem_count），返回 `false`
4) 推断完成后再执行本节前半部分的 element_count 校验；若校验失败：
   - 打印每个 output 的 name/dtype/shape/elem_count，返回 `false`

补充：关于 element_count/shape 的前提假设（最终口径）

- 本方案支持两种 `matches` 表示：
  - index-vector matches：`matches`/`mscores` 的 `element_count` 与 `N0/N1` 对齐（旧模型常见）
  - pairs matches：`matches` 为 `[..., 2]` 的 pair 列表，`mscores` 长度为 K（TRT-ONNX 常见）
- 当模型只输出 2 路时（无 `matches1/mscores1`），mutual check 必然不可用；无论 index-vector 还是 pairs，均退化为单向匹配 + warning（见 Step 5.3）。

### Step 5：实现 mutual check（互为验证）并用 min 融合分数

文件：`superpoint_cpp/src/LightGlueOnnx.cpp`

#### 5.1 互检开启条件

`has_reverse_outputs_ == true`

#### 5.2 互检规则

对每个 `i in [0, n0)`：

- `j = matches0[i]`，要求 `0 <= j < n1`
- 要求 `matches1[j] == i`，否则丢弃
- score 融合：
  - `sc = min(scores0[i], scores1[j])`
- 阈值：
  - `if (sc < score_thresh_) continue;`
- 输出：
  - `DMatch(queryIdx=i, trainIdx=j, distance=1-sc)`

#### 5.3 2 路输出退化策略

当 `has_reverse_outputs_ == false`：

- 保持原单向逻辑（使用 `matches0 + mscores0`）
- 仅在首次运行打印一次 warning（避免刷屏）：
  - `"[LightGlueOnnx] only 2 outputs; mutual check disabled; fallback to one-way matching"`

### Step 6（建议同时做）：dtype 兼容（INT32 / FP16）

原因：TRT/优化链路常将输出 dtype 改为 `INT32` 或 `FLOAT16`，当前代码硬读 `int64_t` / `float` 有潜在崩溃或错误结果风险。

处理策略：

- `matches*`：允许 `INT64` 或 `INT32`
  - 若是 `INT32`：逐元素转换成 `int64_t` 再进入后处理
- `mscores*`：允许 `FLOAT` 或 `FLOAT16`
  - 若是 `FLOAT16`：逐元素转换成 `float`（只在后处理读取使用，避免全量复制可按需转换）

若 dtype 不在允许集合内：

- 打印 dtype，并返回 `false` 或抛异常（建议返回 `false` + 明确日志）

### Step 7：诊断日志增强（便于定位 TRT 模型实际输出）

在以下场景打印 outputs 列表（name，建议附带 dtype/shape）：

- 按名字解析失败进入兜底时
- `output_count` 非 2/4 直接报错时

输出样例（建议）：

```
[LightGlueOnnx] Model outputs (count=2):
  [0] name=output_0 type=INT32 shape=[1, N0]
  [1] name=output_1 type=FP16  shape=[1, N0]
```

## 验证与验收标准

### 编译与运行

- 重新编译 `superpoint_cpp`
- 运行 `./match_point_with_lightglue`

### 验收标准

1) 使用旧模型 `superpoint_lightglue.onnx`：
   - 行为不变（匹配数量、mean_score、运行稳定）
2) 使用新模型 `superpoint_lightglue.trt.onnx`：
   - 不再出现 `Failed to resolve output names`
   - 若模型输出 4 路：启用 mutual check，匹配结果合理
   - 若模型输出 2 路：打印一次 warning，退化单向匹配仍可运行
     - 若 `matches0` 为 index-vector：`matches.element_count == N0` 且输出 matches > 0
     - 若 `matches0` 为 pairs（例如 shape `[K,2]`）：输出 matches > 0，且 `mean_score` 有限（非 NaN）
3) 若输出 dtype 为 FP16 / INT32：
   - 程序不崩溃，结果不出现明显异常（NaN/全空等）

## 影响范围与回滚

影响范围：

- `LightGlueOnnx` 的输出解析、推理绑定、后处理匹配逻辑

回滚策略：

- 保留旧按名解析路径作为首选；若需要回滚，可将兜底逻辑与 mutual check 逻辑禁用恢复到原实现
