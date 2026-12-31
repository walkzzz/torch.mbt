# S312 — 4-D 注意力掩码沿 batch / head 轴广播（0.1.466）

日期：2026-12-31
线：src
基版本：0.1.465（并行线 S310 采纳 PR #12 `einsum` 步长里程表；其后 `b621608` 为 S311 N-G13 实况记录，不发号）
占号提交：`3ea6e57`（`chore(release): claim 0.1.466 (src line)`，已推送）

## 动机与范围

入站 issue #16（下游 moonmind / N-G18）报了两件事：

1. **API 硬限制（本版修）**：`mask` 必须恰好是 `[B, H, T, S]`，传 `[1, 1, 16, 16]` 直接
   `ShapeMismatch: attention mask shape [1, 1, 16, 16] must be [1, 8, 16, 16]`，而 `reshape`
   不能广播扩容——调用方想给一份共享掩码只能先物化 `H` 份（8× 内存 + 8× 拷贝）。
2. **端到端 prefill 慢 ~130 ms 的怀疑（本版不改代码，只做本仓核对）**：见末节。

本版范围：`scaled_dot_product_attention_4d` 的 rank-4 掩码在 batch 轴（`shape[0]`）与 head 轴
（`shape[1]`）上各自允许取 `1` 或取实际长度，取 `1` 的轴广播到全部 batch / head。rank-2
`[T, S]`、秩 3 拒绝文案、`BOOL` / 加性偏置两套语义、`causal` 合取、GQA 头映射均不变；公开签名
未变。

## 实现口径

- `ops/attention.mbt` 入口校验：4-D 掩码改为
  `(shape[0] == 1 || shape[0] == b) && (shape[1] == 1 || shape[1] == heads) && shape[2] == t && shape[3] == s`，
  其余报 `attention mask shape <shape> must be [<t>, <s>] or [<b> or 1, <heads> or 1, <t>, <s>]`。
- 共用块偏移 `sdpa_4d_mask_block_offset(mask_shape, bi, h, t, s)`：rank ≠ 4 返回 0；否则
  `m_heads = mask_shape[1]`，`b_src = if shape[0] == 1 { 0 } else { bi }`，
  `h_src = if m_heads == 1 { 0 } else { h }`，偏移 `(b_src * m_heads + h_src) * (t * s)`。
  **步长用掩码自身的 head 轴长度**，不是 query 的 `heads`——第一版写成 `heads` 时
  `[B, 1, T, S]` 的融合路立刻在逐位对拍里对不上（掩码每多一个 batch 就多跳 `heads` 块）。
- 三条执行路接入：
  - 组合路（有梯度 / 训练）：`m_batch = if m.shape[0] == 1 { 0 } else { i / heads }`、
    `m_head = if m.shape[1] == 1 { 0 } else { i % heads }`，`narrow(narrow(m, 0, m_batch, 1), 1, m_head, 1).reshape([t, s])`。
  - decode 融合路（`T = 1`）：`mask_base = sdpa_4d_mask_block_offset(mask_shape, bi, h, 1, s)`；
    删去不再使用的 `per_head_mask` 局部量（`--deny-warn` 下未使用即 error）。
  - prefill 融合路（`T > 1`）：`mask_head_base` 与逐头 `BOOL` 空行检查的基址同用该函数。
- 梯度：浮点偏置掩码带 `requires_grad` 时仍走组合路，`add(scores, mh)` 对 `narrow` 视图求梯度，
  自动微分沿广播轴累加回掩码原形状。

## 判据（新增 `ops/attention_mask_broadcast_sprint312_wbtest.mbt`，5 条）

| 用例 | 内容 | 结果 |
|---|---|---|
| prefill + 组合路逐位对拍 | `B=2, H=4, H_kv=2, T=3, S=5, Dh=4, Dv=3`；形状 `[1,1,T,S]` / `[B,1,T,S]` / `[1,H,T,S]` / `[B,H,T,S]` × BOOL / F64 偏置 / F32 偏置 × `causal` 真/假；组合路（q `requires_grad=true` 强制不走融合核）、prefill 融合路（`no_grad`）、展开后的全长掩码三者逐位相同；融合输出 `graph_size == 1`、`requires_grad == false` | 通过 |
| decode 融合路逐位对拍 | `T = 1, S = 6`，同四种形状 × BOOL / F64 偏置 × `causal` 真/假；decode 融合路与组合路、展开对照逐位相同 | 通过 |
| 广播掩码梯度累加 | `[1,1,T,S]` 偏置掩码带 `requires_grad`：`mask.grad` 长度 `T*S`，逐元素与物化 `[B,H,T,S]` 掩码梯度沿 batch/head 求和差 `< 1e-11` | 通过 |
| 形状拒绝文案 | `B=2, H=4, T=3, S=4` 下 `[1,2,3,4]`、`[3,1,3,4]`、`[1,1,2,4]`、`[1,1,3,5]` 在组合路与无梯度路都报 `attention mask shape [...] must be [3, 4] or [2 or 1, 4 or 1, 3, 4]`；秩 3 的 `attention mask must be [T, S] or [B, H, T, S], got rank 3` 不变 | 通过 |
| 整行屏蔽 | 广播 BOOL 掩码 `[1,1,3,4]` 第 1 行全零：组合路与 prefill 融合路报 `attention mask leaves query row 1 with no key`；`T=1` 全零 `[1,1,1,4]` 报 row 0 | 通过 |

测试数：`ops` 607 → **612**（+5）；全仓 native 1863 → **1868**（0.1.465 后实测 1863，本轮 +5）。
`moon check --deny-warn --target native` 通过。

## 未覆盖 / 边界

- `[1, H_kv, T, S]` 不按 GQA 组展开（head 轴既非 `1` 又非 `H` 仍拒）；要按 KV 头共享用
  rank-2 `[T, S]` 或自行 `repeat` 到 `H` 头。已写入 `docs/limits.md`。
- 广播只省调用方的物化（内存/拷贝），不改变数值：结果与先把掩码物化成 `[B,H,T,S]` 后再调
  逐位相同，本版不宣称速度提升（组合路每个头仍各自 `narrow` + `combined_block`，那是训练路；
  无梯度推理走融合路，直接按块基址读，不构造掩码张量）。
- 融合读取仍假定掩码底层数据连续（既有口径，`Tensor::from_data` / 常规构造均如此）；本次未
  引入非连续掩码支持。

## issue #16 另一半：端到端 prefill 慢 ~130 ms 的本仓核对

issue 原文列了三条嫌疑，本仓只读代码可以核对的：

1. 「`causal=true` 时掩码在算子内部每次调用重新物化一张 `[b,nh,t,s]`」：无梯度推理
   （`t > 1 && s > 0 && !needs_grad`）走 `sdpa_4d_prefill_fused` → `sdpa_fused_core`，该路不
   构造掩码张量，`causal` 只是块内 `col > row` 判定；alloc 只有输出、`scores`（`T*S`）、
   `out_raw`（`T*Dv`）与 `T > 64` 时的 `vt`。所以这条在无梯度 prefill 路上不成立。
2. 「带梯度时登记 VJP 闭包 + 每层一个节点」：若下游 `attention_cached` 在推理时仍处于
   `requires_grad=true` 的 Q/K/V（或浮点掩码）下，会回退组合路（每层 `B*H` 个切片、逐切片
   `narrow/reshape/matmul/softmax/concat` 建图）；这属于调用方是否套 `no_grad` 的问题，本仓
   无法从下游代码侧确认。
3. 「输出 `permute` + `reshape` 非连续物化」：在 `nn/kvcache` / `attention_cached` 下游调用侧，
   本仓本次不动。

结论：本版只关闭可复现的 API 硬限制这一半；端到端 130 ms 需下游用真实权重、`cmd/prof` 与
是否 `no_grad`、是否带 `permute/reshape` 分项复测，本仓不据此宣称端到端提速。

## 发布与核验

- 占号提交 `3ea6e57`（`chore(release): claim 0.1.466 (src line)`，已推）；实现 + bump + 文档提交
  `636a5c7`（`fix(ops): broadcast 4-D attention mask over batch and head axes (0.1.466)`，16 个文件，
  +685 / −35）；`docs/release-tags.md` 0.1.466 行已登记，next `0.1.467`、claimed `—`。
- 本地门禁 `pwsh -NoProfile -File scripts\quality_gate.ps1 -QualityOnly`：**37 / 37 ALL GATES PASSED**
  （`check_readme_sync --fix`、`check_eol --fix` 先跑过；`moon info` 已刷新 `pkg.generated.mbti`）。
- tag `v0.1.466` → `636a5c729d130da5c51545c2b0ea67e257201667`；`git push --atomic origin main refs/tags/v0.1.466`
  成功（`3ea6e57..636a5c7 main`）。
- CI run `52914594154`（head `636a5c7`）：9 / 9 success（Quality gates、Bench + memory probe、
  Coverage gate、Test ubuntu debug/release、Test windows debug/release、mtest external suite、Local mirror windows）。
- Release run `52914594271`（head `636a5c7`）：4 / 4 success（Verify release candidate、GitHub Release、
  Publish to mooncakes.io、Install the published module）。
- mooncakes 注册表 `https://mooncakes.io/api/v0/modules/walkzzz/torch`：`latest_version=0.1.466`、
  `build_status=success`（发布后 15 秒复读仍为 `success`）。
