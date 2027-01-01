# S316 — 4-D 掩码的 `1 × 1` 广播：判据缺的那一格（0.1.470）

对应入站 `#16`（N-G18）的**掩码半边**。这条 issue 有两半：一半是「`[1,1,16,16]` 被拒、
只能自己物化 8 份」，另一半是「端到端 prefill 慢 130 ms」。本版收的是前一半。

## 1. 下游报的是什么

```
ShapeMismatch: attention mask shape [1, 1, 16, 16] must be [1, 8, 16, 16]
reshape([1, 8, 16, 16]) → cannot reshape [16, 16] into [1, 8, 16, 16]
```

`1` 的广播在 **0.1.466**（batch 轴、head 轴）与 **0.1.467**（`H_kv` 头组）已经放开，但当时
的用例只判「不报错」。于是下游照旧按「必须物化 `nh` 份」写代码：`repeat` 成 8 份，
8× 内存与 8× 拷贝——**能力在，证据不在，下游就按没有用**。

## 2. 本版补的判据（4 条，`atol = 0`）

`ops/attention_mask_broadcast_sprint316_wbtest.mbt`：

| 用例 | 比的是什么 |
| --- | --- |
| head 轴 `1`（`H=8, H_kv=4`） | `[1,1,T,S]` 与「物化成 8 份」逐位相同 |
| batch 轴 `1`（`b=2`） | `[1,H,T,S]` 与「每个 batch 各一份」逐位相同 |
| 两轴同时 `1` | `[1,1,T,S]` 与「物化成 `b·H` 份」逐位相同 |
| `[1,1,T,S]` BOOL 全 keep + `causal=true` | 与「不给掩码 + causal」逐位相同（BOOL 与因果的叠加顺序没被广播路径改掉） |

## 3. 破坏试验顺带说明「判据不能互相代替」

把 `sdpa_4d_mask_head_source` 的 `h / (heads / kv_heads)` 改成 `h`：

- 红的是 0.1.467 的四条（`attention_mask_kv_group_sprint313_wbtest.mbt`，
  `narrow [2, 3) out of range for size 2`：prefill / decode 融合 / 梯度 / BOOL 全行拒绝）；
- **新增的四条全绿**——它们只走 `m_heads == 1` 与 `m_heads == heads` 两条分支。

广播与头组是两件事，各自的用例不能互相代替；这也是为什么「放开过」不等于「有判据」。

## 4. 另一半为什么不在本版收

`causal=true` 时融合路径（`sdpa_fused_core`，`ops/attention_prefill_fused.mbt`）**根本不建掩码**：
因果在循环条件里判（`causal && col > row`），分配只有 `out / scores(t·s) / out_raw(t·dv)`
外加可选 `vt`。所以「每次调用重新物化 `[b,nh,t,s]`」这条嫌疑与代码不符。

真正会把集成切走的是 `needs_grad`：

```
let needs_grad = is_grad_enabled() && (q.requires_grad || k.requires_grad || v.requires_grad || mask_needs_grad)
if t == 1 && s > 0 && !needs_grad { decode_fused }
if t > 1 && s > 0 && !needs_grad { prefill_fused }
```

任何输入带 `requires_grad`、或有梯度的浮点掩码，都会落回「逐头 `matmul` + 6 个中间张量 +
`concat`」的组合路径。下游那份 `attention_cached` 若在 `grad_enabled` 或 `requires_grad` 上下文里
跑，单算子基准（无梯度）赢 0.5 ms/层，端到端却输 130 ms——这条假设与实测方向一致，但**没有
在下游机器上复核过**，所以本版只把它写成待核项，不写成结论。

## 5. 判据与发布

- `ops` 565 → 569（+4）、全仓 native 1884 → 1888（+4），全绿。
- `quality_gate.ps1 -QualityOnly` 37/37（feat 后、release 行后各一次）。
- tag `v0.1.470` → `3b45cb7`，`push --atomic` 一次成功（`bc972f4..3b45cb7`）。
- CI `53083662964` **success**（4m6s）；Release `53083663433` **success**（5m14s）；
  注册表 `latest_version = 0.1.470`。
- 下游该改的一行：掩码传 `[1,1,T,S]`；GQA 想按 KV 组不同就传 `[1,H_kv,T,S]`，别再 `repeat`。
