# S284 / 0.1.439：4-D 注意力的浮点掩码按加性偏置处理

## 1. 发现

`scaled_dot_product_attention_4d` 的文档从 0.1.396 起声明 `mask` 有两种形态：

- BOOL：非零 = 保留、零 = 屏蔽；
- 与分数同 dtype 的浮点掩码：**加性偏置**（`-inf` 填充、相对位置表等）。

实现里两处与这句话不一致：

1. **rank-2 共享掩码**：`shared_block` 只要看到 `m.rank() == 2` 就调用
   `combined_block`，没有检查 `bool_mask`。`combined_block` 把 `mask.data[...] == 0.0`
   当成「屏蔽」、非零当成「保留」，于是浮点偏置被读成开关：零偏置项被屏蔽，非零偏置
   项只是被保留且偏置值完全没加。
2. **rank-4 逐头掩码**：浮点分支执行 `scores = add(scores, mh)` 后把 `block` 设为
   `None`，没有套用 causal blocker；`causal=true` 被静默忽略，未来 key 上的大偏置
   直接进入 softmax。

两者的共同根因是把「加性偏置」和「keep/block 开关」当成同一条路径。

## 2. 修复（`ops/attention.mbt`）

- `causal_only`：`causal=true` 时单独构建一次 `causal_block`；`mask=None`、rank-2
  浮点、rank-4 浮点都用它作为 causal blocker。
- `shared_block`：
  - `mask=None` → `causal_only`；
  - rank-2 BOOL → `combined_block(m, causal, ...)`（保留与 causal 的合取和空行守卫）；
  - rank-2 浮点 → `causal_only`（偏置本身在每个头内 `add`）。
- 逐头循环：
  - rank-4 BOOL → 每头 `combined_block(mh, causal, ...)`，保持原语义；
  - rank-4 浮点 → 每头 `scores = add(scores, mh)`，随后 `block = causal_only`；
  - rank-2 浮点 → 每个头 `scores = add(scores, m)`，随后 `block = causal_only`。
- 校验顺序、GQA 映射、dtype 检查、空批/空头早退与输出形状不变。

## 3. 用例与修复前状态

`ops/attention_additive_mask_sprint284_wbtest.mbt` 共 4 条，先用修复前代码跑
`moon test --target native -p walkzzz/torch/ops -f "*s284*"`，4/4 失败：

| 用例 | 修复前失败 |
|---|---|
| rank-2 浮点偏置按加性处理 | `mismatch at 0: 25.8747900083961 vs 17.261661866689057` |
| rank-2 加性 + causal | `InvalidArgument: attention mask leaves query row 0 with no key`（零偏置 key0 被误当屏蔽，未来 key 又被 causal 屏蔽） |
| rank-4 逐头加性 + causal | `head 0 additive+causal mismatch at 0: 19.865188925446613 vs 10`（causal 被跳过） |
| rank-4 与广播 rank-2 一致性 | `shared and per-head additive masks differ at 0: 30 vs 22.6497039425662`（rank-2 被误读为开关） |

修复后同样的过滤命令 4/4 通过。参考实现 `s284_ref_additive_slice` 手算
`qkᵀ * scale + bias`、causal 覆盖为 `-1e30`、再调库的 `softmax` 与手写加权和，不拿
4-D 入口自己对自己。

## 4. 验证与计数

- `moon test --target native -p walkzzz/torch/ops -f "*s284*"`：4/4；
- `moon test --target native -p walkzzz/torch/ops`：**444/444**（440 → 444）；
- 全仓 native：**1720/1720**（1716 → 1720）；
- `moon fmt --check`、`moon check --deny-warn --target all`、`quality_gate.ps1 -QualityOnly`
  按发布流程复核。