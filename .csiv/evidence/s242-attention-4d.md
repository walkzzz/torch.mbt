# S242 / 0.1.396 — 4-D `scaled_dot_product_attention`（G-06）

## 规格（What / Why）

decoder 的注意力在 `ops` 层只有 3-D 入口，没有 `mask` / `causal` / `scale`；调用方只能自己拼
`einsum("bhqd,bhkd->bhqk")` + `softmax` + 掩码三元组，而 `masked_fill` 又不收 BOOL 掩码（G-39）。
本版补 4-D 入口，把「掩码 + 因果 + 缩放」收进一个签名。

```moonbit
pub fn scaled_dot_product_attention_4d(
  query : Tensor, key : Tensor, value : Tensor,
  mask~ : Tensor? = None, causal~ : Bool = false, scale~ : Double? = None,
) -> Tensor raise TorchError
```

- `q/k/v` 均为 `[B, H, T, D]` / `[B, H, S, D]` / `[B, H, S, Dv]`。
- `mask` 收 `[T, S]` 或 `[B, H, T, S]`；**BOOL 极性 = 非零即保留**（与 `masked_fill` 的「非零即填」相反，`combined_block` 内换一次）。
- `causal` 与 `mask` 按**合取**叠加，屏蔽发生在 `scale` 之后；`scale` 缺省 `1/sqrt(D)`。
- **不做 `dropout`**：ops 层没有训练态，永远开会让每次调用结果不同（用例必然 flaky），永远关则是摆设。
- **空行守卫**：`causal && T > S`、BOOL 掩码全零行、两者合取后为空 → `InvalidArgument`。理由：软清单下 softmax 会给均匀分布，是「什么都不看」的伪结果。

## 结构（Why 不是另写一份 4-D 反向）

`B*H` 逐片走既有 3-D 路径再 `concat` 回去。判据：只有一份掩码极性 / scale 实现，违反「一条规则一个主人」的第二个副本不会出现。

## 证据（可重跑）

| 项 | 命令 | 结果 |
| --- | --- | --- |
| ops 包 | `moon test -p walkzzz/torch/ops --target native` | 344/344（含新增 7 条） |
| 全仓 | 42 步 `scripts/quality_gate.ps1` | 42/42，`ALL GATES PASSED`（1441 用例） |
| 负向证明 A | 把 `combined_block` 里 causal 折成 `false` | 只有「掩码∧因果」用例红，纯 causal 用例仍绿（走 `causal_block`） |
| 负向证明 B | 把 `mask.data[i] == 0.0` 判定取反 | BOOL 极性用例红（999 顶出） |
| 还原校验 | `sha256 ops/attention.mbt` | `EE6D48AC249F21040A7B74ADD874B2980EBF1D9DEA019DF27A28F3047566F05B` |
| 发布 | `mooncakes.io/api/v0/modules/walkzzz/torch` | `latest_version=0.1.396`、`build_status=success`、`versions=388` |
| CI / Release | `gh run list --limit 2` | `52419657340` success / `52419657174` 四 job 全绿 |

## 本轮没覆盖

- **`dropout`**：显式不做（见上），不是「没测」。
- 浮点偏置掩码的「全屏蔽行」不检查（`-inf` / `-1e30` / 极小权重无阈值可分），写进 doc。
- `nn` 侧仍无 decoder 块（G-07/G-45），本版只到算子层。
