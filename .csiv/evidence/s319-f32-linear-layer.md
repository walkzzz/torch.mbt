# S319 / 0.1.472：`nn.F32Linear` —— f32 权重通路拿到模型层的入口

日期：2027-01-01
版本：`0.1.472`（tag `v0.1.472` → `0da0b7b`）
依据：0.1.469（`.csiv/evidence/s315-f32-weight.md`）交付了 `F32Weight` +
`linear_transposed_f32`，但下游在模型层用不上——`Linear` 的权重是 `Tensor`，
`Module::parameters` 的类型是 `Array[@tensor.Tensor]`，`F32Weight` 塞不进去。

## 1. 为什么是「加一层」而不是「给 Linear 加开关」

`Module::parameters` 返回 `Array[@tensor.Tensor]`，参数必须是 `Tensor`。f32 权重不是
`Tensor`（它没有 `Array[Double]` 容器）。三条路：

1. 给 `Tensor` 换存贮容器 → 跨全仓口径变更（`Tensor.data` 恒为 `Array[Double]`，
   61 个算子、序列化、后端声明都按这个约定），不在一片里收。
2. 给 `Linear` 加 `f32~` 开关、参数表按开关变长 → `count_parameters`、优化器、
   检查点三处同时变成条件分支，「有时在参数表里」这件事会到处漏。
3. **加一层 `F32Linear`** → 接口差异只剩一条（参数表只含 bias），能被文档和用例各钉一次。

选 3。

## 2. 接口

```moonbit
let infer = @nn.F32Linear::from_linear(trained_linear)  // 或 ::new(weight, bias~)
let y = infer.apply(x)                                   // 形状与 Linear::apply 一致
```

| 项 | `Linear` | `F32Linear` |
|---|---|---|
| 权重存贮 | `Tensor`（8 字节/元素） | `@ops.F32Weight`（4 字节/元素） |
| 权重可训练 | 是 | 否（常量） |
| `parameters()` | `[weight, bias]` | 只 `[bias]`（无 bias 时为空） |
| 前向 | `linear_transposed`（f64 累加） | `linear_transposed_f32`（**f32 累加**） |
| 与 f64 的数值关系 | — | 相对 ~1e-6（`in = 768`），**不是逐位** |
| 形状规则 | `[-1, in]` 往返 reshape | 同一份规则，逐条相同 |

显式拒绝两件事（都不是静默退化）：

- `x.requires_grad` 且梯度启用 → `linear_transposed_f32 needs a detached input: an f32 weight has no gradient`（消息沿用 0.1.469）；
- bias 长度不是 `out` → 构造期 `F32Linear bias must be [16]`，不留到前向。

## 3. 判据（`nn/f32_linear_sprint319_wbtest.mbt`，6 条）

| 用例 | 钉住什么 |
|---|---|
| 0.125 网格权重的**逐位相同** | nn 层没有多舍入一次（若建层时先 `to_tensor` 再回来必红） |
| 一般权重相对 5e-6 | f32 累加的上界 |
| rank-3 形状一致（`[2,3,8] -> [2,3,5]`） | 换层不会出现「一个吃 `[B,T,C]`、另一个只吃 `[B,C]`」 |
| 参数表只含 bias + `parameter_names` 对齐 + `count_parameters` | 「参数少了一个」是文档而不是意外 |
| 需要梯度的输入被拒 | 不静默断链 |
| bias 长度在构造期报 + `weight_bytes() == out*in*4` | 存贮确实减半、错误点就在 typo 旁边 |

计数：`nn` **274 → 280**（+6）、全仓 native **1892 → 1898**（+6），全绿。

**为什么第一条最有价值**：光有「相对 5e-6」这一条，在「两层都多舍入一次」的实现下也会绿；
只有在 f32 可精确表示的网格上要求逐位，才能把「建层那次之后不再舍入」这件事钉死。这条
写法与 0.1.469 的 `f32_weight_wbtest.mbt` 第一条同源。

## 4. 定向破坏（2 处，2 杀 / 3 杀）

| 破坏 | 结果 |
|---|---|
| `from_linear` 把 bias 丢掉（`bias=None`） | 2 条红：相对差、参数表（`0 != 1`） |
| `out_shape` 末轴写成 `in_features` | 3 条红：`cannot reshape [1, 24] into [1, 16]`、`[2, 96] into [2, 64]`、`[6, 5] into [2, 3, 8]` |

写回后 280/280。

## 5. 门禁与发布

- `moon check --deny-warn` 零 warning；`moon info` 让 `nn/pkg.generated.mbti` 增加 17 行（新类型进公开接口）。
- `check_errors` 要求两条新消息登记：已写 `F32Linear bias must be [`、`F32Linear expects last dim`（源文件 `nn/f32_linear.mbt`）。
- `quality_gate.ps1 -QualityOnly` **37/37** 两次；`check_roadmap_versions` 又一次要手改 roadmap 顶部版本到 `0.1.472`（`bump_version.mjs` 不改它）。
- claim `0.1.472`（src，`ffbc484`，先于代码）；release 行 `0.1.472 → 0.1.473`；tag `v0.1.472` → `0da0b7b`，`push --atomic` 一次成功。
- CI `53092348850` success、Release `53092349293`；注册表 `latest_version = 0.1.472`。

## 6. 未做 / 留给下一版

- **`linear_transposed_f32` 仍是「每行一遍」内核**：本版没把它两行化（S318 的手法同样适用，预期同为 1.0–1.2x），因为本版目标是「让下游能用上」，性能改动留到单独一版并按规定做交替 A/B。
- `linear_transposed_f32` 每次调用摊平一份 `rows × in` 的 f32 输入：批量前向会放大。定位仍是 decode（`rows` 小），已写入 `docs/limits.md`。
- `#15` / `#16` 的回复仍是草稿未外发；`#14`（rms_norm 已有）也未回复。
- 方案 2（`p` 方向多链展开）仍待定容差口径，用户未表态。
