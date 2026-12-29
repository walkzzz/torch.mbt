# S255 · IR 词汇表 40 → 46（0.1.409，G12 第一切片）

- 版本：`0.1.409`（tag `v0.1.409`）
- 任务号：`S255`
- 风险档位：**M**（新增枚举变体 + 三处形状守卫，触碰 `ir` 的全部穷举清单）
- 判据结论：`blocking: false`，无 major 未关闭项

## 1. 这一版解决什么

缺口清单 G12 的原话是「`OpKind` 40 < `ops` 62」：`ops` 里内核已经正确，图里却写不出来。
解码器图上躲不开的 `exp` / `log` / `abs` / `sqrt` / `masked_fill` / `repeat` 全部缺失，
下游要么绕开 IR 直接调内核（丢掉规划器与跨后端一致性），要么在 IR 里用 `mul` 拼 `exp`
（丢掉「一个算子一条判据」）。

本版把 40 → 46；`46 < 62` 如实记录，剩下的（`log_softmax` / `gelu` / `leaky_relu` /
`sin` / `cos` / `masked_select` / `sort` / `index_add` / `tril` / 比较族）留给后续切片。

## 2. 改了什么

| 文件 | 改动 |
|---|---|
| `ir/op.mbt` | 枚举追加 `Exp, Log, Abs, Sqrt, MaskedFill, Repeat`；`to_str` / `arity` / `is_elementwise` 三个投影同步 |
| `ir/exec.mbt` | 六条执行路径：四个一元走同名前缀、`MaskedFill` 的填充值取 `attr(n.attrs, 0, 0.0)`、`Repeat` 把 attrs 转 `Array[Int32]` 后调 `@ops.repeat` |
| `ir/shape_infer.mbt` | 一元同形；`MaskedFill` 取广播形状；`Repeat` 右对齐取计数，三条具名拒绝（短/负/超限） |
| `ir/serialize.mbt` | `parse` 追加六个拼写 |
| 三张穷举清单 | `op_spelling_sprint29`（40 → 46）、`wasm_subset`（claimed 33 → 39）、`op_kind_contract_sprint166` |
| `ir/backend_contract_sprint15_wbtest.mbt` | 合同算术 40/33 → 46/39，排除仍 7 |
| `ir/op_coverage_wbtest.mbt` | 新增一条合并用例：六个算子逐元素对齐 eager + 三条 `Repeat` 拒绝 + `MaskedFill` 广播形状 |
| `docs/errors.md` | 三行新消息（`ir/shape_infer.mbt`） |
| `docs/architecture.md` / `limits.md` / `acceptance.md` / `README.mbt.md` / `CHANGELOG.md` | 计数 40→46、33→39；Phase 60；0.1.409 块 |
| `docs/usage.md` | §8.15 IR 词汇表 |

## 3. 定向破坏（9 处，9 杀）

| # | 破坏 | 结果 |
|---|---|---|
| M1 | `Log` 接成 `@ops.exp` | 1 红（形状全对，数值错） |
| M2 | `Sqrt` 接成 `@ops.abs` | 1 红 |
| M3 | `MaskedFill` 丢填充值（恒 0） | 1 红 |
| M4 | `Repeat` 忽略计数（全 1 即恒等） | 1 红（声明形状与产物不符） |
| M5 | 形状推断用「加」代替「乘」 | 1 红 |
| M6 | 负计数放行 | 1 红 |
| M7 | 计数短于秩放行 | 1 红（`shift` 变负，读尾） |
| M8 | 溢出检查去掉 | 2 红（一条期望、一条执行） |
| M9 | `MaskedFill` 不广播（返回 `inputs[0]`） | 1 红 |

三类失败模式本轮都没出现：无 PATCH-MISS（补丁串与 `moon fmt` 后的原文逐字对齐）、
无 COMPILE-ERROR、无「等价破坏」。

## 4. 数字

- `ir`：222 → **223**（合并用例）；全仓：1584 → **1585**，本地 `moon test` 全绿
- `moon check --deny-warn`：干净（探针文件不再入仓，这是 0.1.39x 那次 `moon publish`
  因 `nn/zz_probe_gqa_wbtest.mbt` 红失败后留下的规矩）
- 门禁：`quality_gate.ps1 -QualityOnly` **37 / 37**（bump 前后各一次）
- CI：`52489222522`（main）· Release：`52489222436`（v0.1.409，四 job）

## 5. 留给下一版的话

- **`OpKind` 没有注册表，五个投影各写各的 `match`。** 加一个变体是五次编辑加三张清单；
  编译器是唯一完整性检查，这既是便宜也是陷阱——漏掉 `parse` 不会报错，只会让图文档装载时
  变成 `UnknownOp`。下一批算子接进来时，先把五个投影一起写，再写执行。
- **属性是 `Double`，「计数」是浮点。** `Repeat` 的负值与溢出都在读取处判，判据必须断言
  **消息文本**而不是「抛了错」——`shift` 越界、负轴长、`Int32` 回绕是三种不同的错，
  三类都能抛出 `InvalidArgument`。
- **`MaskedFill` 的填充值只能放属性。** 操作数是值槽（id），dtype 由张量决定；把标量值当
  第三操作数就没有地方放它，这条在写 `exec` 时试过一次才确定。
