# S186 — `einsum` 的六条拒绝，两条零覆盖、四条无人守

## 怎么找到的

S185 立了一条规矩：**删一处守卫之后，用同一算术 / 同一消息 / 借用注释全仓 grep 一遍。**
这一轮把那条规矩往前推一步——不再靠 grep 找兄弟，而是让覆盖率清单自己说话，
问「剩下的零覆盖 `raise` 里，哪些是**唯一一道**（不是第二道）？」

`moon coverage analyze` 给的答案在 `ir/einsum.mbt`：

```
ir/einsum.mbt:213  raise InvalidArgument("einsum operand repeats a label; diagonal form is not supported")
ir/einsum.mbt:243  found = true
```

两条同源。`label_in(labels, code, before)` 扫 `labels[0..before)` 找 `code`，命中就置
`found = true`（`:243`）；`:213` 拿它的返回值判「这个操作数重复了一个标签」。

## 实测（七条，全部符合预期）

探针 `ir/probe_einsum_s186_wbtest.mbt`，`einsum_infer_shape(einsum_attrs(spec), a, b)`：

| spec | a / b | 结果 |
| --- | --- | --- |
| `ij,jj->i` | `[2,3]` `[3,3]` | `InvalidArgument: einsum operand repeats a label; diagonal form is not supported` |
| `ij,jj->i` | `[2,3]` `[4,4]` | `ShapeMismatch: einsum label dimension disagreement: 3 vs 4` |
| `ii,j->j` | `[3,3]` `[3]` | `InvalidArgument: einsum operand repeats a label; diagonal form is not supported` |
| `ij,jk->ik` | `[2,3]` `[3,4]` | no error |
| `ij,jk->ik` | `[2,3]` `[5,4]` | `ShapeMismatch: einsum label dimension disagreement: 3 vs 5` |
| `ij,jk->iz` | `[2,3]` `[3,4]` | `InvalidArgument: einsum output names a label that neither operand carries` |
| `ij,jk->ii` | `[2,3]` `[3,4]` | `InvalidArgument: einsum output repeats a label` |

第一行同时到达 `:243`（`b` 的第二个 `j` 让 `label_in` 命中）与 `:213`（`seen >= 0` 让对角
判据成立）——**一条 spec 覆盖两处零覆盖**，此前没有任何测试写过「第二个操作数重复标签」。

第二行给出判据顺序：尺寸检查（`:195`）先于对角检查（`:212`），所以配 `[4,4]` 报的是尺寸。
这一点写进测试，否则后来的人调换两段顺序不会被发现。

## 处置

不改实现——六条拒绝都正确，问题只是**没人守着**。

新增 `ir/einsum_refusals_sprint186_wbtest.mbt`，3 条测试 / 7 组断言，按上表逐行钉住，
并保留一条合法收缩（`ij,jk->ik` → no error），证明六条拒绝说的是 spec 而不是推断坏了。

## 为什么值得单独发一版

`einsum` 的 spec 是一个小语言（`"ij,jk->ik"`），六条拒绝就是它的语法错误面。用户写错时看到
哪一句、顺序如何，全由这六行决定，而此前只有两条被间接验证。改坏一条的症状不是崩，是
**把用户的错拼当成合法**：把对角判断反过来，`"ij,jj->i"` 会被当成普通收缩接受，然后在
kernel 里算出一个形状与语义都不对的张量。

## 结果

- `1317 → 1320` 测试全绿。
- `ir/einsum.mbt` 覆盖率未覆盖行 `2 → 0`。
- `docs/errors.md` 无需改：六条消息此前都已登记，本版改的是它们的验证，不是它们的措辞。
- 版本 `0.1.342`。
