# S189 — S185 的规矩执行了，搜法错了：第三份拷贝漏在 `core/shape.mbt`

## 怎么找到的

覆盖率反向取证（`moon coverage analyze`），清单里两条同族零覆盖：

- `ops/util.mbt:34` — `broadcast_index_map` 的 `out_strides[od] == 0 → 0`
- `core/shape.mbt:193` — `reduce_grad_to_shape` 的 `out_strides[out_dim] == 0 → 0`

## 为什么这两条本该在 S181 之后就不存在

S181 找到过第一条，处置是**在测试文件头留一条注释**：

> One is *not* here and it is dead on purpose: `broadcast_index_map`'s
> `out_strides[od] == 0` arm cannot be reached because a zero axis makes the loop
> count zero.

S185 立的规矩是「删一处守卫之后，用同一算术 / 同一消息 / 借用注释全仓 grep 一遍」。
规矩执行了，grep 也跑了——**但它搜的是 S181 写下的标识符 `od`**，而第二份拷贝的循环变量
叫 `out_dim`：

```moonbit
// ops/util.mbt
let coord = if out_strides[od] == 0 { 0 } else { flat / out_strides[od] % out_shape[od] }

// core/shape.mbt
let coord = if out_strides[out_dim] == 0 { 0 } else { flat / out_strides[out_dim] % out_shape[out_dim] }
```

同算术、同结构、同注释口吻，标识符全改了。**规矩对，搜法错。**

## 为什么两份都走不到（算术）

`out_strides = contiguous_strides(out_shape)`，右起累乘：`stride[i] = shape[i+1..]` 的乘积。

- `stride[i] == 0` ⇔ 某个后继维为 0；
- 后继维为 0 ⇒ `numel(out_shape) == 0`；
- ⇒ 外层 `while flat < n` 一次都不进。

广播（被拓宽的轴）由**下一行**处理：`let c = if target[d] == 1 { 0 } else { coord }`。
那才是这个函数唯一要置零的地方。

## 处置

两处一并删除，各留注写明上面这段算术。**行为不变**：
`1325/1325`，`reduce_grad_to_shape` 的 5 条（`[2,3]→[3]`、`→[2,1]`、`→[1]`、`[1,3]→[3]`）
与 `broadcast_index_map` 的 2 条全绿。覆盖率清单少两行。

`ops/conv_refusals_sprint181_wbtest.mbt` 文件头补第三次复发记录，并把结论改写为：

> **删守卫之后要搜的是算术，不是行文。** `contiguous_strides(...)` 喂给一个 `== 0` 判断，
> 这个形状才是线索；包着它的标识符可以自由改名，而这一对里两个都改了。

## 同一族的其余成员（本轮核过，不再动）

| 位置 | 为什么留着 |
| --- | --- |
| `ops/einsum.mbt:55`（`dim == 0 → idx[i] = 0`） | `dim == 0` ⇒ numel 0 ⇒ 循环不跑；但它是 `rest % dim` 的**除零护栏**，不是判据 |
| `optim/sgd.mbt:230`（`None => ()`） | `norm > max_norm` 且 `max_norm > 0` ⇒ 该参数 `grad` 必为 `Some`（`grad_norms` 对 `None` 给 0），是模式匹配的安全分支 |
| `nn/init.mbt:180`（`None => zeros`） | 枚举全穷尽，注释已写「unreachable by construction」 |
| `ir/planner.mbt:171`（`no backend assignment covers the graph`） | 任一层全不可达必先被 `:123` 的 `no backend supports op` 拦住；保留是因为 `choice[nn-1] = last` 需要 `last >= 0` |

## 结果

- 版本 `0.1.345`。
- 无新增测试（该族的行为已有 7 条断言覆盖，删的是死分支）。
- 复用结论写回 S181 的测试文件头——错规则留在原地会被下一轮当先例引用（S185 的原话）。
