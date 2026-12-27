# S224 — 一个判据守两个轴时，只验一侧就等于只验一半

日期：2026-12-27 · 版本：0.1.377 · 扫描工具：`scripts/变异.py`（skill 1.50.0）

## 1. 这一轮选的四块

按「判据密集、又没进过扫描」排序，选了 `tensor/view.mbt`（35 个候选）、
`ops/reduce.mbt`（16）、`ops/elementwise.mbt`（18）、`tensor/create.mbt`（11）：
共 80 个候选。前三块都是形状/轴/归约的判据面，`create.mbt` 是构造函数的上界面。

| 文件 | candidates | killed | survived | MS |
|---|---|---|---|---|
| `tensor/view.mbt` | 35 | 34 | 1（`:136`）| 0.9714 |
| `ops/reduce.mbt` | 16 | 16 | 0 | 1.0 |
| `ops/elementwise.mbt` | 18 | 18 | 0 | 1.0 |
| `tensor/create.mbt` | 11 | 11 | 0 | 1.0 |

三块一次通过（MS 1.0）本身就是一条信息：`ops/reduce.mbt` 与 `ops/elementwise.mbt`
的判据几年前就被 S20–S60 那一串空集/NaN 轮次磨过，`create.mbt` 的上界在
`shape_limit_contract` / `size_overflow` / `arange_length` 三条用例里已经对齐。

## 2. 唯一的 survivor：`transpose` 的一句守卫守两个轴

`tensor/view.mbt:136`：

```moonbit
if a0 < 0 || a0 >= self.rank() || a1 < 0 || a1 >= self.rank() {
  raise @core.InvalidArgument("transpose dimension out of range")
}
```

`>=` 改成 `>` 之后只剩 1 个 survivor，而既有两条用例**恰好各占一个格子**：

- `tensor/create_view_sprint37_wbtest.mbt:26`：`transpose(-3, 0)`，`-3` 归一成 `-1`，
  走的是 **`a0 < 0`**；
- 同文件 `:33`：`transpose(0, 2)`，走的是 **`a1 >= rank`**；
- `tensor/view_negative_axis_sprint67_wbtest.mbt:42` 是负端 `a0 < 0` 的第二个副本。

于是 **`a0 == rank`** 这个格子没人碰过。放宽成 `a0 > rank` 后，`transpose(2, 0)` 在
rank 2 上会拿 `self.shape[2]` 去写 `out_shape[2]` —— 越界读成 `PanicError`，而报错面上
它应该是一句 `InvalidArgument`。这里的区别不是「少一条用例」，而是**拒绝面会从
`TorchError` 掉到进程级 panic**：调用方 `try { } catch { e => … }` 捕不到。

这不是「守卫写错」，而是**一句判据覆盖四个格子，用例只覆盖了其中两个**。
与 S223 的「多通道 / batch」是同一个形状：判据本身对，验的位置不全。

## 3. 新增用例

`tensor/view_transpose_axis_boundary_sprint224_wbtest.mbt`，一条：

- `(2, 0)`、`(0, 2)`、`(2, 2)` 三个越界组合必须报同一句
  `transpose dimension out of range`（把两个轴的边界钉在同一份判据上，
  将来若有人把守卫拆成两句、只改一句，这条仍然红）；
- 负端 `transpose(-2, -1)` 合法，且数据确实交换（`[1,2,3,4] → [1,3,2,4]`），
  免得上面三条只证明了「什么都会被拒」。

## 4. 定向破坏

`:136` 的 `a0 >= self.rank()` → `a0 > self.rank()`，只跑 `moon test --target native -p walkzzz/torch/tensor`：

```
- tensor/view_transpose_axis_boundary_sprint224_wbtest.mbt:12
  "transpose 的两个轴各自都要在恰好等于 rank 处拒绝"
```

点名了新用例，但**形态是进程崩溃**（`PanicError` 不是可捕获的 `TorchError`，
测试框架只能报「这个测试炸了」）。这正说明该格子在实现里是越界读而不是拒绝。
还原后 `sha256(tensor/view.mbt)` 与破坏前一致。

## 5. 修后复扫

同 seed（424）、同 `--cmd`、同 35 个候选：

```
tensor/view.mbt  killed 35 / survived 0 / MS 1.0
```

## 6. 结论

四块 80 个候选里只有 1 个真缺口，且是「守卫守两个轴、用例只验一侧」这种结构性遗漏。
判据层面没有新规则要立：上一轮的「只在一个坐标取 0 时才与正确值重合」已经覆盖它 ——
`a0` 与 `a1` 是同一个守卫的两个坐标。这一轮把它落成一句可查的写法：
**每个出现在 `||` 链里的边界，都要有一条第几把那个边界单独置真。**
