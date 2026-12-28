# S228 — `l2_distance` 只在一边是零向量时被验过

日期：2026-12-28 · 版本：0.1.381 · 扫描工具：`scripts/变异.py`（skill 1.50.0）

## 1. 四块扫描

| 文件 | candidates | killed | survived | MS |
|---|---|---|---|---|
| `ops/bmm.mbt` | 4 | 4 | 0 | 1.0 |
| `ops/attention.mbt` | 7 | 7 | 0 | 1.0 |
| `ops/scatter.mbt` | 8 | 8 | 0 | 1.0 |
| `tensor/tensor.mbt` | 16 | 15 → **16** | 1（`:261`）| 0.9375 → **1.0** |

`bmm` / `attention` / `scatter` 三个小核一次全杀：它们的实现都是「切 batch → 复用
`matmul` / `softmax`」（`bmm`）或「窗口累加」（`scatter`），变异射程内的算符很少，
4 / 7 / 8 个候选就是全部。这三个数写成记录，不是写成「覆盖已经足够」。

## 2. 唯一的 survivor：`l2_distance` 的减号

`:261`：

```text
let d = self.data[i] - other.data[i]
acc = acc + d * d
```

`-` → `+` 之后，坐标差换成坐标和。全仓库唯一的值断言在
`tensor/device_move_sprint36_wbtest.mbt:98`：

```text
let a = Tensor::from_data([0.0, 0.0], [2])
let b = Tensor::from_data([3.0, 4.0], [2])
assert_eq(a.l2_distance(b), 5.0)
```

`a` 是零向量：`0 - 3 = -3` 与 `0 + 3 = 3` 平方后一样。于是「减号」这个唯一的算符
在这条用例上是不可分辨的，而 `b.l2_distance(a)` 只是把同一个式子换个方向的写法，
不是第二条判据。

与 S226 的 `batch_norm + beta`（`beta` 全 0）、S225 的 `log_softmax` `+ i`（`i` 恒 0）
是同一个形状：**判据的输入让被测的那个符号消失了**。三次都发生在「距离 / 仿射 /
下标」这类只在特定取值上才起作用的项上。

## 3. 新增用例

`tensor/l2_distance_nonzero_sprint228_wbtest.mbt` 一条，四个断言：

- 两边都非零：`a = [1,2,3]`、`b = [3,6,3]`，差 `(-2,-4,0)`，期望 `sqrt(20)`，
  容差 `1e-12`（`from_data` 的 f32 量化在这几个整数上是精确的，`sqrt` 只在最后一步）；
- 对称：`b.l2_distance(a)` 同值；
- 自身距离 `a.l2_distance(a) == 0`（差写成和会变成 `2·||a|| = 2·sqrt(14)`）；
- 只差一个坐标：`[1,2,3]` 对 `[1,2,4]` 距离恰为 `1`，两个方向都对。

## 4. 定向破坏

`:261` 的 `-` → `+`：断言红，点名
`tensor/l2_distance_nonzero_sprint228_wbtest.mbt:16`（第一条 `assert_true` 的
`msg` 里打出 `a.l2_distance(b) = 7.2111…`，want `4.4721…`）。还原后
`sha256(tensor/tensor.mbt)` 与破坏前一致。

## 5. 修后复扫

```
tensor/tensor.mbt   16 killed / 0 survived / MS 1.0
```

## 6. 一次环境事故（记在这里，因为它影响过一次复扫）

第一轮扫 `tensor/tensor.mbt` 时本机离线约 50 分钟，进程被硬杀。`变异.py` 每个候选都会
改写目标文件再还原，所以恢复后第一件事是核对工作区：`git status` 只显示 `.csiv/变异.json*`
两处，`git diff tensor/tensor.mbt` 为空（没有残留变异体），`.csiv/变异.json` 是**合法的**
单次运行摘要（`runs` 键本来就不存在，它是「最近一次」的指针而不是累计表），历史在
`.csiv/变异.jsonl` 里逐行追加、没有半行。确认后才重扫。

教训：**扫描进程与门禁不能并发**——两者都要读写同一批源文件；离线这类外部中断后，
先把「目标文件是否干净」和「jsonl 是否断行」核一遍，再谈重扫，不要直接重放。
