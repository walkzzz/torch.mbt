# S234 / 0.1.387 证据：容差预算本身的那一格

日期：2026-12-28 · 任务：S234 · 版本：0.1.387 · 线：src

## 1. 变异扫描（`moon test --target native` 为杀死口径）

| 面对 | 文件 | 候选 | killed | survived | 状态 |
|---|---|---|---|---|---|
| 梯度校验的 exp 接缝 | `ops/exp_kernel.mbt` | 0 | — | — | **insufficient-data**（rc=3） |
| 数学内核 | `ops/math_kernel.mbt` | 7 | 7 | 0 | ok |
| 权重初始化 | `nn/init.mbt` | 8 | 8 | 0 | ok |
| LSTM | `nn/lstm.mbt` | 8 | 8 | 0 | ok |
| **容差** | `core/tolerance.mbt` | 9 → **9**（修后复扫） | 8 → **9** | **1**（`:81`）→ 0 | ok |
| 形状工具 | `core/shape.mbt` | 27 | 27 | 0 | ok |

共 59 个候选。`ops/exp_kernel.mbt`（940 B）射程内只有接线与策略，0 候选按纪律判
`insufficient-data`、rc=3，**不是** MS 1.0，与 `ir/op.mbt`、`train/nonfinite.mbt`、
`train/fit_accum.mbt` 同型。

## 2. 缺口：`core/tolerance.mbt:81` 的闭区间承诺

```text
diff <= self.atol + self.rtol * expected.abs()
```

这是一条**闭区间**：漂移恰好等于预算时算「在容差内」。改成 `<` 之后 9 个候选里
只剩它活着，原因是既有用例覆盖的是两头，不是中间那一格：

- `core/tolerance_nonfinite_wbtest.mbt` 问的是 `±inf`、`NaN` 三条**先决判断**（S65 的成果）；
- 其余用例喂的是 `1e-9` 这类「远小于预算」的正常漂移，或者明显越界的大漂移。

`diff == atol + rtol * |expected|` 这一格没有人构造过。与 S230（图索引上界）、
S232（`confusion` 两轴 `>= classes`）同一个形状，只是这次的「边界」不是索引，
而是**容差预算本身** —— 它不是一整格，而是一整个实数平面上的等值线。

## 3. 判据怎么落地

新增 `core/tolerance_boundary_sprint234_wbtest.mbt`（3 条）。全部用二进制精确可表示的数，
不拿容差去测容差：

| 用例 | 构造 | 断言的形状 |
|---|---|---|
| 预算上的等值点 | `rtol=1, atol=0`，`expected=1, actual=2`（漂移恰为 1.0） | 真；`4 → 8` 同真；负号两侧 `-1 → -2`、`-4 → -8` 同真 |
| 越界一格 | `expected=1, actual=2.5` | 假（否则上面几条只是「什么都允许」） |
| 两项相加 | `rtol=0.5, atol=1.0, expected=2 → 预算 2.0`，`actual=4` | 真；`4.5` 假 |
| 只走 atol | `rtol=0, atol=2, expected=0`，`actual=±2` | 真；`2.5` 假 |
| 预算按 expected 算 | `expected=0` 时 `rtol` 再大也只剩 `atol` | `rtol=100, atol=0, actual=0.5` 假；`atol=1` 时同输入为真 |
| 先决判断不被改坏 | `±inf`、`NaN` 五条 | 与 S65 一致 |

第二条用例特意先压住「恰好相等」，再压「越界一格」，再压「`expected` 不是 `actual`」——
三个方向都在，否则单独一条 `allows(1.0, 2.0)` 可以被「永远返回 true」满足。

## 4. 定向破坏

| 被改的行 | 改写 | rc | 点名的用例 | 结果 |
|---|---|---|---|---|
| `core/tolerance.mbt:81` | `diff <= atol + …` → `diff < atol + …` | 2 | `tolerance_boundary_sprint234_wbtest.mbt:24` 与 `:40` | 2 红 / 45 |

还原后 `core/tolerance.mbt` 的 SHA256 与改前一致（脚本内断言 `restore True`）。

## 5. 复扫

`core/tolerance.mbt` 9 候选 **9 killed**（MS 1.0）。其余五个面与第 1 节一致：
`core/shape.mbt` 27/27、`nn/init.mbt` 8/8、`nn/lstm.mbt` 8/8、`ops/math_kernel.mbt` 7/7、
`ops/exp_kernel.mbt` 零候选。

## 6. 计数

- `core` 包 42 → **45**（+3）。
- 全仓 `moon test --target all`：见 CHANGELOG 与台账提交时的实测数字。
- 台账：round 174、设计过程 72 → 75 条、变异账本 81 → 87 行。

## 7. 本轮新形状（写进 roadmap Phase 39）

1. **边界不一定是索引。** S230–S232 的边界都是「数组上界 + 1 那一格」，能靠构造下标钉住；
   容差的边界是一条**等值线**，要靠「让漂移恰好等于预算」的算术构造。
   「边界那一格从未被构造」这条纪律要对所有闭区间成立，不只对索引。
2. **两头都有用例、中间那一格没有，是这个形状的标准症状。** 无穷与 NaN 覆盖了极端，
   `1e-9` 覆盖了日常，`== 预算` 落在两者中间，谁都不管它。
3. **「永远返回 true」的探针。** 闭区间的断言天然容易写成只看真的一侧，
   必须同时压住「越界一格」与「预算是按 expected 算的」，否则把函数改成 `true` 也能过。
