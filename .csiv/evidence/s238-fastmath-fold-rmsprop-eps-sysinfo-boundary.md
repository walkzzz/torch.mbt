# S238：折角的对称点、`eps` 的符号、`format_bytes` 的等号两侧

- **任务**：S238 / 发布 0.1.391（占用提交 `999f866`）
- **扫描**：十六个面、seed 2381，`.csiv/变异.jsonl` 追加 16 行（累计 144 行）
- **真缺陷 4 处**，**判等价 2 处**，**零候选 2 个面**

## 一、扫描面与数字（seed 2381）

| 面 | 候选 | killed | survivor |
| --- | --- | --- | --- |
| `core/mode.mbt` | 1 | 1 | — |
| `numerics/exp.mbt` | 27 | 27 | — |
| `numerics/pow.mbt` | 4 | 4 | — |
| `numerics/tanh.mbt` | 6 | 6 | — |
| **`numerics/fastmath.mbt`** | 40 | 38 | **`:113` `:142`** |
| `ops/embed.mbt` | 6 | 6 | — |
| `optim/decay.mbt` | 1 | 1 | — |
| `optim/groups.mbt` | 4 | 4 | — |
| `optim/plateau_state.mbt` | 3 | 3 | — |
| **`optim/rmsprop.mbt`** | 13 | 11 | **`:42` `:121`** |
| **`sysinfo/sysinfo.mbt`** | 2 | **0** | **`:33` `:34`**（MS = 0，整面零用例） |
| `train/best_weights.mbt` | 7 | 7 | — |
| `train/fit.mbt` | 1 | 1 | — |
| `train/metrics.mbt` | 10 | 10 | — |
| `optim/stateful.mbt` | 0 | — | `insufficient-data` |
| `optim/stepper.mbt` | 0 | — | `insufficient-data` |

## 二、四处真缺陷

### 1. `optim/rmsprop.mbt:42` —— `alpha` 的下界 `0` 是合法值

```text
if !(alpha >= 0.0 && alpha < 1.0)
```

`>=` 改 `>` 之后 `alpha = 0.0` 从「合法下界」变成「被拒」。既有用例的 `alpha` 是
`0.99`、`0.5` —— 中间值，两个端点都没碰过（`0` 与 `1` 都是构造边界）。

### 2. `optim/rmsprop.mbt:121` —— `eps` 是加在分母上

```text
let update = grad / (avg[i].sqrt() + self.eps)
```

`+` 改 `-` 之后存活，原因是既有断言在 `eps` 的符号上**不敏感**：

- 「第一步步长与梯度尺度无关」——`g` 在 `g / (|g| ± eps)` 里约掉，`eps` 只是一格抖动；
- 「稳定后每步走 `lr`」——同样只测量级。

`eps = 1e-8` 时 `+` 与 `-` 的差是 `2e-8` 量级，而容差是 `1e-5`。要杀它必须把 `eps`
调到与 `sqrt(avg)` 可比，再用闭式比对：`alpha = 0`（`avg = g^2`）、`eps = 0.5`、
`g = 1` → `1 - 1/(1+0.5) = 1/3`；`-` 版本给 `1 - 1/(1-0.5) = -1`。两个数不接近。

### 3/4. `sysinfo/sysinfo.mbt:33` `:34` —— 整包零用例

```text
:33  let mib = bytes.to_double() / (1024.0 * 1024.0)
:34  if mib >= 1.0
```

`sysinfo` 只支持 native（`supported_targets = "native"`、`native-stub: procstat.c`），
**此前一个用例都没有**，于是两个变异都活了下来，整面 MS = 0：

- `:33` 的 `*` 改 `/` → 除数变成 `1.0`，1 字节报 `1048576 MiB`；
- `:34` 的 `>=` 改 `>` → 恰好 `1048576` 字节掉进 KiB 分支，报 `1024 KiB`。

`format_bytes` 的**全部输出就是它的契约**（给人看的数字 + 单位），判据只能是闭式字符串：
`1048576 → "1 MiB"`、`1048575 → "1024 KiB"`、`0 → "0 KiB"`、`-1 → "n/a"`。

## 三、判等价两处：`numerics/fastmath.mbt:113` `:142`

```text
:113  if residual >= 0.5 {  // fast_sin_turns
:142  if residual >= 0.5 {  // fast_cos_turns
```

`>=` 在 `residual == 0.5` 那一格折进下一个八分圆（`-0.5`、`octant + 1`），`>` 则把
`+0.5` 留在原八分圆。**这一格既构造得出来、也已经在扫描里**：既有 `fastmath_wbtest`
的 `check_turns` 用 `i/400` 密扫一整圈，`t = 0.0625`（`i = 25`）给 `turns = 0.5`、
`octant = 0`、`residual = 0.5` **精确**命中，`t = 0.1875` 同理。

它存活的原因不是「没构造到」，而是**两个分支数学上等价**：八分圆方案的折角是
`sin` 的对称点，折过去之后 `sk * ca + ck * sa` 与不折的 `sa` 是同一个角的两种展开，

```text
>= :  octant 1, a = -π/8 → (√2/2)(cos(π/8) − sin(π/8)) = sin(π/8)
>  :  octant 0, a = +π/8 → sin(π/8)
```

差异只落在两个截断多项式各自的 `~1e-12` 尾部，而既有容差是 `1e-9`。定向破坏时整面
40 个变异里这两格恰好落在 survivor，与「构造到了但分不开」一致。

**`revisit_if`**：容差收紧到截断误差以下（`< 1e-12`），或改成逐位 golden（跨后端不一致
风险随之出现）时，这两格要重开。

## 四、定向破坏（逐行改一处、只跑该包、点名文件与行号、`finally` 还原后比 SHA256）

| 位置 | 改动 | 结果 | 点名 |
| --- | --- | --- | --- |
| `optim/rmsprop.mbt:42` | `alpha >= 0.0` → `alpha > 0.0` | killed（2 条用例报错） | `rmsprop_boundary_sprint238_wbtest.mbt:43` / `:66` → `core.TorchError.InvalidArgument` |
| `optim/rmsprop.mbt:121` | `sqrt() + eps` → `sqrt() - eps` | killed | `…:47` `alpha = 0 moved the weight to -1, expected 0.3333`；`…:70` `eps = 0.5 gave -1, expected 1 - 1/1.5` |
| `sysinfo/sysinfo.mbt:33` | `1024.0 * 1024.0` → `1024.0 / 1024.0` | killed | `format_bytes_boundary_sprint238_wbtest.mbt:22` `"1048576 MiB" != "1 MiB"` |
| `sysinfo/sysinfo.mbt:34` | `mib >= 1.0` → `mib > 1.0` | killed | `…:22` `"1024 KiB" != "1 MiB"` |

四次还原后 `git status --short` 对两份源码均为空（无半行残留）。

## 五、复扫（seed 2382）

`numerics/fastmath` 38/40（两格等价，理由见上）、`optim/rmsprop` 13/13、
`sysinfo/sysinfo` 2/2。

## 六、新用例

- `optim/rmsprop_boundary_sprint238_wbtest.mbt`（2 条）：
  `alpha = 0` 合法 + `alpha = 1` / `-0.1` 被拒（文案正是构造器的判据）；
  `eps` 加法项的闭式（`eps = 0.5`、`g = 1` 与 `g = 2` 两组），并显式对照「减法版本会到 -1」。
- `sysinfo/format_bytes_boundary_sprint238_wbtest.mbt`（1 条）：`format_bytes` 的
  1 MiB 等号两侧 + 倍数 + 小数 + 零 + 负数。

全仓用例 1427 → **1430**（native；另三个 target 1429，`sysinfo` 仅 native）（`optim` +2、`sysinfo` +1）。
