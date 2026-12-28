# S229 — `beta = 0` 这个合法端点从来没被构造过

日期：2026-12-28 · 版本：0.1.382 · 扫描工具：`scripts/变异.py`（skill 1.50.0）

## 1. 四块扫描

| 文件 | candidates | killed | survived | MS |
|---|---|---|---|---|
| `tensor/format.mbt` | 10 | 9 | 1（`:174`，等价） | 0.9 |
| `ir/serialize.mbt` | 2 | 2 | 0 | 1.0 |
| `optim/plateau.mbt` | 8 | 8 | 0 | 1.0 |
| `optim/adam.mbt` | 16 | 14 → **16** | 2（`:36`、`:74`） | 0.875 → **1.0** |

`ir/serialize.mbt` 只有 2 个候选，原因是它的正文几乎全是 `String` 拼接与错误文案，
在变异射程内没有算符落点。2/2 是「这块面本来就小」，不是「这块面很干净」。

## 2. 唯一的等价 survivor：`tensor/format.mbt:174`

`checksum_matches` 的

```text
(tol: Double = 1.0e-3) ... (stored - computed).abs() <= tol * (1.0 + stored.abs())
```

把 `<=` 改成 `<` 后存活。判为**等价**而非缺口，理由是可分辨性问题：

- 容差 `1e-3·(1+|stored|)` 是十进制分数除以 `10^3`，`1e-3` 本身不是二进制小数；
- `stored` 与 `computed` 都是 f32 定量后的二进制值，二者的差也是二进制小数；
- 「差恰好等于 `1e-3·(1+|stored|)`」要求一个二进制差等于一个非二进制数，二者永不可能精确相等。

于是 `<` 与 `<=` 在**所有可达输入**上同值，不是缺判据。

`revisit_if`：如果容差改成二进制友好的常量（例如 `2^-10`），边界立刻可达，这条必须重扫，
并且**必须**补一条正好落在边界上的用例。

## 3. 真缺口：半开区间 `[0, 1)` 的下界

`optim/adam.mbt:36`（Adam）与 `:74`（AdamW）是同一句守卫：

```text
if !(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0) { ... }
```

把两处的 `beta1 >= 0.0` 改成 `> 0.0`（以及同句的 `beta2`），**两个 survivor 同时存活**。

原因在既有用例：`optim/ctor_guard_wbtest.mbt:61` 只压了区间的**上端**——
`beta1 = 1.0`、`beta2 = 1.5` 必须被拒，以及 `lr` 两个方向。全部用例里
**`beta = 0` 一次都没出现过**（`optim/nan_guard_sprint83_wbtest.mbt:93` 同句文案也只是复述上端）。

而 `beta1 = 0` 是「完全不要动量」这个常见配置，也就是半开区间里合法的那个端点。
守卫把端点拒掉，所有用例仍然全绿。

这与前四轮的形状不同，值得单独记：S225 是「下标恒 0」、S226 是「`beta`（仿射）恒 0」、
S228 是「向量恒 0」——三次都是**零作为加法的单位元把符号抹掉**。这一轮不是抹符号，
是**端点从未被构造**：区间写对了、文案写对了、拒绝路径也验过了，唯独「应当接受的那一端」
没有一条用例站上去。

## 4. 新增用例

`optim/adam_zero_beta_sprint229_wbtest.mbt` 两条：

- **接受面 + 行为面**（Adam）：`p = 1.0`、`g = 0.5`、`lr = 0.1`、`beta1 = beta2 = 0`、
  `eps = 0.5`。手算：`m = g = 0.5`、`v = g² = 0.25`、`bias1 = 1 - 0^t = 1`、`bias2 = 1`，
  `denom = 0.5 + 0.5 = 1`，一步更新 `0.05` → `p = 0.95`；第二步累加器不带旧值、更新量不变 →
  `p = 0.90`。取 `eps = 0.5` 是为了让手算值全是精确二进制小数，容差可以用 `1e-6`。
  「第二步与第一步同量」同时钉住 `bias1 = 1 - beta^t` 这个写法：若把 `1 - beta^t` 写成
  `beta^t`，第一步就错。
- **AdamW 同值**：`weight_decay = 0` 时 `beta = 0` 的更新与 Adam 相同（`p = 0.95`）；
  同一条里再压一次 `beta1 = -0.1` 仍报 `"Adam betas must be in [0, 1)"`，
  防止「收紧下界」被读成「可以把负值合法化」。

## 5. 定向破坏

逐行改一处，只跑 `moon test --target native -p walkzzz/torch/optim`，在 `finally` 里把原文写回：

| 落点 | 结果 | 点名 |
|---|---|---|
| `:36` | rc=2，165 中 164 过 1 红 | `optim/adam_zero_beta_sprint229_wbtest.mbt:31`（"adam and adamw accept beta of exactly zero…"） |
| `:74` | rc=2，165 中 164 过 1 红 | `optim/adam_zero_beta_sprint229_wbtest.mbt:52`（"adamw with beta of zero behaves like adam…"） |

还原后 `sha256(optim/adam.mbt)` 与破坏前一致（脚本内断言 `restore True`）。

## 6. 修后复扫

```
optim/adam.mbt   16 killed / 0 survived / MS 1.0
```
