# S232 — 四道守卫，边界那一格又漏了

日期：2026-12-28 · 版本：0.1.385 · 扫描工具：`scripts/变异.py`（skill 1.50.0）

## 1. 七块扫描

| 文件 | candidates | killed | survived | MS |
|---|---|---|---|---|
| `train/training_state.mbt` | 2 | 2 | 0 | 1.0 |
| `train/accum.mbt` | 38 | 38 | 0 | 1.0 |
| `train/regress.mbt` | 24 | 24 | 0 | 1.0 |
| `train/sweep.mbt` | 8 | 8 | 0 | 1.0 |
| `train/history.mbt` | 12 | 12 | 0 | 1.0 |
| `train/confusion.mbt` | 28 | 25 → **28** | 3（`:27`、`:30`、`:202`） | 0.8929 → **1.0** |
| `train/validate.mbt` | 7 | 6 → **7** | 1（`:139`） | 0.8571 → **1.0** |

`train/training_state.mbt` 只有 2 个候选：12.6 KB 里绝大部分是文档字段的键名与文案拼装，
变异射程内几乎没有算符落点。2/2 是分母小，不是「这块很干净」。

## 2. 三个真 survivor：`Confusion` 的两轴边界

`train/confusion.mbt`：

```text
:27   if truth < 0 || truth >= self.classes || predicted < 0 { return 0 }
:30   if predicted >= self.classes { return 0 }
:202  if truth < 0 || truth >= classes { "target class {truth} outside [0, {classes})" }
```

既有用例喂的是 `count(-1, 0)`、`count(0, 5)`（`classes` 只有 2）、目标类 `5`
（`train/confusion_guard_sprint44_wbtest.mbt:130`）与 `-1`（`:143`）——
和 S230 的图形一样：**远远越界与负号都试过了，`== classes` 这一格没有**。

`:30` 单独看比另外两条更贵，因为它被绕过之后**不崩**：

```text
at = truth * classes + predicted     // truth = 0, predicted = classes(2)
   = 0 * 2 + 2 = 2                   // 恰好是第 1 行第 0 列
```

也就是安静地返回另一格里的数字。用 `four_rows` 那张表，第 1 行第 0 列的值是 `2`，
所以期望值 `0` 与它不同 —— 这种「越界被读成邻居」的写法，任何只看「不崩溃」的用例都抓不到。

## 3. 第四个真 survivor：`every <= 1`，两个入口只有一处有判据

`train/validate.mbt:139`：

```text
if every <= 1 { "fit_validated needs every > 1 to leave a training split, got {every}" }
```

改成 `every < 1` 后存活。两个原因叠在一条守卫上：

- `every = 1` 从来没有被任何用例构造过。它会走后面的分裂守卫（`validate.mbt:164`）
  以「split left 0 training and N validation rows」拒绝 —— 那条文案说的是**数据**，
  而参数诊断说的才是 `every > 1`，两者指向不同；
- `every = 0` 更险：守卫被绕过之后 `i % every` 直接除零。

同句在 `train/accum_validated.mbt:38` **有**一条判据（`accum_validated_guard_sprint45_wbtest.mbt:74`）。
两个入口、一句话、一处有判据一处没有 —— 这类「同句不同入口」的缺口不会出现在覆盖率里，
因为被覆盖的是 `accum` 那份代码。

## 4. 新增用例

`train/boundary_sprint232_wbtest.mbt` 三条：

- **`count` 两轴边界**：`count(2, 0)`（越界行）、`count(0, 2)`（越界列，静默读到第 1 行第 0 列）、
  `count(2, 2)`；并且先压住最后一格合法值（`count(1, 0) == 2`、`count(1, 1) == 0`），
  否则三条 `== 0` 只是在压「什么都返回 0」。
- **`confusion_matrix` 目标类 `== classes`**：报 `"target class 2 outside [0, 2)"`；
  再补一条 `3` 证明越界值的来源不影响措辞（与 S182–S185 的「文案带原始值」一致）。
- **`fit_validated` 的 `every = 1` 与 `every = 0`**：都必须是**参数诊断**那条文案
  （`needs every > 1 to leave a training split, got 1` / `got 0`），
  而不是后面的分裂守卫文案。

## 5. 定向破坏

只跑 `moon test --target native -p walkzzz/torch/train`，`finally` 里把原文写回：

| 落点 | rc | 结果 | 点名 |
|---|---|---|---|
| `confusion.mbt:27` `>=` → `>` | 4294967295 | `PanicError`（越界取址） | `sprint232:42` |
| `confusion.mbt:30` `>=` → `>` | 2 | 267 中 266 过 1 红 | `sprint232:42` |
| `confusion.mbt:202` `>=` → `>` | 4294967295 | `PanicError` | `sprint232:61` |
| `validate.mbt:139` `<= 1` → `< 1` | 2 | 267 中 266 过 1 红 | `sprint232:88` |

四处 `finally` 还原后 `sha256` 与破坏前一致（四条 `restore True`）。

`:30` 是四条里唯一「不崩、只错值」的一条：它被杀的方式是断言红，而另外两条 `>=` 是越界取址崩。
同一个函数里两根轴，一根的越界表现为崩、另一根表现为读错邻居 —— 只写「会崩」的用例
只能盖住前者。

## 6. 修后复扫

```
train/confusion.mbt   28 candidates / 28 killed / MS 1.0
train/validate.mbt     7 candidates /  7 killed / MS 1.0
```

## 7. 一次自查返工

`moon test` 通过但 `moon check --deny-warn` 报 `train/boundary_sprint232_wbtest.mbt:62`
的 `targets` 未使用（第二条用例只用 `inputs`）。CI 的 `moon check --deny-warn` 是
`rc=1` 的硬门，所以改成 `let (inputs, _) = four_rows()`。
**「测试通过」不等于「能过门禁」**：`moon test` 不报未使用变量，两者是不同的门。
