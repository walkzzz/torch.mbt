# S233 / 0.1.386 证据：三个参数守卫、一个 split 方向，与一处判不了的种子派生

日期：2026-12-28 · 任务：S233 · 版本：0.1.386 · 线：src

## 1. 变异扫描（`moon test --target native` 为杀死口径）

| 面对 | 文件 | 候选 | killed | survived | 状态 |
|---|---|---|---|---|---|
| 训练收尾 | `train/fit.mbt` | 1 | 1 | 0 | ok |
| epoch 循环 | `train/epoch_run.mbt` | 14 | 14 | 0 | ok |
| 诚实验证 | `train/evaluate.mbt` | 7 → **7**（修后复扫） | 6 → **7** | 1 → **0** | ok |
| 非有限值策略 | `train/nonfinite.mbt` | 0 | — | — | **insufficient-data**（rc=3） |
| 最优权重 | `train/best_weights.mbt` | 7 | 7 | 0 | ok |
| 早停驱动 | `train/fit_early.mbt` | 2 | 2 | 0 | ok |
| 累积驱动 | `train/fit_accum.mbt` | 0 | — | — | **insufficient-data**（rc=3） |
| plateau 驱动 | `train/fit_plateau.mbt` | 3 | 2 | **1**（`:139`） | ok |
| 累积+验证 | `train/accum_validated.mbt` | 8 | 7 | **1**（`:52`，判等价） | ok |
| 回归+验证 | `train/regress_validated.mbt` | 7 → **7**（修后复扫） | 4 → **6** | 3 → **1**（`:222`） | ok |

零候选的两个面按纪律判 `insufficient-data`（rc=3），**不是** MS 1.0：`nonfinite.mbt` 与
`fit_accum.mbt` 的正文都是枚举分支与策略派发，射程内没有算符落点，和 `ir/op.mbt` 同型。

## 2. 钉住的三个缺口

### 2.1 `train/evaluate.mbt` 三道守卫全无判据（`:54` `:60` `:65`）

`git grep "evaluate batch_size must be positive" -- "*.mbt"` 只匹配到源码那一行，
也就是说这三句话**从来没有被任何用例比过**。`:65` 的 `<=` 弱化成 `<` 后仍然存活，
因为 `batch_size = 0` 会落进 `epoch_batches` 的同名守卫、报**另一层**的文案：

```
InvalidArgument: epoch_batches: batch_size must be positive
```

拒绝发生了，参数却指错了层。同句守卫在别的入口都有判据（`confusion_matrix` 由
`confusion_guard_sprint44:78/:87` 压 `0` 与 `-2`；`accum.mbt` 与 `accum_validated.mbt`
各有 `accum_batch_size_sprint169:30`、`accum_validated_batch_sprint190:42`）——
四个入口同一句话，独独 `evaluate` 空着。这是「同一句守卫有几个入口」的第二个实例。

新增 `train/evaluate_guards_sprint233_wbtest.mbt`（3 条）：rank=1 的文案、目标数不匹配的文案、
`batch_size = 0 / -4` 两条文案，外加一条正面对照（合法参数必须量出 `samples = 4`、
`batches = 1`，否则上面几条只是在压「这个函数什么都拒绝」）。

### 2.2 `train/regress_validated.mbt:168` 的 `every` 守卫

弱化为 `< 0` 后 `every = 1` 不在这里被拒，而是落进 `:193`：

```
InvalidArgument: fit_regression_validated split left 0 training and 8 validation rows
```

与 2.1 同一形状（同一个 `every`，`fit_validated` 那份在 S232 已由
`train/boundary_sprint232_wbtest.mbt:88` 钉住）。新增用例压 `every = 1` 与 `0` 的原文案，
并留 `every = 2` 的对照。

### 2.3 `train/regress_validated.mbt:187` 的 split 方向

`if i % every == 0 { val_rows } else { train_rows }` 改成 `!=` 会把**训练集与验证集整体互换**。
既有用例都是 `every=4`、48 行，互换后两边仍然非空（36/12）、曲线仍然下降、best 仍然恢复，
所以 3 个 survivor 里它是唯一不带「文案指错层」的那种：**它是纯语义翻转**。

钉法是 `epochs = 0`：一步都不走，收尾的两条 MSE 就纯粹是「按哪个 split 量的」。
数据构造成偶数行残差 0（目标取模型自己的输出）、奇数行残差 10（加 10），于是

- 正确：`val_mse = 0.0`、`train_mse = 100.0`（`every = 2`）
- 翻转：`val_mse = 100.0`、`train_mse = 0.0`

并用 `every = 3` 做第二条对照（验证行变成 0 与 3：残差 0 与 10 → 均值 50），
证明第一条断言不是常真。`epochs = 0` 本身就顺带压住了 `epochs < 0` 那段守卫的下界。

## 3. 判等价：`train/accum_validated.mbt:52` 的 `micro_batch`

弱化成 `< 0` 之后 `micro_batch = 0` 会继续往下走，最后被 `train/accum.mbt:170` 拒掉，
而两处的文案**逐字相同**（`"micro_batch must be positive, got {micro_batch}"`），
所以 `accum_validated_batch_sprint190_wbtest.mbt:59` 拿到的字符串一模一样 ——
对公开接口而言行为不可区分。这是「同句同文案的两层守卫，上层是等价变异体」，
不是假待办。`revisit_if`：两处文案出现前缀差异（`accum:` / `accum_validated:`），
或下层那道守卫消失。

## 4. 判不了：`seed = base + index`（`regress_validated.mbt:222`、`fit_plateau.mbt:139` 等）

`base + index` 改成 `base - index` 只换掉每个 epoch 的洗牌种子。要钉住它，需要
「第 0 个 epoch 不动权重」的对照：只有权重不动，第 1 个 epoch 的损失才逐位等于
「全新模型单独跑 `seed = base + 1` 的第 0 个 epoch」。

这条最直接的构造**在本仓库不可用**，两条路都被封死：

- `@optim.SGD::new(params, 0.0)` → `optim/sgd.mbt:32` 的 `judge_learning_rate`（`0.0 < lr`）拒绝；
- `@optim.SGD::new([], lr)`（空参数表，step 什么都不写）→ 构造器同样拒绝。

两次都实测确认（临时探针用例，读到的就是 `core.TorchError.InvalidArgument`，已删除）。
剩下两条路都需要新构造：`epochs = 0` 之外再叠一个「epoch 0 梯度恰为 0」的批次设计
（要靠 `epoch_batches` 先算出 `seed = base` 会洗到哪 4 行，再让这 4 行残差为 0），
或者跨四个 target 一致的 golden loss 向量。本轮按 `insufficient-observation`
记 issue 并保持 open，`revisit_if` 写在 issue 里；同一句话在 `fit_plateau.mbt:139`
也有一份，症状相同，一条 issue 覆盖两处。

**记忆点**：`+ → -` 这种「只换一个符号、语义仍然合理」的变异，存活往往不是因为没人测，
而是因为**我们只能看到它的下游结果，看不到这条表达式本身**。

## 5. 定向破坏（逐行改一处、只跑 `walkzzz/torch/train`、`finally` 还原后比 SHA256）

| 被改的行 | 改写 | rc | 点名的用例 | 结果 |
|---|---|---|---|---|
| `evaluate.mbt:65` | `batch_size <= 0` → `batch_size < 0` | 2 | `evaluate_guards_sprint233_wbtest.mbt:59` | 1 红 / 270 |
| `evaluate.mbt:54` | `rank() < 2` → `rank() < 1` | 2 | `…:35` | 1 红 / 270 |
| `evaluate.mbt:60` | `numel() != samples` → `==` | 2 | `…:47`（28 条连带） | 28 红 / 270 |
| `regress_validated.mbt:168` | `every <= 1` → `every < 1` | 2 | `regress_split_and_seed_sprint233_wbtest.mbt:83` | 1 红 / 272 |
| `regress_validated.mbt:187` | `i % every == 0` → `!= 0` | 2 | `…:53` | 1 红 / 272 |

五条全部点名到文件与行号，五条还原后 `evaluate.mbt` 与 `regress_validated.mbt`
的 SHA256 与改前一致（脚本内断言 `restore True`）。

## 6. 复扫

- `evaluate.mbt`：7 候选 **7 killed**（MS 1.0），`:65` 不再存活。
- `regress_validated.mbt`：7 候选 **6 killed**，只剩 `:222`（第 4 节的 under-instrumented）。
- 其余六面与第 1 节一致（`fit_early` 2/2、`accum_validated` 7/8 等价、`fit_plateau` 2/3、
  `nonfinite` 与 `fit_accum` 零候选）。

## 7. 计数

- `train` 包：**272**（267 → +5：evaluate 3 条、regress 2 条）。
- 全仓 `moon test --target all`：见 CHANGELOG 与台账提交时的实测数字。
- 台账：round 173、设计过程 69 → 72 条、变异账本 76 → 81 行。

## 8. 本轮新形状（写进 roadmap Phase 38）

1. **参数诊断的「层」也是判据**：同一条拒绝在两处守卫、两层文案时，
   被拒的用例只比对文案就会把「上层被绕过、下层接住」当成「上层有判据」。
   `evaluate` 三句文案在仓库里只出现在源码里，就是这种空白。
2. **纯语义翻转需要「不训练」的观测面**：`epochs = 0` 让 train/val 两条 MSE
   退化成「按哪个 split 量的」，split 方向才第一次可观测。
3. **只换符号的存活多半是「看不到表达式本身」**：`base + index` 的下游结果是损失曲线，
   曲线对种子只是一阶敏感；要钉它必须有「前一个 epoch 不动权重」的对照，
   而本仓库的 `judge_learning_rate` 恰好封死了 `lr = 0` 这条最便宜的路。
