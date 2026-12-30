# S298 — `optim.Adagrad`（0.1.453）

## 问题与方向

`optim` 有 `SGD`（含 momentum / nesterov / weight_decay）、`Adam` / `AdamW`、`RMSprop`，
调度有 `StepLR` / `ExponentialLR` / `CosineAnnealingLR` / `ReduceLROnPlateau` /
`LinearWarmup` / `WarmupCosineLR`，`state_json` 三件套齐全 —— 缺的是 PyTorch 里与
`RMSprop` 并列的第四个：`Adagrad`。它是稀疏特征（罕见 token、one-hot 列）上的常用默认，
下游 `moonmind` 的训练脚本要迁移过来的那一份实现里就在用它。

这一版先试了一个性能方向、被实测否掉（下一节），然后收 `G15` 的另一半。

## 先否掉的那条：4-D 解码注意力按 KV 头分组

方向是把 `sdpa_4d_decode_fused` 改成「按 KV 头分组、`n_rep` 个 query 头共享一次 K/V
读取」，逐位不变（值传递用 `8 * dv` 的 `vbuf` 暂存，权重不进内层循环）。

| 层次 | 配置 | 结论 |
|---|---|---|
| 内核级 A/B | `S = 1024` | 0.92–0.97× |
| 内核级 A/B | 其余 | 1.04–1.25× |
| token 级 A/B（4 层权重常驻、新旧交替计时） | `S = 256` | 1.01× |
| token 级 A/B | `S = 1024` | 0.97× |

判据是 token 级 ≥1.1×，实测不成立，且 `mismatches = 768 / 1536` —— 与旧内核不再逐位
相同。**不发布**，`git checkout -- ops/attention.mbt` 回滚、删掉 `cmd/gqadecodebench`。

原因：bench 里 K/V 只有 2–4 MB，旧实现那 3 次重复读全被缓存吃掉；省下的字节在计时上
几乎是零。真实模型里注意力只占整步 5–8%，matvec 占 ~73%，而 matvec 已在 14 GB/s
（本机每周期约一次 load 的天花板）。

## 实现

- `optim/adagrad.mbt`（新）：`pub struct Adagrad` 持有 `params / lr / lr_decay /
  weight_decay / eps / decay_skip / lr_scale / sum_squares / steps`。
  - `Adagrad::new(params, lr=1e-2, lr_decay=0, weight_decay=0, eps=1e-10,
    initial_accumulator_value=0, exempt_rank=-1, lr_scale=[])`。四条判据都写成**正向**形式
    （`!(x >= 0.0)` / `!(eps > 0.0)`），这样 `NaN` 一并被拒 —— 与 `optim/sgd.mbt` 同写法。
  - `step()`：先 `steps += 1`，再算一次 `clr = lr / (1 + (steps - 1) * lr_decay)`
    （与坐标无关，所以每步只算一次）；对每个带梯度的参数：
    `grad = g + weight_decay * p`（`exempt_rank` 命中则不加）、`acc += grad * grad`、
    `p -= lr_scale * clr * grad / (sqrt(acc) + eps)`，全程 `p.dtype.cast_value`。
    `eps` 在**根号外**（PyTorch 亦然）：梯度恒为零的坐标移动恰好为零，而不是 `sqrt(0)`
    除零。
- `optim/state.mbt`（追加）：`Adagrad::state_json` 复用 `optimizer_object` /
  `set_lr_scale` / `buffers_json`；`load_state_json` 复用 `require_kinds` /
  `require_close` / `require_lr_scale` / `state_buffers` / `check_buffer_layout` /
  `check_second_moment` / `state_steps` / `state_lr`。`sum_squares` 按二阶矩校验，
  负值在门口拒。
- `optim/stateful.mbt`（追加）：`impl OptimizerState for Adagrad`，`dump_state` 就是
  `state_json`，`load_state` 就是 `load_state_json` —— `train.save` / `train.load` 不必
  认识这个类型。

## 判据与实测

| 条目 | 命令 | 数字 |
|---|---|---|
| 新用例 | `moon test -p walkzzz/torch/optim` | 170 → 183，183/183（10 条语义 + 2 条补强） |
| 全仓 | `moon test` | 1794 → 1804，1804/1804 |
| native | `moon test -p walkzzz/torch/optim --target native` | 183/183 |
| 编译期 | `moon check --deny-warn` / `--deny-warn --target native` | 干净（两 target 都是 0 warning 0 error） |
| 门禁（bump 前） | `scripts/quality_gate.ps1 -QualityOnly` | 37/37 |
| 门禁（bump + 登记后） | 同上 | 37/37 |

## 定向破坏（9 个）

`optim/adagrad.mbt` 与其在 `optim/state.mbt` 的装载段，各改一处，跑指定用例，跑完写回
原文并核 `git diff`（`clean`）。

| # | 改动 | 首轮 | 补强后 |
|---|---|---|---|
| M1 | `acc += grad`（少乘一次） | **存活** | 杀 |
| M2 | 衰减分母用 `steps` 而非 `steps - 1` | 杀 | — |
| M3 | `eps` 挪进根号 | **存活** | 杀 |
| M4 | `weight_decay` 无视 `decay_skip` | 杀 | — |
| M5 | 丢掉 `lr_scale` | 杀 | — |
| M6 | 无梯度时不动计数器 | 杀 | — |
| M7 | 忽略 `initial_accumulator_value` | 杀 | — |
| M8 | 装载时丢弃 `sum_squares` | 杀 | — |
| M9 | 不校验负二阶矩 | 杀 | — |

两个存活说明当时的用例**够不着那一处**，补了两条：

- `g = 2`：`g * g` 与 `g` 第一次就分得开（`acc = 4` 时首步正好一个 `lr`，第二次是半个）。
  原用例用 `g = 1`，两式恒等，测不出来。
- `g = 1e-6` 对 `eps = 1e-10`：`eps` 在根号外时这一步仍是整步（0.1），在根号内会缩到
  1/10 以下。原用例里 `eps` 相对 `acc` 太小，挪进挪出都在 `1e-9` 容差内。

## 偏离与边界

- **步数计数器是全局的**：`step()` 无条件加一，只有带梯度的参数读它。PyTorch 逐参数计数，
  所以「冻结一部分参数、稍后解冻」时解冻后的速率比 PyTorch 低（`step` 含冻结期间的空转）。
  全程都有梯度时两者逐位相同。刻意保留：逐参数计数要让 `state_json` 从 `steps` 变成一张表。
  已登记 `docs/limits.md`，并有 `the decay counter advances even on a call with no gradients`
  钉住这个选择。
- `weight_decay` 进**梯度**并累加进 `sum_squares`（PyTorch 亦如此）：负衰减会让该坐标的
  速率永久被抬高，这也是它必须拒负值的原因之一（已写进 `docs/errors.md` 的处置列）。
- 状态文档不含参数值：往返用例第一版只恢复优化器，`steps` / `acc` 对了、参数还是初值，
  于是差别落在参数上（`0.736` vs `0.931`）。续训要同时恢复模块检查点与优化器，这条边界
  现在写在用例注释里。

## 未做

- 没有 `--target native` 的整仓回归（只跑了 `optim` 包）；CI 的 `Test (*, release)` 覆盖了。
- 没有做 `Adagrad` 的收敛基准（`sweep_rate` 一类）：它是稀疏特征优化器，本仓现有示例是
  dense MLP，加了也证明不了它的长项。
- `nn/checkpoint.mbt` 丢 `BatchNorm` 的 running 统计仍是真缺陷，要动 `Module` trait，未做。

## 发布

| 项 | 值 |
|---|---|
| 占号 | `claim 0.1.453 (src line)` → `432a7bc`（只改 `docs/release-tags.md`） |
| feat | `88be62c` `feat(optim): Adagrad optimizer with step-decayed rates and JSON state (G15)` |
| 补强 | `55504e2`（计数器空转）、`26083e3`（`g*g` 与 `eps` 位置两条） |
| bump | `c833ad6`（`moon.mod` / `torch.mbt` / `README` 镜像 / `docs/usage.md` / `testing/moon.mod` / `pkg.generated.mbti`） |
| 登记 | `7310a89`（已用表首行 + `claimed/line/at` 清 `—` + `next = 0.1.454`） |
| tag | `v0.1.453` → `git push --atomic origin main refs/tags/v0.1.453`（`432a7bc..7310a89`） |
| CI | run `52779633498`（`7310a89`）9/9 success |
| Release | run `52779635575`（`v0.1.453`）4/4 success（Verify / GitHub Release / Publish to mooncakes.io / Install the published module） |
| 注册表 | `mooncakes.io/api/v0/modules/walkzzz/torch`：`0.1.453` 在册、`yanked=false`；`latest_version = 0.1.454`（另一条线在本版之后发）、`versions = 446` |

## 上下游位置

- 本版是 `G15`（优化器族）的收口：`SGD` / `Adam` / `AdamW` / `RMSprop` / `Adagrad` 齐了。
- 下游 `moonmind` 的缺口清单里，`G15` 之外仍在等的两条是 **N-G7（批 matmul / SIMD）** 与
  **N-G9 / N-G10**。前者的判据不是「再快多少」，而是「`m=1` 解码路径之外整批前向能不能
  离开 14 GB/s 的单核带宽带」——那需要 SIMD 或多线程，属 Phase 级，不在一次 PATCH 里。
