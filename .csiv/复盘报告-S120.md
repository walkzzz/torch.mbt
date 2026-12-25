# 事后复盘报告 · torch.mbt

- 时间: 2026-12-25T08:55:44Z  档位: -  未关问题: 31（已关闭 137，台账共 168）
- 严重度: 阻塞 0 / 重大 0 / 次要 22 / 建议 9
- 是否阻断自我迭代: 否

| # | 严重度 | 阶段 | 归属 | 摘要 |
|---|--------|------|------|------|
| 1 | minor | VERIFY | skill | PC-1 的下界在负载机上假红，两轮各指一项不同的指标 |
| 2 | minor | RETRO | skill | 运行全套测试.py 的通过数不稳定，自我迭代的收敛判据会被它带偏 |
| 3 | minor | VERIFY | project | PC-3 的绝对值基线没有机器状态前置条件，连续三轮整体 1.6–2.0x 超标 |
| 4 | minor | VERIFY | project | PC-3 单指标抖动仍可越线（本轮首次 1.47x，重测 1.03x），基线绝对值的机器状态前置未解决 |
| 5 | minor | DISCOVER | project | 同一形状的外部写入点只剩 Embedding::load_table 一处绕过 cast_value（best/sweep 的快照回写已在 0.1.227 修） |
| 6 | minor | RED | skill | 本轮 RED 顺序退化：先落实现分支再写测试，第一次红是测试自己的前提错，靠反向对照才补出真实证据 |
| 7 | minor | DISCOVER | project | 同一批数据的 per-channel 均值/方差被算了两遍：ops.batch_norm 一遍、update_running 又一遍 |
| 8 | minor | RELEASE | project | 公开结构体字段在 PATCH 版本里改名：`BestWeights.sizes` / `ParameterAnchor.sizes` → `shapes` |
| 9 | minor | VERIFY | project | PC-3 第一批在 39% 负载上红了两项、降负载后第二批全绿：绝对基线仍缺机器状态前置条件 |
| 10 | minor | RETRO | project | `.csiv` 的文本文件在 ledger 提交之后被整份改成 LF，下一次 diff 变成 577/721 行全翻转 |
| 11 | minor | DISCOVER | project | ops.batch_norm 对 N = 0 仍算出 NaN，只是落在空输出缓冲里没被写——空批在 ops 层没有明确口径 |
| 12 | minor | DISCOVER | project | 「越界才报错」的写法在 optim 之外还有六处：dropout、调度器、plateau、groups、create.step、early_stop |
| 13 | minor | DISCOVER | project | arange 的 start = NaN 与 step = +inf 仍静默返回空张量，没说要不要拒 |
| 14 | minor | VERIFY | project | PC-3 第一批单项假红（native/plan DP 1.53×），重采第二批即全绿——S80 那条 open 的又一例 |
| 15 | minor | DISCOVER | project | Embedding::load_table 只比形状不比 dtype：i32/i64/bool 表被当成向量装进 f32 权重 |
| 16 | minor | RETRO | project | S84（0.1.233）的「同形态」排查是按写法 grep 的，min_lr 因比较形状不同被漏，说明同族判据的排查口径要写成语义而非文本 |
| 17 | minor | RETRO | skill | 自我迭代.py 的「记录问题」不查重，且条目 ID 用 abs(hash(summary))（每进程随机化），导致 references/经验库.md 每轮重复追加同样 4–6 行 |
| 18 | minor | RETRO | skill | `事后复盘.py` 归档的上一轮报告（`复盘报告-SXX.md`）落地为 CRLF，与仓库 LF 口径不一致，每次提交后都留一条整文件改写的残留 |
| 19 | minor | VERIFY | project | 覆盖率分析混了多个目标/模式的 trace，`moon coverage analyze` 直接报 `conflicting trace metadata` 且 rc=1，没有 Total 行 |
| 20 | minor | RELEASE | project | `docs/errors.md` 在 HEAD 里是混合换行（58 个 CRLF + 21 个 LF），一次 Edit 就把它拉平成单一风格，`git add` 出 22/21 的假改动 |
| 21 | minor | RELEASE | skill | `--auto-bump patch` 在「本地版本 > 远端、但本地号已被并发会话占用」时不升版，直接 same-version-different-content |
| 22 | minor | VERIFY | skill | 记录问题.py 的 --help 把 detail 写成可选文字，源码里它其实是文件路径，路径不存在时静默降级成空串 |
| 23 | nit | RETRO | project | formal/MTorch/Clip.lean 的模型只覆盖 clip_grad_value 的值域语义，未覆盖本轮新增的"非有限不缩放"不动点 |
| 24 | nit | VERIFY | skill | check_errors 不接受「族级省略」写法：docs/errors.md 里写 `RMSprop ... must be ...` 会被判「源码里找不到这条消息」 |
| 25 | nit | INIT | skill | SKILL.md 0.1 写的 `sync_publish.py auto --project-root` 与实际参数不符：脚本只收 `--mode auto` |
| 26 | nit | RETRO | project | ops/loss.mbt 的 class_index 挡住 NaN 靠的是 raw != raw.floor() 的副作用，不是显式意图，改一句 floor 检查就会重新漏 |
| 27 | nit | RELEASE | project | `--record` 的清单结论只写 stderr，CI 只归档 stdout 产物时事后看不到「这次重录域变了」 |
| 28 | nit | RELEASE | project | 报告的 `notJudged` 只有检查项 id，没有原因：`--profile=ci` 跳过与「非参考机」跳过混在同一个数组里 |
| 29 | nit | VERIFY | project | 剩下 29 条纯插值拼接的消息在反向门里检索不到（`\{name}: \{format_ms(s)} ms/iter`、`  a = \{a.describe()}`），现在只报不阻断 |
| 30 | nit | VERIFY | skill | 新写的门禁检查放进主流程后，自测分支被自己挡住：`--self-test` 先被「必须恰好两个位置参数」判死 |
| 31 | nit | RELEASE | project | 流程对撞：SKILL 要求发现问题立刻落盘 issues.jsonl，而 release_ready --tag 要求发布前工作区干净——两条硬规则在发布前必然冲突，只能多做一次空提交 |

## 明细

### ISS-issuesjsonl-429e5ef2 [minor] VERIFY

PC-1 的下界在负载机上假红，两轮各指一项不同的指标

```
同一份代码连跑三次 bench：第一轮 PC-1.add.native=2.55x（快照文件里 bench-native-1 为 4.32x、-2 为 2.55x、-3 为 4.28x）与 add.wasm=1.95x 违约；第二轮只有 PC-1.matmul.wasm=3.26x 违约（该文件 matmul 11.75 ms，另两次 5.42/6.01 ms）。与此同时 Get-CimInstance Win32_Processor LoadPercentage=47，Doubao/ToDesk/FlClash 在跑。第三轮空载时 perf ci=0、reference=0。即：失败项在两次运行之间互相替换，是采样噪声，不是核退化。scripts/check_perf_commit.mjs 对下界取三份输出的最小值，本意是防「把没测到的工作算成加速」，代价是小样本被噪声压到带外时无处置路径（docs/perf-commitment.md §4 只能靠人工重跑）。
```
- 来源: issues.jsonl  建议: 门禁脚本可加一条前置：跑基准前采一次 CPU 负载（Win32_Processor.LoadPercentage / loadavg），超过阈值时打印提示并要求重跑，而不是直接判违约；或对下界改用三份的中位数，上界仍取最小值。

### ISS-issuesjsonl-3019eaa5 [minor] RETRO

运行全套测试.py 的通过数不稳定，自我迭代的收敛判据会被它带偏

```
自我迭代.py --apply 的基线一次报 pass=43/fail=16，改一个纯 doc（references/经验库.md 追加一行）后报 pass=42/fail=17，于是判 converged=false 并把 doc 变更保留、其余撤销。紧接着把 运行全套测试.py 连跑两次（同一环境、同一磁盘状态）：两次都是 42 pass / 59 中，FAIL 集合 diff 为空，说明 42 是稳定值、43 才是偶发。即：收敛判据取的是单次快照，而套件本身有偶发通过的用例，doc-only 提案会被误判为回归。
```
- 来源: issues.jsonl  建议: 自我迭代.py 的 run_reg 应取两次（或 N 次）的最小失败数作为基线，或先跑一次「空提案」探测稳定性再比；也可让 运行全套测试.py 输出每条用例的稳定状态供比较。

### ISS-issuesjsonl-a596e5ff [minor] VERIFY

PC-3 的绝对值基线没有机器状态前置条件，连续三轮整体 1.6–2.0x 超标

```
S66 的三轮完整 bench（每轮 3 份输出、取最小-of-3）里，PC-3 每次都有 40+ 项超标，且覆盖 tanh/log/randn/pool/plan/prune 等与本次改动无关的项（本轮只改了 attention 的空批早退），比例集中在 1.5–2.0x，两个目标同时如此。同时 PC-1/PC-2/PC-4/PC-5 全绿，说明结构没问题。按 docs/perf-commitment.md §4 判为环境漂移，重录 docs/perf-baseline.json（generated 2026-12-23T06:49:54Z，env 仍写 i5-12600KF/16 核/moon 0.1.20261126），重录后 ci 与 reference 两档均 rc=0。代价：基线被抬到「今天这台机器的状态」，真回归要更大幅度才触发。 | 0.1.229：reference 档连跑 7 批、没有一批全绿，每批点名的项各不相同（wasm/Linear 32x784 -> 128 三批 1.40–1.43×、native/tanh、wasm/prune、native/plan DP、wasm/elementwise add 1.56×、wasm/max_pool2d 1.68×、native/max_pool2d），比值 1.38–1.68×、本项重复性 1.35–1.51×；31 条度量相对基线的中位比值 1.08×(wasm)/1.11×(native)。按 §4 第 2 步在 v0.1.228 tag 的 worktree 上同机 A/B（各 3 份、逐项最小-of-3）：31 项中位 new/old = 0.997、wasm/Linear 0.98×、wasm/add 0.72× → 代码没有回归，红的是基线记录（08:54）之后机器状态的变化。基线本轮刻意未重录（add 在 5 份之间仍有 1.6–2.7 ms 跨度），按 G5 记为显式接受的残余风险。
```
- 来源: issues.jsonl  建议: PC-3 若要长期可用，需要在采样时记录机器状态（CPU 负载/频率、是否降频）并在超标时先判是否环境漂移，或改用「同会话 A/B」（同一进程内跑旧 commit 的二进制）而不是跨时间的绝对值。

### ISS-issuesjsonl-50b9d20a [minor] VERIFY

PC-3 单指标抖动仍可越线（本轮首次 1.47x，重测 1.03x），基线绝对值的机器状态前置未解决

```
native/ir execute_with_plan (segments=1)：首轮 0.0185 ms 对基线 0.0126 ms = 1.47x（> regression_max_ratio 1.35）；按 docs/perf-commitment.md §4 复现三轮得 0.0130 / 0.0135 / 0.0131 ms（≈1.03x），判为抖动，未改基线；随后重跑完整 bench，ci 与 reference 双 rc=0。上一轮（S66）为此重录过基线并加了机器身份字段，但「绝对毫秒数在什么机器状态下测的」仍没有被门禁前置检查——只要背景负载抖动一次，单个指标就能越线。 ｜ S76 追加：0.1.225 这一批 5 份样本 PC-3 62 项全绿（0 项需要放宽），且同批 PC-1/2/4/5 也全绿；这与「上两批是环境噪声」的判断一致，基线未改动。
```
- 来源: issues.jsonl  建议: 方向仍是门禁设计：把 PC-3 的单次判定换成「三次取最小」或「触发后自动重测一轮，重测不过才报」，并把当前背景负载（或至少 CPU 占用）记进基线；这属于门禁侧改动，需要单独一轮拍板。

### ISS-issuesjsonl-34a1bbf3 [minor] DISCOVER

同一形状的外部写入点只剩 Embedding::load_table 一处绕过 cast_value（best/sweep 的快照回写已在 0.1.227 修）

```
S72 时全仓对照过 `.data[...] =` 与 cast_value 的覆盖面，当时记了三处：nn/checkpoint.mbt（已修）、nn/embedding.mbt:62、train/best_weights.mbt:89 与 train/sweep.mbt:74。当时的判断是后两处“惰性”——快照的源值取自同一个张量，回写不会引入该 dtype 表示不出的值。0.1.227 推翻了这个判断的一半：同形状跨 dtype 的交接（f32 训练 → f16 部署）让快照回写真的可达，两条路都改成 `p.dtype.cast_value(...)` 并加了测试。剩下的 `nn/embedding.mbt:62`（`self.weight.data[i] = table.data[i]`）仍然不可达：`Embedding::new` 只造 f32 参数，`load_table` 也没有 dtype 参数，要写出诚实的测试必须先给 Embedding 一个能指定 dtype 的构造入口。 —— 0.1.237 的边界：`load_table` 现在要求浮点表（拒绝 i32/i64/bool），但**仍未按 weight.dtype 重新 cast**。当前 `Embedding::new` 恒建 f32 权重，而 f16/bf16 的值在 f32 里精确可表示，所以这条 cast 眼下是恒等变换——真要它有意义，得先给 `Embedding` 一个 dtype 构造入口。
```
- 来源: issues.jsonl  建议: 先给 Embedding 加 dtype 构造入口（否则测试只能是伪造的），再补 cast_value；或者在 docs/limits.md 立一张「哪些写入点承诺值域不变」的清单，让下一轮 DISCOVER 不必重新判断。

### ISS-issuesjsonl-3180fc36 [minor] RED

本轮 RED 顺序退化：先落实现分支再写测试，第一次红是测试自己的前提错，靠反向对照才补出真实证据

```
为了让测试能编译，我先把 `NonfiniteGrad` 枚举、`on_nonfinite~` 入参、报告 `skipped` 字段和四个循环里的策略分支一起落盘，然后才写测试。第一次跑出的 4 条失败里，两条是 `batches` 语义（真实待修），两条是测试前提错：用 `1e20` 造溢出，屏上 `2.0000000801635102e+40` 是有限 Double（loss 才是 inf），守卫根本没触发。真实 RED 证据是事后补的反向对照：把 `norm_is_finite` 改成恒真，6 条里 5 条立刻失败。
```
- 来源: issues.jsonl  建议: 在 RED 阶段加一条硬规则：若为了编译先落 API 骨架，必须在 GREEN 之前做一次反向对照（把守卫改成恒真或恒假）并留命令与输出，否则本轮视为无 RED 证据。

### ISS-issuesjsonl-bdfb688b [minor] DISCOVER

同一批数据的 per-channel 均值/方差被算了两遍：ops.batch_norm 一遍、update_running 又一遍

```
`BatchNorm2d::apply` 训练态先调 `@ops.batch_norm`（在 `ops/norm.mbt` 里扫两遍求和、求平方和），紧接着调 `self.update_running(x)`（在 `nn/norm.mbt` 里把同样的两遍再扫一次）。数学上两份实现必须给出同一个 mean，方差只差 `count/(count-1)` 的因子——S77 修完之后两者口径不同，这个「必须自洽」的关系反而更容易被写歪（一处改、另一处忘）。可能的收敛方向：让 `ops.batch_norm` 把 per-channel mean/var 交出来（或提供 `batch_stats` 供 `nn` 使用），`update_running` 只做折入；但要先量清楚 bench 里`BatchNorm2d running stats 4x8x16x16` 那一项的影响，别把 PC-3 撞红。
```
- 来源: issues.jsonl  建议: 先把两侧算出的 mean 用一条测试钉成相等（现在没有任何测试直接比较 ops 与 nn 两侧的统计量），再谈合并。

### ISS-issuesjsonl-eef6908f [minor] RELEASE

公开结构体字段在 PATCH 版本里改名：`BestWeights.sizes` / `ParameterAnchor.sizes` → `shapes`

```
`.mbti` 里两个结构体的字段是公开的（无 `priv`），所以 `sizes : Array[Int32]` → `shapes : Array[Array[Int32]]` 是一次可见的接口变化，而 `moon.mod` 只在 PATCH 位递增（0.1.226 → 0.1.227）。CHANGELOG 已经写明这次接口变化，但“0.x 内 PATCH 可以改公开字段”这件事没有成文约定：`docs/limits.md` 与 `README` 都只说“0.x 期间以 PATCH 递增、不预留破坏性窗口”，没说不许改结构体字段形状。
```
- 来源: issues.jsonl  建议: 要么在 CHANGELOG 的“版本与兼容性”段补一条「结构体字段属 0.x 公开面的一部分，字段形状变化按 PATCH 记录并在 CHANGELOG 标注 `接口变化`」，要么改成给旧字段留别名——后者要两个字段同时维护，比一次记录更贵。

### ISS-issuesjsonl-42153370 [minor] VERIFY

PC-3 第一批在 39% 负载上红了两项、降负载后第二批全绿：绝对基线仍缺机器状态前置条件

```
0.1.228 第一轮 `--profile=reference` rc=1：`wasm/conv2d 3x32x32 -> 8x32x32 k3` 1.45× 且本项重复性 3.81× > 2× 补偿上限（门禁自己写「本轮不可判定，先降负载重跑」）、`wasm/IR execute 6 nodes (bs=32)` 1.41× > 1.36×。等 60 秒后重跑同一套 5+5 + memcheck，62 项全绿（PC-1 add 4.39/4.29、matmul 7.21/7.90、softmax 4.32/4.09；PC-2 最差 randn 2.59×；PC-4 12.82 MiB）。本轮改的是损失函数的标签校验，conv2d 与 IR 执行路径一行未动，所以不是真回归；但「同一份代码两批结论相反」这件事本身仍是待修项：基线没有记采集时的机器负载，判定也没有在开跑前检查负载。 | 0.1.229：reference 档连跑 7 批、没有一批全绿，每批点名的项各不相同（wasm/Linear 32x784 -> 128 三批 1.40–1.43×、native/tanh、wasm/prune、native/plan DP、wasm/elementwise add 1.56×、wasm/max_pool2d 1.68×、native/max_pool2d），比值 1.38–1.68×、本项重复性 1.35–1.51×；31 条度量相对基线的中位比值 1.08×(wasm)/1.11×(native)。按 §4 第 2 步在 v0.1.228 tag 的 worktree 上同机 A/B（各 3 份、逐项最小-of-3）：31 项中位 new/old = 0.997、wasm/Linear 0.98×、wasm/add 0.72× → 代码没有回归，红的是基线记录（08:54）之后机器状态的变化。基线本轮刻意未重录（add 在 5 份之间仍有 1.6–2.7 ms 跨度），按 G5 记为显式接受的残余风险。 0.1.237 又发生一次：第一批 `native/elementwise add [256,1024]` 1.88× > 1.61×（已按实测重复性放宽），本机负载 48%、Emulator+ToDesk 常驻；重采第二批 62 项全绿。
```
- 来源: issues.jsonl  建议: 在 `check_perf_commit.mjs` 的 reference 档加一个前置：开跑前读一次 CPU 负载（Windows `Get-CimInstance Win32_Processor`，Linux `/proc/loadavg`），超过阈值直接输出「环境不满足，未判定」而不是判红；或让 `--record` 的基线带上采集时负载，判定时按负载区间取不同阈值。

### ISS-issuesjsonl-8350d3a9 [minor] RETRO

`.csiv` 的文本文件在 ledger 提交之后被整份改成 LF，下一次 diff 变成 577/721 行全翻转

```
S80 开工时 `git status` 显示 `.csiv/issues.json`（577 增 577 删）、`iterations.json`（74/74）、`iterations.jsonl`（5/5）、`复盘报告.md`（721/721）全部「已暂存修改」，`git diff --cached | cat -A` 显示 HEAD 是 CRLF、索引里是 LF。结果是 ledger diff 读不出「改了什么」，只剩「全变了」——上一轮我声明工作区干净，实际上并不干净。
```
- 来源: issues.jsonl  建议: 写入侧统一 newline 口径（Windows 上按仓库既有 CRLF 写），并在提交前加一步「整文件翻转」自检（`git diff --numstat` 两侧行数相等且等于文件行数即报警）；项目侧可用 `.gitattributes` 的 `*.jsonl text eol=crlf` 固化。

### ISS-issuesjsonl-1becfbe1 [minor] DISCOVER

ops.batch_norm 对 N = 0 仍算出 NaN，只是落在空输出缓冲里没被写——空批在 ops 层没有明确口径

```
`ops/norm.mbt::batch_norm` 的 `per_channel = n * h * w`，`N = 0` 时为 0，`sum / per_channel` 得 `NaN`；它只查 `rank == 4` 与 `gamma`/`beta` 长度，不查样本数，所以 `[0, C, H, W]` 一类的输入会「成功」返回一个 `numel == 0` 的张量。本轮在 `update_running` 侧挡住了污染，但 ops 这一层仍然是「算了但没写」；任何将来把结果写进非空缓冲、或对 `per_channel` 做倒数缓存的改动都会把这个 `NaN` 放出来。
```
- 来源: issues.jsonl  建议: 在 `ops.batch_norm` 开头对 `n == 0` 显式返回 `input`（或报 `ShapeMismatch: batch norm needs at least one sample`），并在 `docs/limits.md` 写明空批口径；两条路都要有一条 `[0, C, H, W]` 的用例钉住。

### ISS-issuesjsonl-9a3b7de1 [minor] DISCOVER

「越界才报错」的写法在 optim 之外还有六处：dropout、调度器、plateau、groups、create.step、early_stop

```
`nn/dropout.mbt:14` 的 `p < 0.0 || p >= 1.0`、`optim/scheduler.mbt` 的 `base <= 0.0`（五处）与 `gamma <= 0.0 || gamma > 1.0`（两处）、`optim/plateau.mbt:42/45` 的 `base` 与 `factor`、`optim/groups.mbt:26/40/66` 的 `scale`、`tensor/create.mbt:60` 的 `step <= 0.0`、`train/early_stop.mbt:33` 的 `min_delta < 0.0`——全部是同一形态：`NaN` 两侧比较都为假，一律通过。本轮只做 `optim/` 的三个优化器与裁剪（半径可控），这几处留给下一轮。
```
- 来源: issues.jsonl  建议: 同一改法（正向形式）+ 每组 1 条 NaN 用例；`tensor/create.mbt` 的 `step` 与 `arange` 相关，`NaN` 会让步数计算成 0（死循环风险），优先级最高。

### ISS-issuesjsonl-cccb8a50 [minor] DISCOVER

arange 的 start = NaN 与 step = +inf 仍静默返回空张量，没说要不要拒

```
本轮只收了 `step` 的 NaN（以及原有的 `<= 0` 拒绝）。`arange(NaN, 10.0, 1.0)` 与 `arange(0.0, 10.0, inf)` 走的是同一段算术：`(end - start) / step` 得 NaN、`to_int()` 得 0、`count = 0`，于是返回空张量而不报错。参考实现（PyTorch `torch.arange(NaN, 10)`）同样不报错、给空张量，所以「加严」会与参考实现分叉；但「静默」与项目里「非法输入给可 catch 的 TorchError」的既有口径不一致（`uniform` / `pad` / `concat` 都是后者）。需要一次单独决定：拒（破坏参考兼容）还是 docstring 写明（保持兼容）。
```
- 来源: issues.jsonl  建议: 两条路：(a) 在 `arange` 前显式判 `start.is_nan()` / `step.is_infinite()` 并 `raise InvalidArgument`，同步在 docs/limits.md 记一条与参考实现的偏差；(b) 不动行为，只在 `arange` 的 docstring 与 docs/limits.md 写明「非有限 start / 无限 step 返回空张量」。倾向 (b)，因为 `arange(0, inf)` 在 PyTorch 里是「会尝试分配无限元素」的另一种错，本项目选择给它空更安全。

### ISS-issuesjsonl-b48dc08e [minor] VERIFY

PC-3 第一批单项假红（native/plan DP 1.53×），重采第二批即全绿——S80 那条 open 的又一例

```
0.1.236 的 bench 链第一批：`perf reference` rc=1，唯一一项 `native/plan, DP (20 nodes, 2 backends)` 1.53× > 1.35×；本机此时负载 41%，`Emulator` 19276s CPU 与 `ToDesk` 1232s 常驻（用户进程，不动）。按 §4 第 2 步重采第二批（同一脚本、同样 5 份采样），62 项全绿、`perf reference` rc=0，PC-1 add 5.18/4.41、matmul 6.61/7.36、softmax 4.81/4.04、PC-2 15 项最差 conv2d 2.09×、PC-4 13.38 MiB。首批红项与 0.1.229 的 7 批红项不重叠，仍是「基线绝对值没有机器状态前置条件」这一形态。
```
- 来源: issues.jsonl  建议: 不必改代码。真正的解法仍是台账里那条 open（给 PC-3 基线记录一份机器状态前置条件，或把 `reference` 档限定为「同机 A/B 后才判定」）。本轮按 G5 记为「重采即绿」，不把这次抖动固化成长期口径。

### ISS-issuesjsonl-3fb6885f [minor] DISCOVER

Embedding::load_table 只比形状不比 dtype：i32/i64/bool 表被当成向量装进 f32 权重

```
装载是逐元素 `self.weight.data[i] = table.data[i]`，所以表里的值直接成为权重、且不改 weight.dtype。探针：`Embedding::new(4,2,seed=0)`（f32）+ `from_data([1..8],[4,2],dtype=I32)` → 装成功，`table().data = [1,2,3,4,5,6,7,8]`、`apply([0,2]) = [1,2,5,6]`，输出看起来完全正常。同一次探针里 f16 表也被接受（值保持 f16 取整后的 0.0999755859375）——那是合法方向（f16/bf16 ⊂ f32，与检查点装载的口径一致）。
```
- 来源: issues.jsonl  建议: 已修：判据 `!table.dtype.is_float()` → `InvalidArgument: Embedding table must hold floating-point values, got <dtype>`，校验放在拷贝之前，被拒的装载不写入任何元素。未扩半径：`Embedding::new` 仍不收 dtype、`load_table` 也不查 device/requires_grad。

### ISS-issuesjsonl-db12ac3d [minor] RETRO

S84（0.1.233）的「同形态」排查是按写法 grep 的，min_lr 因比较形状不同被漏，说明同族判据的排查口径要写成语义而非文本

```
0.1.233 修的是 `base` / `gamma` / `factor` 的 NaN，扫的是隐含「单侧上界」形状；`min_lr` 是 `x < 0 || x >= base` 的双侧区间形状，同一缺陷（NaN 两侧皆假）却逃过了那一轮。本轮由 `grep -rn 'min_lr'` 之后逐个读判据才发现。复查方法：`grep -rn 'my< 0\.0 \|\|.*>= ' --include='*.mbt' optim ops train nn` 之类只命中字面形状，真正可靠的是把「所有接受区间参数的构造函数」列成清单（lr/momentum/betas/eps/weight_decay/gamma/factor/min_lr/clip 上限…），逐项问「NaN 能进吗」。另：`plateau_state.mbt:96/103` 的 `current <= 0.0` / `seen < 0.0` 与 `state.mbt:281/338/390` 的 `steps < 0.0` 仍是越界式，但入参来自 `Json::Number`，当前不可达，故不在本轮修。
```
- 来源: issues.jsonl  建议: 下一轮起把「区间参数清单」写进 references/经验库.md 的一节，每轮对着清单问一遍 NaN / ±inf，而不是对着 grep 结果。

### ISS-issuesjsonl-5c01b73e [minor] RETRO

自我迭代.py 的「记录问题」不查重，且条目 ID 用 abs(hash(summary))（每进程随机化），导致 references/经验库.md 每轮重复追加同样 4–6 行

```
连续三轮跑 `python scripts/自我迭代.py /d/forMoonbit/torch.mbt --skill . --apply`，经验库尾部分别出现同一批 4 条（06:43）、5 条（07:33）的重复追加，只有时间戳不同；同一 summary 的 ID 每轮都变（`ISS-issuesjsonl-513` → `-511` → `-511`，`-1478` → `-669`，`-4655` → `-1886`），说明 ID 来自 `abs(hash(summary)) % 10000`，而 Python 3 默认开启哈希随机化（PYTHONHASHSEED 随机）。后果：经验库长度线性膨胀且无法按 ID 去重，复盘时读到的「历史问题」全是同几条的副本。
```
- 来源: issues.jsonl  建议: ID 改成 `hashlib.sha1(summary.encode()).hexdigest()[:12]`；追加前按 ID 查一遍已有内容，命中即跳过。

### ISS-issuesjsonl-41920480 [minor] RETRO

`事后复盘.py` 归档的上一轮报告（`复盘报告-SXX.md`）落地为 CRLF，与仓库 LF 口径不一致，每次提交后都留一条整文件改写的残留

```
`.csiv/复盘报告-S92.md`（S93 时生成）、`.csiv/复盘报告-S93.md`（S94 时生成）在磁盘上是 CRLF，而仓库按 LF 存。`git add` 走 autocrlf 归一化后索引是 LF，工作区仍是 CRLF，于是每次台账提交都会在 `git status` 留一条 `M .csiv/复盘报告-SXX.md`；`git diff --cached` 显示 347 insertions / 347 deletions，`git diff --cached --ignore-cr-at-eol` 为空——纯换行改写。连续两轮都出现，兜底动作是提交后 `git checkout HEAD -- <该文件>`，但那是清理症状而不是修因。
```
- 来源: issues.jsonl  建议: `事后复盘.py` 写归档文件时显式 `newline='\n'`（与其它 .csiv 文件一致）；或在仓库加 `.gitattributes`：`.csiv/** text eol=lf`。

### ISS-issuesjsonl-b7d36a11 [minor] VERIFY

覆盖率分析混了多个目标/模式的 trace，`moon coverage analyze` 直接报 `conflicting trace metadata` 且 rc=1，没有 Total 行

```
先跑过 debug/release 四目标再跑 `moon test --target wasm --enable-coverage`，analyze 输出 `error: conflicting trace metadata for file id 'walkzzz/torch/ir$model'`，`grep -E '^Total: '` 无输出，rc=1。`moon clean` 后只跑单目标 coverage，analyze rc=0，`Total: 470 uncovered line(s) in 58 file(s)`。上一轮报告的 504 行/60 文件是在未 clean 的目录里测的，与本轮 470/58 不是同一口径——两个数都不能当趋势看。
```
- 来源: issues.jsonl  建议: 覆盖率口径固定成「moon clean → 单目标 --enable-coverage → analyze」，并把这三步写进脚本；否则每次数字变动都分不清是代码盖住了行还是 trace 脏了。

### ISS-issuesjsonl-2243e2c4 [minor] RELEASE

`docs/errors.md` 在 HEAD 里是混合换行（58 个 CRLF + 21 个 LF），一次 Edit 就把它拉平成单一风格，`git add` 出 22/21 的假改动

```
`git diff --cached --numstat -- docs/errors.md` 先得到 22/21，而 `-w` 显示只有 1 行新增；用 python 比对 HEAD 字节：`crlf=58 lf_only=21`，工作区变成 `crlf=80 lf_only=0`。改用「取 `git show HEAD:docs/errors.md` 的字节、只在目标行后插入一行（沿用该行的 EOL）」后，numstat 变成 1/0。
```
- 来源: issues.jsonl  建议: 对混合换行的历史文件不要用整文件重写式编辑；插入一行就按字节插，或用一个小脚本先检测 EOL 再写。

### ISS-issuesjsonl-8286a5b2 [minor] RELEASE

`--auto-bump patch` 在「本地版本 > 远端、但本地号已被并发会话占用」时不升版，直接 same-version-different-content

```
1.4.30 已被并发会话发出（versionId 648917），本地内容不同 → 命中 `same-version-different-content`。此时本地 1.4.30 明显大于远端 1.4.26，`--auto-bump` 判定「不需要 bump」，于是既不升版也不发，只能人工改号到 1.4.31。语义上 auto-bump 应覆盖「同号不同内容」这一情形。
```
- 来源: issues.jsonl  建议: `status=same-version-different-content` 且带 `--auto-bump` 时，直接升 patch 再发一次，而不是把球踢回人工。

### ISS-issuesjsonl-2b28fd82 [minor] VERIFY

记录问题.py 的 --help 把 detail 写成可选文字，源码里它其实是文件路径，路径不存在时静默降级成空串

```
python scripts/记录问题.py --help 输出：用法: 记录问题.py <项目根> <severity> <stage> <summary> [target] [detail]
按此帮助把 detail 当文字传入（第 6 个位置参数），实际写入 issues.jsonl 的 detail 是空串：
recorded: {"severity":"major", ..., "detail": "", ...}
源码 scripts/记录问题.py:17 才是真相：
  if len(sys.argv) > 6 and Path(sys.argv[6]).exists():
      detail = Path(sys.argv[6]).read_text(encoding="utf-8", errors="replace")[-2000:]
即 [detail] 是**文件路径**，不是文字；路径不存在时静默降级成空串，不报错也不警告。
代价：两条「证据完整」的问题记录 detail 全空，直到人工 grep 才察觉。
建议：help 改写成 [detail-file]，路径不存在时打 warning（或直接 exit 2），别静默降级。

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-16c5cd46 [nit] RETRO

formal/MTorch/Clip.lean 的模型只覆盖 clip_grad_value 的值域语义，未覆盖本轮新增的"非有限不缩放"不动点

```
`formal/README.md` 的 `MTorch/Clip.lean` 行声明"a clipped value stays in [lo, hi]; clipping is idempotent; in-range value passed through"，讲的是 `clip_grad_value`。本轮给 `clip_grad_norm` 定的"非有限范数不缩放、如实返回"没有任何形式化对照物；check_formal 仍 rc=0（它比对的是覆盖清单而非语义完备）。
```
- 来源: issues.jsonl  建议: 在 Lean 侧补一条 `isFinite norm = false → scale = 1` 的引理并把 `clip_grad_norm` 的范数返回也纳入模型；不急，属清单完备性。

### ISS-issuesjsonl-f3556ed6 [nit] VERIFY

check_errors 不接受「族级省略」写法：docs/errors.md 里写 `RMSprop ... must be ...` 会被判「源码里找不到这条消息」

```
本轮先尝试给 RMSprop 的五条边界写一行族级说明（`| \`RMSprop ... must be ...\` | ...`），check_errors 报 `optim/rmsprop.mbt 里找不到消息「RMSprop ... must be ...」`、ok=false。它把表格首列当作必须在源码里出现的字面量键，所以族级合并写法不可用，必须逐条列。这不影响正确性（逐条列更精确），但意味着「10 条同族消息」会占 10 行表格，文档会变长。
```
- 来源: issues.jsonl  建议: 要么在 check_errors 里支持「族级行」（例如以 `...` 结尾的键视为前缀匹配），要么在 docs 里明确写「每条消息一行」。本轮选后者（拆成 5 行）。

### ISS-issuesjsonl-09232cdf [nit] INIT

SKILL.md 0.1 写的 `sync_publish.py auto --project-root` 与实际参数不符：脚本只收 `--mode auto`

```
按 1.4.5 的 0.1 节执行 `python scripts/sync_publish.py auto --project-root ...`，argparse 报 `unrecognized arguments: auto`；`--help` 显示只有 `--mode {auto,check,upgrade,publish}`。改用 `--mode auto` 后正常：`status=up-to-date`、`doctor: pass`。
```
- 来源: issues.jsonl  建议: 把 0.1 节第 1 步的命令写成 `python3 scripts/sync_publish.py --mode auto --project-root <项目根目录>`，或让脚本接受位置参数作为 `--mode` 的简写。

### ISS-issuesjsonl-1d586d01 [nit] RETRO

ops/loss.mbt 的 class_index 挡住 NaN 靠的是 raw != raw.floor() 的副作用，不是显式意图，改一句 floor 检查就会重新漏

```
`ops/loss.mbt:28` 的 `if raw != raw.floor()` 本意是「不是整数」，它顺带挡住 `NaN` 是因为 `NaN != NaN` 为真。随后 `if raw < 0.0 || raw >= classes.to_double()` 仍是越界式写法，对 `NaN` 两侧皆假。当下行为正确（0.1.228 的 4 项测试钉住了 `NaN` 目标不被读成第 0 类），但正确性依赖前一句的副作用：若有人把整数检查改成 `raw.floor() != raw`（等价，仍安全）以外的形式，或把两条检查调换顺序，`NaN` 就会重新落到越界式的漏里。0.1.241 修 BCE 时正是靠这一点解释了「为什么 loss.mbt 是安全的」。
```
- 来源: issues.jsonl  建议: 在 `class_index` 里把第二句也写成正向（`if !(raw >= 0.0 && raw < classes.to_double())` 或先显式 `if raw != raw` 报错），使 NaN 的拒绝成为显式意图而不是副作用；两条消息保持不变。

### ISS-issuesjsonl-698df38d [nit] RELEASE

`--record` 的清单结论只写 stderr，CI 只归档 stdout 产物时事后看不到「这次重录域变了」

```
`resolveItems` 的 note 走 `console.error`。CI 的写法是 `node scripts/check_perf_commit.mjs --record … > docs/perf-baseline.json`，stderr 进作业日志，随日志轮转消失；产物里只剩一份没有来历说明的基线。建议把 note 同时写进基线 JSON 的 `recording_note` 字段（或 stdout 报告的 `notes[]`），让「域为何变成这样」跟着产物走。
```
- 来源: issues.jsonl  建议: 把给人看的结论写进产物本身，不要只写进会被轮转掉的日志。

### ISS-issuesjsonl-9034fc86 [nit] RELEASE

报告的 `notJudged` 只有检查项 id，没有原因：`--profile=ci` 跳过与「非参考机」跳过混在同一个数组里

```
`checks.filter((c) => c.skipped).map((c) => c.id)` 得到 `["PC-3"]`，但「为什么没判」只在 detail 文本里。产物被单独归档后（`perf-commit.json`），读的人看到 notJudged 无法区分「这是 CI 档本来就不判绝对值」还是「这台机器不是参考机」。建议改成 `notJudged: [{id:'PC-3', reason:'ci-profile'|'host-mismatch', detail:'…'}]`。
```
- 来源: issues.jsonl  建议: 「没判」和「判了通过」是两种结论，报告结构里不能只留一个 id 让人猜原因。

### ISS-issuesjsonl-1a43502f [nit] VERIFY

剩下 29 条纯插值拼接的消息在反向门里检索不到（`\{name}: \{format_ms(s)} ms/iter`、`  a = \{a.describe()}`），现在只报不阻断

```
这些消息由若干短片段拼成，最长片段也短于 12 字符，没有能逐字检索的静态内容。门禁把它们计入 `reverse.hidden` 并在 stderr 逐条列出，但**不**判失败——「检索不到」与「没写就不用检查」是两件事，前者必须说出来，后者才是缺陷。口径写进了 `docs/ci.md`。
```
- 来源: issues.jsonl  建议: 若要继续收紧：可对 hidden 项按「消息所属包」要求人工在 docs/errors.md 里登记一个语义等价的说法，再让门禁核对那段自然语言；或者给这类消息加一个显式的 `// gate-ignore` 约定，把「有意跳过」与「漏检」分开。

### ISS-issuesjsonl-f2a1f4de [nit] VERIFY

新写的门禁检查放进主流程后，自测分支被自己挡住：`--self-test` 先被「必须恰好两个位置参数」判死

```
S104 第一次跑 `--self-test` 的实测输出是 `check_convbench 参数错误：需要恰好两个位置参数…收到 0 个`（rc=1）。原因是位置参数校验写在 self-test 分支之前。同类问题在 S103 的 `check_bench` 上没发生，纯属顺序不同，说明这不是一次性笔误，而是「新增硬校验」与「既有自测入口」之间的固有顺序风险。
```
- 来源: issues.jsonl  建议: 约定：任何 `check_*.mjs` 里，`--self-test` 分支必须在「位置参数个数 / 取值合法性」之前处理，或在位置参数校验上加 `!args.flags.has('self-test')`。建议在 `scripts/lib/argv.mjs` 注释里写死这条，并让各门 self-test 的 first-line 断言覆盖「带 --self-test 且零位置参数必须 rc=0」。

### ISS-issuesjsonl-4685a131 [nit] RELEASE

流程对撞：SKILL 要求发现问题立刻落盘 issues.jsonl，而 release_ready --tag 要求发布前工作区干净——两条硬规则在发布前必然冲突，只能多做一次空提交

```
$ node scripts/bump_version.mjs 0.1.265    # rc=0
$ moon info && moon fmt --check && moon check --target all --deny-warn   # 全 rc=0
$ node scripts/check_readme_sync.mjs --fix     # ok:true fixed:true
$ git add ... && git commit -F .git/S117_MSG.txt
[main e7f5973] ...
$ git tag -a v0.1.265 && git push
$ node scripts/check_release_ready.mjs --tag v0.1.265 --version 0.1.265
ok False  rc=1
vcs {'dirty': [' M .csiv/issues.jsonl'], 'tagExists': True, 'tagIsAncestor': True}
problems ['工作区有未提交改动（ M .csiv/issues.jsonl）：moon publish 发的是磁盘上的代码，
           tag 指的是 commit，两者不是同一份']

—— 判据本身没错：工作区确实脏。错的是流程顺序。
SKILL 〇.1 要求「每发现一个问题，立刻向 .csiv/issues.jsonl 追加一行，禁止等到结束再补记」；
而 check_release_ready --tag 要求「发布前工作区必须干净」。两条硬规则在发布前必然对撞：
本轮在 VERIFY 阶段记录了这条 minor，于是源码提交之后 issues.jsonl 仍脏，
带 tag 的发布门当场判红（历史 9 轮都是「先发布、后记录」，所以从没撞上）。

临时处置（本轮实际走的）：
$ git -c core.autocrlf=false add .csiv && git commit -F .git/S117_LEDGER1.txt
$ node scripts/check_release_ready.mjs --tag v0.1.265 --version 0.1.265
ok True  vcs {'dirty': [], ...}  — 多一次台账提交，绿了。

建议：`--tag` 判据把「代码脏」与「过程记录脏」分开——`.csiv/` 是过程产物，不进包
（moon publish 打的是 .mbt/.mbti/moon.mod 这些），把它算进 dirty 只会逼人做一次空提交。
可选做法：vcs.dirty 里单独分出 dirtyProcess（只含 .csiv/ 的改动），不参与 ok 判定，
但在报告里照常列出，避免「悄悄忽略」。

```
- 来源: issues.jsonl  建议: （无）

## 已关闭（不计入上面统计，列出来供核对）

| # | 严重度 | 阶段 | 摘要 | 处置 |
|---|--------|------|------|------|
| 1 | blocker | DISCOVER | softmax/log_softmax 在零宽维度上整数除零，进程崩溃（0xc0000094） | （未写处置） |
| 2 | blocker | DISCOVER(round2) | 广播把 0 与 1 合成 1，空张量被放大成非空后越界，PanicError 整进程崩 | （未写处置） |
| 3 | blocker | RELEASE | 本机 SkillHub 凭据被清空（`~/.skillhub/credentials.json` 的 orgs 为空），1.4.31 无法发布 | 判据过窄，改为按回执判定：orgs 为空只说明该国文件里没有组织级条目，不等于不能上传——本机回执 history 有 11 条成功记录（1.4.32→1.8.0，versionId 648951→649197 递增、zipBytes/up |
| 4 | major | DISCOVER | cross_entropy / nll_loss 在空批次上返回 NaN，nll_loss 还不校验 target 长度 | （未写处置） |
| 5 | major | DISCOVER | docs/limits.md 未记录空维归一化、非有限输入归一化、损失空集三种边界 | （未写处置） |
| 6 | major | DISCOVER(round2) | layer_norm 在空批次 [0,D] 上崩：逐行减均值是 [N,D]-[N,1] 广播，N=0 命中同一条 0×1 缺陷 | （未写处置） |
| 7 | major | DISCOVER(round2) | einsum 用 0 当「标签不存在」哨兵，与「尺寸为 0 的标签」混淆，误报 output label 不在操作数里 | （未写处置） |
| 8 | major | DISCOVER | max_pool2d 用 -1.0e308 当窗口最大值的初值，全 NaN 窗口被夹成 -inf，且 arg 恒指 0 让梯度落到非最大值元素 | （未写处置） |
| 9 | major | DISCOVER | Tensor::max_value/min_value 与 argmax/row_argmax 对 NaN 是顺序相关的：同一个多重集换个顺序得到不同结果 | （未写处置） |
| 10 | major | VERIFY | 把 NaN 判定直接写进池化内层循环会触发 PC-3 性能承诺门：native/max_pool2d 1.45x > 1.35x | （未写处置） |
| 11 | major | DISCOVER | sqrt 对负输入返回 0：sqrt(-1) = 0、sqrt(-4) = 0，应有 NaN | （未写处置） |
| 12 | major | DISCOVER | relu(NaN) = 0，与 S62 定下的 NaN 传播口径相反 | （未写处置） |
| 13 | major | DISCOVER | embedding_gather 用 to_int 兜底索引：3.5 读第 3 行、NaN 读第 0 行 | （未写处置） |
| 14 | major | DISCOVER | serialize 写得出、deserialize 读不回：非有限值被当成「不是数字」 | （未写处置） |
| 15 | major | DISCOVER | checksum 对非有限张量被静默重算，等于不校验 | （未写处置） |
| 16 | major | DISCOVER | F16/BF16 的 cast_value 把 ±inf 变成 NaN | （未写处置） |
| 17 | major | DISCOVER | 优化器动量缓冲读端只认 Number，跑飞后的状态无法 resume | （未写处置） |
| 18 | major | DISCOVER | allclose / Tolerance::allows 对无穷同时反答：相等的判不等，异号的判相等 | （未写处置） |
| 19 | major | DISCOVER | 空批次的注意力用 PanicError 结束进程（heads[0] 读空数组） | （未写处置） |
| 20 | major | DISCOVER | uniform 的非法采样区间用 PanicError 结束进程（low > high / 非有限 / low == high） | （未写处置） |
| 21 | major | DISCOVER | 负轴在图上被解析、在 eager 被拒绝：Transpose(d0=-1) 声明得通、执行抛 InvalidArgument | （未写处置） |
| 22 | major | GREEN | numel 在 Int32 里连乘回绕：形状说四十亿元素、缓冲区为空，且 from_data 的长度校验用同一个回绕值抵消 | （未写处置） |
| 23 | major | GREEN | 广播结果的元素数从不检查（broadcast_shape 只合并轴不乘），图上声明处也不检查 | （未写处置） |
| 24 | major | GREEN | cat 在首块轴 0 为空时把之后所有块偏量算成 0：静默错值，形状正确 | （未写处置） |
| 25 | major | GREEN | cat 的 rank-0 输入读越界（PanicError，进程级退出 0xc0000409） | （未写处置） |
| 26 | major | GREEN | cat 不校验 dtype/device，且绕开 tracked_output：静默截断 + 静默断开自动微分 | （未写处置） |
| 27 | major | GREEN | Tensor::copy 保留 requires_grad 却不挂闭包：副本是个「声称要梯度的叶子」 | （未写处置） |
| 28 | major | GREEN | argmax 用输入的 dtype 存下标：bool 折成 1、f16 超 2048 只能存偶数且会越过上界 | （未写处置） |
| 29 | major | GREEN | load_parameters 校验了形状，却把载荷里的 Double 直接写进活参数的 data：f16 参数能装下 f32 才表示得出的值 | （未写处置） |
| 30 | major | VERIFY | 性能门禁的噪声大于预算：固定 5 次迭代取均值 + 比值取最小-of-N + 固定 1.35x，三处让判定不可复现 | （未写处置） |
| 31 | major | GREEN | 梯度裁剪在它唯一该起作用的地方失灵：inf 梯度被 max_norm/(inf+1e-6)=0 缩放成 NaN，同一张量里有限的元素也被抹成 0，per_param 还记账成 max_norm 谎报已裁 | （未写处置） |
| 32 | major | GREEN | 四个训练驱动把裁剪算出的范数丢掉（ignore(clip_grad_norm(...))），非有限梯度照样落地；fit 系列更在 History::append 处才死 | （未写处置） |
| 33 | major | GREEN | `ZeroGrads` 走的是「清空」而不是「清零」：动量不衰减、weight decay 不生效、Adam 矩冻结而 t 白走一步 | （未写处置） |
| 34 | major | DISCOVER/RED/GREEN | 三个调度器的 min_lr 地板只查越界：NaN 两侧比较皆假，CosineAnnealingLR / WarmupCosineLR / ReduceLROnPlateau 全放行 | （未写处置） |
| 35 | major | DISCOVER/RED/GREEN | 两个 BCE 的 target 门只查越界：NaN 标签被两侧比较同时放过，整个 batch 的 loss 变 NaN 而梯度只坏一项 | （未写处置） |
| 36 | major | DISCOVER | PC-2 的判定域由本次测量自己决定：每次判定都按「本轮 native 中位数 ≥ 0.5 ms」筛参与项，同机复跑贴边项抖动就改参与项数，承诺表写死的项数随之失效 | （未写处置） |
| 37 | major | DISCOVER | 判定域搬进基线后，写它的那一步仍在按本次测量重新投票：`--record` 重录即重算 `cross_backend_items`，0.1.242 固化的 15 项一次重录就静默变成 14 项 | （未写处置） |
| 38 | major | VERIFY | 反向错误门只认第一个 `\{` 之前的静态前缀，短于 12 字符就整条丢弃且不留痕迹：全仓 948 条 raise 消息有 193 条在检查范围外（两成） | （未写处置） |
| 39 | major | VERIFY | 发布门不认识命令行参数就当没写过：`--tag` 拼错（`--tga`/`--tags`）会让 G4 里唯一核对 tag 与版本的检查整段消失，报告仍是 "ok": true | （未写处置） |
| 40 | major | VERIFY | 其余五个文档门对拼错的参数一句不吭：`--tgas` 喂给 check_errors / check_scope / check_limits / check_formal / check_quickstart 全部 rc=0 | （未写处置） |
| 41 | major | VERIFY | 覆盖率门的三条命令行都被吞掉了：`--minlib=99` / `--min-lib 99` / 多余位置参数一律静默退回默认 80，`--min-lib=abc` 更让 `ok:false` 配上 0 退出码 | （未写处置） |
| 42 | major | VERIFY | `--record=x` 把「重录基线」静默变成一次「判定并绿」：基线一个字节没变，报告 `ok:true` | （未写处置） |
| 43 | major | RED | self-test 的子进程断言未防递归，`--self-test` 无限 spawn 把执行环境拖到离线 | （未写处置） |
| 44 | major | VERIFY | `--fix` 拼错让「修」变成「查」，而「查」也返回 `ok:true` 且没有 `fixed` 字段；这个门还是九门里唯一没有 self-test 的 | （未写处置） |
| 45 | major | VERIFY | 不传文件时 bench 门拿上一次的 bench-wasm.txt 判绿：这一次没跑，被读成这一次通过了 | （未写处置） |
| 46 | major | VERIFY | `--min-metric=20`（少一个 s）与 `--min-metrics 20`（空格）都静默退回 15：门槛降了 5，少 5 条度量也绿 | （未写处置） |
| 47 | major | VERIFY | `--summary=out/a=b.md` 让表写到了 `out/a`：一个 `=` 把输出换了位置，报告照绿 | （未写处置） |
| 48 | major | VERIFY | check_convbench 读不到文件时甩 Node 堆栈：门崩溃了，convbench-gate@1 报告一次都没打印 | （未写处置） |
| 49 | major | VERIFY | `filter(!a.startsWith('--'))` 吞掉一切未知开关（`--tgas` rc=0），`--help` 被误诊为「缺两份输入」；判词形状随参数个数变化 | （未写处置） |
| 50 | major | RETRO | 自我迭代的 baseline 自带 3 个 fail：S103 留下的「经验库.md」改动让 ISO-001 恒红，收敛判据退化成「自己对自己」 | 原诊断被证伪：references/经验库.md 早在 _tree_hashes 里被显式排除，converged 判据并不是根因。真因是 ISO-001 用全量 sha256 把并发会话的 version 行/变更记录追加判成污染——S1 |
| 51 | major | VERIFY | 十一道门里只有 check_release_ready 自己抄了一份 argv，且它的错误文本自打自 | （未写处置） |
| 52 | major | VERIFY | `--tag v0.1.999 --self-test` 把 tag 静默丢掉：rc=0，那个 tag 一个字都没被检查 | （未写处置） |
| 53 | major | VERIFY | 唯一不可 import 的门：顶层 await main() + 函数内 process.exit，import 就等于跑一次发布检查 | （未写处置） |
| 54 | major | VERIFY | 没有任何一道门在检查「门自己还在不在」：新增或漏写一道门，文档会静静地变成假话 | （未写处置） |
| 55 | major | VERIFY | 三道门在 CI 里从不跑 --self-test：readme_sync / coverage / convbench 只判定不自证 | （未写处置） |
| 56 | major | VERIFY | 门清单自证只核了三道证据（磁盘 / argv / 文档），对「CI 里跑没跑」完全无感 | （未写处置） |
| 57 | major | VERIFY | LIC-001 要求「zip 内有 LICENSE」，而 SkillHub 打包白名单拒收无扩展名文件——门禁要求的产物被平台判非法 | （未写处置） |
| 58 | major | VERIFY | ISO-001 用全量 sha256 判隔离，把并发会话的合法版本递增判成「用例污染本体」，连带 blocking 恒红两轮 | （未写处置） |
| 59 | major | VERIFY | 门禁清单的四道证据全是字符串匹配，一道门自检彻底坏掉时清单照样报全绿 | （未写处置） |
| 60 | major | VERIFY | release_ready 的第五道证据只看退出码：自检空转成 exit(0) 仍判全绿 | inspectGates 新增 exitOnlySelfTest：rc=0 但 stdout 不是带 schema 的 JSON 即判红；selfProves() 只认 JSON + schema + ok!=false。钉住用例：self |
| 61 | major | SYNC | sync_publish --mode auto 把「版本号相等」当成「内容相同」：本机凭据与回执全空仍报 up-to-date | sync_publish.py 的 auto 分支 local==remote 不再直接报 up-to-date：先取本机回执并核内容指纹——指纹一致才 up-to-date，指纹不一致报 same-version-different-co |
| 62 | major | VERIFY | 门禁清单只扫 check_*.mjs：bump_version 的自检可从 CI 静默删除，且 missingSelfTest 判据查错字符串 | 新增 TOOL_SELF_TESTS 与 inspectToolCoverage()，对 bump_version.mjs 用与门完全相同的三条静态判据，结果进 gates.tools；--verify-gates 时工具也真跑 selfP |
| 63 | major | VERIFY | 门禁清单把自己豁免出 --verify-gates：递归理由不成立，导致检查者本人无人检查 | 去掉自身豁免：清单自己进 runOne() 并写 gates.selfChecked；递归护栏改为 spawn 带 CSIV_GATE_CHILD=1、子进程遇自己记 selfSkippedRecursion 并 push problem（ |
| 64 | major | VERIFY | 本地镜像门禁是一张更短的清单：quality_gate.ps1 自称 CI 镜像却只跑 6/11 门、从不跑 --verify-gates、全仓零引用 | 新增第十二道门 check_local_mirror.mjs：R1 镜像门∪显式 $skip 表必须等于磁盘 check_*.mjs（多一个少一个都红）、R2 $skip 每项必须带非空理由、R3 镜像必须跑 --verify-gates、 |
| 65 | minor | DISCOVER | docs/errors.md 的校验是单向的：源码新增报错不会让门禁变红 | （未写处置） |
| 66 | minor | VERIFY | 反向门禁首版正则只认 raise @core.X(，core/ 内部不带限定的 raise 漏检（负例 rc 仍为 0） | （未写处置） |
| 67 | minor | VERIFY | 覆盖率报告在源码行数变化后会报 counter length mismatch，必须先 moon clean | （未写处置） |
| 68 | minor | SPECIFY | select/masked_fill 要求掩码与数据同 dtype，BOOL 掩码被拒，但这一边界此前没有任何文档或测试 | （未写处置） |
| 69 | minor | RETRO | 事后复盘.py 不读 issues.jsonl 的 status 字段：已关闭的历史问题仍被计入「阻断自我迭代」 | （未写处置） |
| 70 | minor | VERIFY | 新增 raise 文案未进 docs/errors.md，errors-gate@2 反向门先红 | （未写处置） |
| 71 | minor | VERIFY | PC-3 在本机连续复跑时抖动：每次跑出不同的 1.4–1.8x 违约项，且包含 exp/log/randn/图编译等本轮未改动路径 | （未写处置） |
| 72 | minor | VERIFY | uniform 是唯一不带 device~ 的构造器（rand / randn / zeros / full 都带） | （未写处置） |
| 73 | minor | DISCOVER | 「已由测试与文档钉住」被当成「有意设计」的口径过宽：S70 的 copy 就是被钉住的错误语义 | （未写处置） |
| 74 | minor | VERIFY | 性能门禁在本机已到「同一份代码一会儿红一会儿绿」的程度：五次复跑两档全绿只有一次 | （未写处置） |
| 75 | minor | DISCOVER | numerics 的精度 docstring 是「~」口径，实测略超（approx_exp 1.58e-7 vs 声称 ~1.2e-7；fast_tanh 6.04e-8 vs ~5e-8） | （未写处置） |
| 76 | minor | RETRO | 四个训练驱动入口用 ignore(clip_grad_norm(...)) 丢弃返回的范数，修复后爆炸批次会让权重变 ±inf（此前是 NaN），无人按范数决定丢步 | （未写处置） |
| 77 | minor | GREEN | batches 在两个 epoch 驱动里报批数、在两个 accum 驱动里报步数，docstring 却统一写「optimizer steps taken」 | （未写处置） |
| 78 | minor | GREEN | ZeroGrads 在有动量或 Adam 状态时的实际位移只有文档说明，没有测试钉住 | （未写处置） |
| 79 | minor | GREEN | 文档把一个没实现的行为当成事实写了一版：`ZeroGrads` 的「动量照常衰减」在 0.1.223 里不成立，还进了 limits/usage/acceptance 三处 | （未写处置） |
| 80 | minor | DISCOVER | 三条精度声明两条偏乐观、一条把同伴说好了两个数量级；旁边的测试只检到 1e-6、网格步长 0.23 | （未写处置） |
| 81 | minor | DISCOVER | BatchNorm2d 把有偏方差折进 running_var：eval 态激活被放大 sqrt(count/(count-1))，count=2 时 41% | （未写处置） |
| 82 | minor | GREEN | 3 份测试把旧的有偏口径钉在断言里（5.25 / 2.5 / 3.25 / (2/3)^0.5），修实现时必须逐条改到无偏值 | （未写处置） |
| 83 | minor | DISCOVER | 快照回写按 numel 校验，而两处 docstring 写的是形状：[2,3] 的快照能写进 [3,2] 的参数 | （未写处置） |
| 84 | minor | GREEN | 改口径时一条既有断言跟着红：sprint-46 的 anchor 拒绝消息钉的是“covers 4 values but the model has 6” | （未写处置） |
| 85 | minor | DISCOVER | cross_entropy / nll_loss 对截断后的整数做范围检查：1.5 成第 1 类、-0.5 与 NaN 成第 0 类且不报错 | （未写处置） |
| 86 | minor | VERIFY | 新增 raise 消息没写进 docs/errors.md，errors 门（errors-gate@2）第一次 rc=1 | （未写处置） |
| 87 | minor | GREEN | 整性检查先于范围检查，两条新用例的期望句子要跟着改（-0.5 报 "is not an integer" 而非 "outside"） | （未写处置） |
| 88 | minor | DISCOVER | train 侧读标签仍是 to_int 直读：targets_i32 / accuracy / top_k_accuracy 与损失的口径不一致 | （未写处置） |
| 89 | minor | VERIFY | check_errors 看不见以插值开头的错误消息（`"\\{what} target class …"` 的静态前缀长度为 0） | （未写处置） |
| 90 | minor | GREEN | 空批把 0.0/0.0 = NaN 折进 running_mean，running_var 却一点没动（S77 count == 1 的上一格） | （未写处置） |
| 91 | minor | DISCOVER | update_running 是 pub，单独调用时传 rank < 4 的张量仍会越界读 shape[3] | （未写处置） |
| 92 | minor | GREEN | BatchNorm2d::new 的两个超参没有值域：momentum 越界即外推发散、eps 为负让根号变虚数 | （未写处置） |
| 93 | minor | RELEASE | eps 的值域只剩 ops 层入口没查：LayerNorm / GroupNorm 已于 0.1.234 收口 | （未写处置） |
| 94 | minor | DISCOVER | SGD / RMSprop 的 momentum 校验写成 `m < 0.0 // m >= 1.0`，NaN 两侧比较都为假 → 被放过（0.1.232 已修） | （未写处置） |
| 95 | minor | GREEN | 优化器包的 12 处区间判断都是「越界才报错」，NaN 与任何数比较都为假 → 一路放行 | （未写处置） |
| 96 | minor | GREEN | 「越界才报错」在 optim 之包外还剩六处：dropout、调度器 base/gamma、plateau、groups、arange.step、early_stop | （未写处置） |
| 97 | minor | GREEN | 两个归一化层的 eps 完全没有值域，LayerNorm 的 normalized_shape 也没有下限 | （未写处置） |
| 98 | minor | RELEASE | eps = +inf 在两个归一化层里静默返回全 0，而门禁只挡了负值与 NaN | （未写处置） |
| 99 | minor | DISCOVER | BatchNorm2d::apply 的 eval 分支不查秩：rank-2 [2,2] 被广播成 [1,2,2,2] 的 8 元素输出，形状翻倍却不报错 | （未写处置） |
| 100 | minor | DISCOVER | train.save 的 lr 不查非有限：写出 "lr":"NaN" / "Infinity" 的检查点，peek 自己读不回来 | （未写处置） |
| 101 | minor | RETRO | docs/architecture.md 的 nn 段落错落在 train 行：S88/S89 追加的 4 项说明写进了错误的包 | （未写处置） |
| 102 | minor | RETRO | Skill 1.4.5 的 scripts/事后复盘.py 不读 status：把 issues.jsonl 全部历史行都算成未关闭，blocking 被历史 blocker 置真 | （未写处置） |
| 103 | minor | DISCOVER | docs/ci.md 把 PC-2 的阈值写成「wasm 相对 native 劣化 > 4×」，门禁实际读基线里的 5.0×，照文档核验会算错 | （未写处置） |
| 104 | minor | GREEN | 跨后端门限 0.5 ms 在 `--record` 的 filter 与基线字段 `cross_backend_min_native_ms` 各写一次，改一处就分裂成两套口径 | （未写处置） |
| 105 | minor | DISCOVER | PC-3 的基线记了机器身份（env.cpu / cores），判定时却从不比对：reference 档换台机器跑，CPU 差异会被整片判成回归，报告里一行字都没有 | （未写处置） |
| 106 | minor | INIT | 0.1 同步门报 `status=failed`：本地 Skill 1.4.10 高于远端 1.4.9，但 `skillhub publish` 因未登录被拒 | （未写处置） |
| 107 | minor | INIT | 发布卡点的根因不是缺 key：PATH 上的 `skillhub` 是第三个项目（v1k22/skillhub-registry 0.1.0），只有 info/list/pull/search/show/validate，没有 login/publish | （未写处置） |
| 108 | minor | VERIFY | S80 记的「check_errors 看不见以插值开头的错误消息」本轮关闭：真正的口径是「前缀太短」，比原记录严重（71→193 条，取决于扫描口径） | （未写处置） |
| 109 | minor | VERIFY | docs/ci.md 的脚本表只列了 4 道门，漏掉 7 道 | （未写处置） |
| 110 | minor | RELEASE | 变更记录 1.4.30 节正文被占位符顶掉，留下 `PLACEHOLDER_NOT_USED，` 半句 | （未写处置） |
| 111 | minor | RELEASE | bump_version.mjs 只搬两处版本引用，torch.mbt 的 VERSION 常量与 docs/usage.md 的版本标注每次都要手工补 | TARGETS 扩到四处（moon.mod / README.mbt.md / torch.mbt 的 pub const VERSION / docs/usage.md）并各带 current() 提取器，三分 changed / ali |
| 112 | minor | RELEASE | bump_version.mjs 只搬两处版本引用就报成功（rc=0），torch.mbt 与 docs/usage.md 仍停在旧版本 | TARGETS 扩到四处（moon.mod / README.mbt.md / torch.mbt 的 pub const VERSION / docs/usage.md）并各带 current() 提取器，三分 changed / ali |
| 113 | minor | RETRO | 台账脚本在 Windows 上 write_text 默认按 os.linesep 翻译：关一条问题把整本 issues.jsonl 从 LF 改成 CRLF | 关闭问题.py 1 处 + 事后复盘.py 4 处 write_text 全部加 newline="\n"；复跑事后复盘验证 复盘报告.md / 复盘报告-S112.md / issues.json / state.json / issue |
| 114 | minor | VERIFY | CI 对 quality_gate.ps1 的唯一引用是一句注释：剥掉注释后真调用为 0，这面自称 CI 镜像的镜子 CI 从来没跑过 | R6 判据：stripYamlComments() 剥掉 YAML 注释后在 ci.yml 里找 quality_gate.ps1，找不到即 ok=false；ci.yml 新增 local-mirror job 真跑 -QualityOn |
| 115 | minor | VERIFY | 发布门不认工作区：核完版本号/tag 名/文档版本三个字符串就绿，脏工作区下 --tag 仍 ok:true——而 moon publish 打的是磁盘文件、tag 指 commit | 新增 inspectVcs() 纯函数 + readVcs(tag)：带 --tag 时要求 git status --porcelain -uno 为空、tag 存在且 merge-base --is-ancestor tag HEAD  |
| 116 | minor | VERIFY | 发布链路是一张更短的清单：release.yml 是唯一会 moon publish 的工作流，却只跑 1 道门、不跑 --verify-gates，12 道门里另外 11 道的自检在发布链路上一次都没跑 | check_local_mirror.mjs 新增 R7 publishersWithoutVerifyGates()：扫 .github/workflows 下所有 yml，剥注释后含 moon publish 的必须含 --verify |
| 117 | minor | VERIFY | 发布证据是兜出来的：release.yml 三条证据命令（bench x2 + memcheck）全带 // true，失败也绿，报错文本被当成证据挂上 GitHub Release；且从无 test -s 断言 | check_local_mirror.mjs 新增 R8 evidenceNeverFails(workflows)：被 gh release create 归档的文件，其生产行不许带 // true（进 swallowedEvidence |
| 118 | minor | VERIFY | 证据断言只核非空与行数下限，不核形貌：五行报错堆栈也能过 Assert evidence is real；新增第十三道门 check_release_evidence 要求标题行与计量单位 | 新增第十三道门 scripts/check_release_evidence.mjs（release-evidence@1）：E1 按文件名认已登记形貌、没登记直接红；E2 标题行；E3 计量单位（bench 8 行 ms/iter + 1 |
| 119 | minor | VERIFY | --record 不看 profile：在 --profile=ci 档上录基线 rc=0，把「不该比绝对值」的测量写成 reference 判据，且 env.cpu 落成 unknown 使 PC-3 的跨机 skip 失效 | check_perf_commit.mjs 在 main() 读任何文件之前加早退判据：--record 与 --profile=ci 同时出现即退出 2、error record-not-in-ci，stderr 写明「一份不该比绝对值的 |
| 120 | minor | VERIFY | --record 的 env 不真去问机器：不传 --cpu/--cores 时录出 cpu unknown / cores 0 的基线，而同一文件的判定侧 hostFingerprint 早已真问 os.cpus()；unknown 在 describeHostMismatch 里等于「比不出来照判」 | 修 check_perf_commit 录制侧复用 hostFingerprint 并加 record-needs-cpu 拒绝；新增 7 条自检用例 recordCpuProbed/recordCoresProbed/blankCpuIg |
| 121 | nit | TASK | 梯度表对并列（tie）输入做有限差分没有意义，max_pool2d 全相等窗口的差分会误报 | （未写处置） |
| 122 | nit | VERIFY | docs/limits.md 未记录 F16/BF16 指数范围不钳制 | （未写处置） |
| 123 | nit | DISCOVER | 负轴在 view 类算子与归约类算子之间口径不一（transpose/unsqueeze 拒绝 -1） | （未写处置） |
| 124 | nit | DISCOVER | numerics/tanh.mbt 第 2 行 docstring 里有一个字面 `\n` 文本残留 | （未写处置） |
| 125 | nit | RED | 对照用例第一次自己也红：断言写成 `== 0.1` 这个字面量，而 `from_data` 存的是它的 f32 邻居 | （未写处置） |
| 126 | nit | RETRO | 台账把「arange 的 NaN 步长 → 死循环」写成了事实，实测是静默返回空张量：先事实后动作 | （未写处置） |
| 127 | nit | VERIFY | moon info 的生成头注释措辞随工具版本变成「// Generated file」，13 个包的 .mbti 一起翻转 | （未写处置） |
| 128 | nit | RELEASE | 同一个 eps 判据下三条消息文案三种措辞（non-negative / must not be negative），本轮统一 | （未写处置） |
| 129 | nit | RELEASE | `--record` 会重建 `cross_backend_items` 但不报告清单本身的增减，重录时某项目跨过 0.5 ms 就悄悄进出判定域 | （未写处置） |
| 130 | nit | VERIFY | `check_release_ready.mjs --version` 在喂错版本时的行为未验证：临时脚本里写死的 `0.1.242` 也打印过 `"ok": true` | （未写处置） |
| 131 | nit | VERIFY | 其余门禁脚本是否也静默忽略未知参数，未逐个核验 | （未写处置） |
| 132 | nit | VERIFY | 仍有五个脚本未接严格 argv：check_coverage / check_perf_commit / check_bench / check_convbench / check_readme_sync | （未写处置） |
| 133 | nit | VERIFY | 仍有四个脚本未接严格 argv：check_perf_commit / check_bench / check_convbench / check_readme_sync | （未写处置） |
| 134 | nit | VERIFY | 仍有三个脚本未接严格 argv：check_bench / check_convbench / check_readme_sync | （未写处置） |
| 135 | nit | VERIFY | 仅剩两个脚本未接严格 argv：check_bench / check_convbench | （未写处置） |
| 136 | nit | VERIFY | 只剩 check_convbench.mjs 未接严格 argv（两个位置参数） | （未写处置） |
| 137 | nit | RETRO | moon coverage report 的默认产物 bisect.coverage 被 git 跟踪，每次跑覆盖率都脏工作区，本轮靠 git checkout 事后补救 | bisect.coverage 加进 .gitignore 并 git rm --cached（moon coverage report 的默认 -f bisect 输出 68 KiB 本机数据）；它与同族的 bench-*.txt / c |

### 已关闭明细

#### ISS-issuesjsonl-7f9ab0e7 [blocker] DISCOVER（closed）

softmax/log_softmax 在零宽维度上整数除零，进程崩溃（0xc0000094）

- 处置: （未写处置）

#### ISS-issuesjsonl-14408645 [blocker] DISCOVER(round2)（closed）

广播把 0 与 1 合成 1，空张量被放大成非空后越界，PanicError 整进程崩

- 处置: （未写处置）

#### ISS-issuesjsonl-cd982e98 [blocker] RELEASE（closed）

本机 SkillHub 凭据被清空（`~/.skillhub/credentials.json` 的 orgs 为空），1.4.31 无法发布

- 处置: 判据过窄，改为按回执判定：orgs 为空只说明该国文件里没有组织级条目，不等于不能上传——本机回执 history 有 11 条成功记录（1.4.32→1.8.0，versionId 648951→649197 递增、zipBytes/uploadedAt 齐全），S112 本轮 sync_publish 亦报 already-published-pending-review + content_matches_receipt:true + doctor:pass。规则已写进 SKILL 0.1 第 2 条：发布能力以「回执里有无该版本成功上传记录」为准，up-to-date 必须带内容指纹比对，无回执则降级为 up-to-date-unverified

#### ISS-issuesjsonl-49fc2ae5 [major] DISCOVER（closed）

cross_entropy / nll_loss 在空批次上返回 NaN，nll_loss 还不校验 target 长度

- 处置: （未写处置）

#### ISS-issuesjsonl-ac4162c8 [major] DISCOVER（closed）

docs/limits.md 未记录空维归一化、非有限输入归一化、损失空集三种边界

- 处置: （未写处置）

#### ISS-issuesjsonl-d1ec0f9e [major] DISCOVER(round2)（closed）

layer_norm 在空批次 [0,D] 上崩：逐行减均值是 [N,D]-[N,1] 广播，N=0 命中同一条 0×1 缺陷

- 处置: （未写处置）

#### ISS-issuesjsonl-b316f56e [major] DISCOVER(round2)（closed）

einsum 用 0 当「标签不存在」哨兵，与「尺寸为 0 的标签」混淆，误报 output label 不在操作数里

- 处置: （未写处置）

#### ISS-issuesjsonl-0d74ee9c [major] DISCOVER（closed）

max_pool2d 用 -1.0e308 当窗口最大值的初值，全 NaN 窗口被夹成 -inf，且 arg 恒指 0 让梯度落到非最大值元素

- 处置: （未写处置）

#### ISS-issuesjsonl-0c837a63 [major] DISCOVER（closed）

Tensor::max_value/min_value 与 argmax/row_argmax 对 NaN 是顺序相关的：同一个多重集换个顺序得到不同结果

- 处置: （未写处置）

#### ISS-issuesjsonl-2d58086f [major] VERIFY（closed）

把 NaN 判定直接写进池化内层循环会触发 PC-3 性能承诺门：native/max_pool2d 1.45x > 1.35x

- 处置: （未写处置）

#### ISS-issuesjsonl-ea00bf6b [major] DISCOVER（closed）

sqrt 对负输入返回 0：sqrt(-1) = 0、sqrt(-4) = 0，应有 NaN

- 处置: （未写处置）

#### ISS-issuesjsonl-f11c0281 [major] DISCOVER（closed）

relu(NaN) = 0，与 S62 定下的 NaN 传播口径相反

- 处置: （未写处置）

#### ISS-issuesjsonl-26ac0992 [major] DISCOVER（closed）

embedding_gather 用 to_int 兜底索引：3.5 读第 3 行、NaN 读第 0 行

- 处置: （未写处置）

#### ISS-issuesjsonl-2eb52598 [major] DISCOVER（closed）

serialize 写得出、deserialize 读不回：非有限值被当成「不是数字」

- 处置: （未写处置）

#### ISS-issuesjsonl-837c4ad2 [major] DISCOVER（closed）

checksum 对非有限张量被静默重算，等于不校验

- 处置: （未写处置）

#### ISS-issuesjsonl-9c01b1c9 [major] DISCOVER（closed）

F16/BF16 的 cast_value 把 ±inf 变成 NaN

- 处置: （未写处置）

#### ISS-issuesjsonl-6695d0f9 [major] DISCOVER（closed）

优化器动量缓冲读端只认 Number，跑飞后的状态无法 resume

- 处置: （未写处置）

#### ISS-issuesjsonl-80064d8a [major] DISCOVER（closed）

allclose / Tolerance::allows 对无穷同时反答：相等的判不等，异号的判相等

- 处置: （未写处置）

#### ISS-issuesjsonl-04d3d782 [major] DISCOVER（closed）

空批次的注意力用 PanicError 结束进程（heads[0] 读空数组）

- 处置: （未写处置）

#### ISS-issuesjsonl-45ec3b17 [major] DISCOVER（closed）

uniform 的非法采样区间用 PanicError 结束进程（low > high / 非有限 / low == high）

- 处置: （未写处置）

#### ISS-issuesjsonl-56b27d92 [major] DISCOVER（closed）

负轴在图上被解析、在 eager 被拒绝：Transpose(d0=-1) 声明得通、执行抛 InvalidArgument

- 处置: （未写处置）

#### ISS-issuesjsonl-0e833757 [major] GREEN（closed）

numel 在 Int32 里连乘回绕：形状说四十亿元素、缓冲区为空，且 from_data 的长度校验用同一个回绕值抵消

- 处置: （未写处置）

#### ISS-issuesjsonl-a55544f2 [major] GREEN（closed）

广播结果的元素数从不检查（broadcast_shape 只合并轴不乘），图上声明处也不检查

- 处置: （未写处置）

#### ISS-issuesjsonl-155b812c [major] GREEN（closed）

cat 在首块轴 0 为空时把之后所有块偏量算成 0：静默错值，形状正确

- 处置: （未写处置）

#### ISS-issuesjsonl-0871292e [major] GREEN（closed）

cat 的 rank-0 输入读越界（PanicError，进程级退出 0xc0000409）

- 处置: （未写处置）

#### ISS-issuesjsonl-4f07cb24 [major] GREEN（closed）

cat 不校验 dtype/device，且绕开 tracked_output：静默截断 + 静默断开自动微分

- 处置: （未写处置）

#### ISS-issuesjsonl-2fb766fa [major] GREEN（closed）

Tensor::copy 保留 requires_grad 却不挂闭包：副本是个「声称要梯度的叶子」

- 处置: （未写处置）

#### ISS-issuesjsonl-17d75ecb [major] GREEN（closed）

argmax 用输入的 dtype 存下标：bool 折成 1、f16 超 2048 只能存偶数且会越过上界

- 处置: （未写处置）

#### ISS-issuesjsonl-102b1e1f [major] GREEN（closed）

load_parameters 校验了形状，却把载荷里的 Double 直接写进活参数的 data：f16 参数能装下 f32 才表示得出的值

- 处置: （未写处置）

#### ISS-issuesjsonl-bd319cc0 [major] VERIFY（closed）

性能门禁的噪声大于预算：固定 5 次迭代取均值 + 比值取最小-of-N + 固定 1.35x，三处让判定不可复现

- 处置: （未写处置）

#### ISS-issuesjsonl-2dd78cb5 [major] GREEN（closed）

梯度裁剪在它唯一该起作用的地方失灵：inf 梯度被 max_norm/(inf+1e-6)=0 缩放成 NaN，同一张量里有限的元素也被抹成 0，per_param 还记账成 max_norm 谎报已裁

- 处置: （未写处置）

#### ISS-issuesjsonl-6db98eb8 [major] GREEN（closed）

四个训练驱动把裁剪算出的范数丢掉（ignore(clip_grad_norm(...))），非有限梯度照样落地；fit 系列更在 History::append 处才死

- 处置: （未写处置）

#### ISS-issuesjsonl-d1222621 [major] GREEN（closed）

`ZeroGrads` 走的是「清空」而不是「清零」：动量不衰减、weight decay 不生效、Adam 矩冻结而 t 白走一步

- 处置: （未写处置）

#### ISS-issuesjsonl-32dca6f8 [major] DISCOVER/RED/GREEN（closed）

三个调度器的 min_lr 地板只查越界：NaN 两侧比较皆假，CosineAnnealingLR / WarmupCosineLR / ReduceLROnPlateau 全放行

- 处置: （未写处置）

#### ISS-issuesjsonl-d5ca40cc [major] DISCOVER/RED/GREEN（closed）

两个 BCE 的 target 门只查越界：NaN 标签被两侧比较同时放过，整个 batch 的 loss 变 NaN 而梯度只坏一项

- 处置: （未写处置）

#### ISS-issuesjsonl-716db3a2 [major] DISCOVER（closed）

PC-2 的判定域由本次测量自己决定：每次判定都按「本轮 native 中位数 ≥ 0.5 ms」筛参与项，同机复跑贴边项抖动就改参与项数，承诺表写死的项数随之失效

- 处置: （未写处置）

#### ISS-issuesjsonl-81183b3f [major] DISCOVER（closed）

判定域搬进基线后，写它的那一步仍在按本次测量重新投票：`--record` 重录即重算 `cross_backend_items`，0.1.242 固化的 15 项一次重录就静默变成 14 项

- 处置: （未写处置）

#### ISS-issuesjsonl-efced9bd [major] VERIFY（closed）

反向错误门只认第一个 `\{` 之前的静态前缀，短于 12 字符就整条丢弃且不留痕迹：全仓 948 条 raise 消息有 193 条在检查范围外（两成）

- 处置: （未写处置）

#### ISS-issuesjsonl-23009884 [major] VERIFY（closed）

发布门不认识命令行参数就当没写过：`--tag` 拼错（`--tga`/`--tags`）会让 G4 里唯一核对 tag 与版本的检查整段消失，报告仍是 "ok": true

- 处置: （未写处置）

#### ISS-issuesjsonl-6594f7ed [major] VERIFY（closed）

其余五个文档门对拼错的参数一句不吭：`--tgas` 喂给 check_errors / check_scope / check_limits / check_formal / check_quickstart 全部 rc=0

- 处置: （未写处置）

#### ISS-issuesjsonl-4d458279 [major] VERIFY（closed）

覆盖率门的三条命令行都被吞掉了：`--minlib=99` / `--min-lib 99` / 多余位置参数一律静默退回默认 80，`--min-lib=abc` 更让 `ok:false` 配上 0 退出码

- 处置: （未写处置）

#### ISS-issuesjsonl-87025486 [major] VERIFY（closed）

`--record=x` 把「重录基线」静默变成一次「判定并绿」：基线一个字节没变，报告 `ok:true`

- 处置: （未写处置）

#### ISS-issuesjsonl-810d6b0d [major] RED（closed）

self-test 的子进程断言未防递归，`--self-test` 无限 spawn 把执行环境拖到离线

- 处置: （未写处置）

#### ISS-issuesjsonl-67645789 [major] VERIFY（closed）

`--fix` 拼错让「修」变成「查」，而「查」也返回 `ok:true` 且没有 `fixed` 字段；这个门还是九门里唯一没有 self-test 的

- 处置: （未写处置）

#### ISS-issuesjsonl-27f52446 [major] VERIFY（closed）

不传文件时 bench 门拿上一次的 bench-wasm.txt 判绿：这一次没跑，被读成这一次通过了

- 处置: （未写处置）

#### ISS-issuesjsonl-d5604b07 [major] VERIFY（closed）

`--min-metric=20`（少一个 s）与 `--min-metrics 20`（空格）都静默退回 15：门槛降了 5，少 5 条度量也绿

- 处置: （未写处置）

#### ISS-issuesjsonl-9f0fa053 [major] VERIFY（closed）

`--summary=out/a=b.md` 让表写到了 `out/a`：一个 `=` 把输出换了位置，报告照绿

- 处置: （未写处置）

#### ISS-issuesjsonl-a9146d38 [major] VERIFY（closed）

check_convbench 读不到文件时甩 Node 堆栈：门崩溃了，convbench-gate@1 报告一次都没打印

- 处置: （未写处置）

#### ISS-issuesjsonl-2569210a [major] VERIFY（closed）

`filter(!a.startsWith('--'))` 吞掉一切未知开关（`--tgas` rc=0），`--help` 被误诊为「缺两份输入」；判词形状随参数个数变化

- 处置: （未写处置）

#### ISS-issuesjsonl-2227f76c [major] RETRO（closed）

自我迭代的 baseline 自带 3 个 fail：S103 留下的「经验库.md」改动让 ISO-001 恒红，收敛判据退化成「自己对自己」

- 处置: 原诊断被证伪：references/经验库.md 早在 _tree_hashes 里被显式排除，converged 判据并不是根因。真因是 ISO-001 用全量 sha256 把并发会话的 version 行/变更记录追加判成污染——S107 已改为 _tree_bytes + _iso_diff 最小豁免，八例定点验证 8/8，变异复红 7/8。

#### ISS-issuesjsonl-35367adc [major] VERIFY（closed）

十一道门里只有 check_release_ready 自己抄了一份 argv，且它的错误文本自打自

- 处置: （未写处置）

#### ISS-issuesjsonl-b9df5582 [major] VERIFY（closed）

`--tag v0.1.999 --self-test` 把 tag 静默丢掉：rc=0，那个 tag 一个字都没被检查

- 处置: （未写处置）

#### ISS-issuesjsonl-c4c811a0 [major] VERIFY（closed）

唯一不可 import 的门：顶层 await main() + 函数内 process.exit，import 就等于跑一次发布检查

- 处置: （未写处置）

#### ISS-issuesjsonl-9345b3eb [major] VERIFY（closed）

没有任何一道门在检查「门自己还在不在」：新增或漏写一道门，文档会静静地变成假话

- 处置: （未写处置）

#### ISS-issuesjsonl-572025bb [major] VERIFY（closed）

三道门在 CI 里从不跑 --self-test：readme_sync / coverage / convbench 只判定不自证

- 处置: （未写处置）

#### ISS-issuesjsonl-165796f7 [major] VERIFY（closed）

门清单自证只核了三道证据（磁盘 / argv / 文档），对「CI 里跑没跑」完全无感

- 处置: （未写处置）

#### ISS-issuesjsonl-bf9019bb [major] VERIFY（closed）

LIC-001 要求「zip 内有 LICENSE」，而 SkillHub 打包白名单拒收无扩展名文件——门禁要求的产物被平台判非法

- 处置: （未写处置）

#### ISS-issuesjsonl-5f70c14e [major] VERIFY（closed）

ISO-001 用全量 sha256 判隔离，把并发会话的合法版本递增判成「用例污染本体」，连带 blocking 恒红两轮

- 处置: （未写处置）

#### ISS-issuesjsonl-1ad903cf [major] VERIFY（closed）

门禁清单的四道证据全是字符串匹配，一道门自检彻底坏掉时清单照样报全绿

- 处置: （未写处置）

#### ISS-issuesjsonl-9f0a097d [major] VERIFY（closed）

release_ready 的第五道证据只看退出码：自检空转成 exit(0) 仍判全绿

- 处置: inspectGates 新增 exitOnlySelfTest：rc=0 但 stdout 不是带 schema 的 JSON 即判红；selfProves() 只认 JSON + schema + ok!=false。钉住用例：self-test 的 beatMute（注入 scope 回 {status:0,stdout:\x27\x27} 必须被点名）与 noFalseAlarm（全合法 JSON 不得误报）。实测空转 scope -> ok:false、exitOnlySelfTest:[\x27check_scope.mjs\x27]、rc=1；还原 -> 六项全空、ok:true、rc=0。

#### ISS-issuesjsonl-cd3f2f3f [major] SYNC（closed）

sync_publish --mode auto 把「版本号相等」当成「内容相同」：本机凭据与回执全空仍报 up-to-date

- 处置: sync_publish.py 的 auto 分支 local==remote 不再直接报 up-to-date：先取本机回执并核内容指纹——指纹一致才 up-to-date，指纹不一致报 same-version-different-content，无回执/旧格式报 up-to-date-unverified（附 note 说明「这个号发过」不等于「发的是这一份」）。回归证据：改完脚本自身后复跑，输出 content_matches_receipt:false + same-version-different-content，证明指纹真的在比

#### ISS-issuesjsonl-0d7fd1a4 [major] VERIFY（closed）

门禁清单只扫 check_*.mjs：bump_version 的自检可从 CI 静默删除，且 missingSelfTest 判据查错字符串

- 处置: 新增 TOOL_SELF_TESTS 与 inspectToolCoverage()，对 bump_version.mjs 用与门完全相同的三条静态判据，结果进 gates.tools；--verify-gates 时工具也真跑 selfProves()。同时把 missingSelfTest 判据从 self-test 改为 --self-test（门与工具同一口径）。钉住用例：toolDropCaught / toolCleanOk / toolNoSelfTestCaught 三条；实测删 CI 行 -> rc=1、工具自检空转 -> rc=1、还原 -> 门 11 + 工具 1 全空 rc=0。

#### ISS-issuesjsonl-86b964fd [major] VERIFY（closed）

门禁清单把自己豁免出 --verify-gates：递归理由不成立，导致检查者本人无人检查

- 处置: 去掉自身豁免：清单自己进 runOne() 并写 gates.selfChecked；递归护栏改为 spawn 带 CSIV_GATE_CHILD=1、子进程遇自己记 selfSkippedRecursion 并 push problem（rc=1，不是后门）；护栏只对默认 runner 生效，注入 runner 不跳过，否则 self-test 的「自己必须被检查」断言永假。门禁侧新增 selfNowChecked/selfBeatOk 两条自检断言，并把「SELF_TEST ok 改 false 必被判红」做成回归用例。

#### ISS-issuesjsonl-03aab37d [major] VERIFY（closed）

本地镜像门禁是一张更短的清单：quality_gate.ps1 自称 CI 镜像却只跑 6/11 门、从不跑 --verify-gates、全仓零引用

- 处置: 新增第十二道门 check_local_mirror.mjs：R1 镜像门∪显式 $skip 表必须等于磁盘 check_*.mjs（多一个少一个都红）、R2 $skip 每项必须带非空理由、R3 镜像必须跑 --verify-gates、R4 出现 --min/--min-lib 必须与 CI 同值、R5 docs/ci.md 必须提到该脚本。同步把 quality_gate.ps1 补到 8 门 + --verify-gates + $skip 三条带理由；release_ready 的长度断言 >= 11 改 >= 12 并注明故意写死。回归用例：自检 local-mirror-selftest@1 七条断言（cleanOk/dropCaught/ghostCaught/verifyCaught/reasonCaught/looserCaught/docsCaught）+ argv 探针；另有五个真实变异（漏门/$skip 少一行/阈值放水/去自检/去 verify）全部抓红

#### ISS-issuesjsonl-f2f500af [minor] DISCOVER（closed）

docs/errors.md 的校验是单向的：源码新增报错不会让门禁变红

- 处置: （未写处置）

#### ISS-issuesjsonl-b7f8ed12 [minor] VERIFY（closed）

反向门禁首版正则只认 raise @core.X(，core/ 内部不带限定的 raise 漏检（负例 rc 仍为 0）

- 处置: （未写处置）

#### ISS-issuesjsonl-eaefdd26 [minor] VERIFY（closed）

覆盖率报告在源码行数变化后会报 counter length mismatch，必须先 moon clean

- 处置: （未写处置）

#### ISS-issuesjsonl-1a42d753 [minor] SPECIFY（closed）

select/masked_fill 要求掩码与数据同 dtype，BOOL 掩码被拒，但这一边界此前没有任何文档或测试

- 处置: （未写处置）

#### ISS-issuesjsonl-47f5ddca [minor] RETRO（closed）

事后复盘.py 不读 issues.jsonl 的 status 字段：已关闭的历史问题仍被计入「阻断自我迭代」

- 处置: （未写处置）

#### ISS-issuesjsonl-7efe7834 [minor] VERIFY（closed）

新增 raise 文案未进 docs/errors.md，errors-gate@2 反向门先红

- 处置: （未写处置）

#### ISS-issuesjsonl-c83785f3 [minor] VERIFY（closed）

PC-3 在本机连续复跑时抖动：每次跑出不同的 1.4–1.8x 违约项，且包含 exp/log/randn/图编译等本轮未改动路径

- 处置: （未写处置）

#### ISS-issuesjsonl-25762f1e [minor] VERIFY（closed）

uniform 是唯一不带 device~ 的构造器（rand / randn / zeros / full 都带）

- 处置: （未写处置）

#### ISS-issuesjsonl-08473b8d [minor] DISCOVER（closed）

「已由测试与文档钉住」被当成「有意设计」的口径过宽：S70 的 copy 就是被钉住的错误语义

- 处置: （未写处置）

#### ISS-issuesjsonl-d93ee317 [minor] VERIFY（closed）

性能门禁在本机已到「同一份代码一会儿红一会儿绿」的程度：五次复跑两档全绿只有一次

- 处置: （未写处置）

#### ISS-issuesjsonl-38627649 [minor] DISCOVER（closed）

numerics 的精度 docstring 是「~」口径，实测略超（approx_exp 1.58e-7 vs 声称 ~1.2e-7；fast_tanh 6.04e-8 vs ~5e-8）

- 处置: （未写处置）

#### ISS-issuesjsonl-7f43a003 [minor] RETRO（closed）

四个训练驱动入口用 ignore(clip_grad_norm(...)) 丢弃返回的范数，修复后爆炸批次会让权重变 ±inf（此前是 NaN），无人按范数决定丢步

- 处置: （未写处置）

#### ISS-issuesjsonl-5c838fd8 [minor] GREEN（closed）

batches 在两个 epoch 驱动里报批数、在两个 accum 驱动里报步数，docstring 却统一写「optimizer steps taken」

- 处置: （未写处置）

#### ISS-issuesjsonl-c5faa894 [minor] GREEN（closed）

ZeroGrads 在有动量或 Adam 状态时的实际位移只有文档说明，没有测试钉住

- 处置: （未写处置）

#### ISS-issuesjsonl-88faac20 [minor] GREEN（closed）

文档把一个没实现的行为当成事实写了一版：`ZeroGrads` 的「动量照常衰减」在 0.1.223 里不成立，还进了 limits/usage/acceptance 三处

- 处置: （未写处置）

#### ISS-issuesjsonl-0c0e4a46 [minor] DISCOVER（closed）

三条精度声明两条偏乐观、一条把同伴说好了两个数量级；旁边的测试只检到 1e-6、网格步长 0.23

- 处置: （未写处置）

#### ISS-issuesjsonl-37f99665 [minor] DISCOVER（closed）

BatchNorm2d 把有偏方差折进 running_var：eval 态激活被放大 sqrt(count/(count-1))，count=2 时 41%

- 处置: （未写处置）

#### ISS-issuesjsonl-fdd29548 [minor] GREEN（closed）

3 份测试把旧的有偏口径钉在断言里（5.25 / 2.5 / 3.25 / (2/3)^0.5），修实现时必须逐条改到无偏值

- 处置: （未写处置）

#### ISS-issuesjsonl-744ae39e [minor] DISCOVER（closed）

快照回写按 numel 校验，而两处 docstring 写的是形状：[2,3] 的快照能写进 [3,2] 的参数

- 处置: （未写处置）

#### ISS-issuesjsonl-8cee1ae1 [minor] GREEN（closed）

改口径时一条既有断言跟着红：sprint-46 的 anchor 拒绝消息钉的是“covers 4 values but the model has 6”

- 处置: （未写处置）

#### ISS-issuesjsonl-f3e9b08e [minor] DISCOVER（closed）

cross_entropy / nll_loss 对截断后的整数做范围检查：1.5 成第 1 类、-0.5 与 NaN 成第 0 类且不报错

- 处置: （未写处置）

#### ISS-issuesjsonl-15e0c0e4 [minor] VERIFY（closed）

新增 raise 消息没写进 docs/errors.md，errors 门（errors-gate@2）第一次 rc=1

- 处置: （未写处置）

#### ISS-issuesjsonl-cd692d76 [minor] GREEN（closed）

整性检查先于范围检查，两条新用例的期望句子要跟着改（-0.5 报 "is not an integer" 而非 "outside"）

- 处置: （未写处置）

#### ISS-issuesjsonl-ab55b8e4 [minor] DISCOVER（closed）

train 侧读标签仍是 to_int 直读：targets_i32 / accuracy / top_k_accuracy 与损失的口径不一致

- 处置: （未写处置）

#### ISS-issuesjsonl-b5570d01 [minor] VERIFY（closed）

check_errors 看不见以插值开头的错误消息（`"\\{what} target class …"` 的静态前缀长度为 0）

- 处置: （未写处置）

#### ISS-issuesjsonl-484ac588 [minor] GREEN（closed）

空批把 0.0/0.0 = NaN 折进 running_mean，running_var 却一点没动（S77 count == 1 的上一格）

- 处置: （未写处置）

#### ISS-issuesjsonl-ef780339 [minor] DISCOVER（closed）

update_running 是 pub，单独调用时传 rank < 4 的张量仍会越界读 shape[3]

- 处置: （未写处置）

#### ISS-issuesjsonl-1c8560e9 [minor] GREEN（closed）

BatchNorm2d::new 的两个超参没有值域：momentum 越界即外推发散、eps 为负让根号变虚数

- 处置: （未写处置）

#### ISS-issuesjsonl-baaff3a1 [minor] RELEASE（closed）

eps 的值域只剩 ops 层入口没查：LayerNorm / GroupNorm 已于 0.1.234 收口

- 处置: （未写处置）

#### ISS-issuesjsonl-d85f6c5b [minor] DISCOVER（closed）

SGD / RMSprop 的 momentum 校验写成 `m < 0.0 || m >= 1.0`，NaN 两侧比较都为假 → 被放过（0.1.232 已修）

- 处置: （未写处置）

#### ISS-issuesjsonl-b2171c84 [minor] GREEN（closed）

优化器包的 12 处区间判断都是「越界才报错」，NaN 与任何数比较都为假 → 一路放行

- 处置: （未写处置）

#### ISS-issuesjsonl-dd2851d4 [minor] GREEN（closed）

「越界才报错」在 optim 之包外还剩六处：dropout、调度器 base/gamma、plateau、groups、arange.step、early_stop

- 处置: （未写处置）

#### ISS-issuesjsonl-752c22ba [minor] GREEN（closed）

两个归一化层的 eps 完全没有值域，LayerNorm 的 normalized_shape 也没有下限

- 处置: （未写处置）

#### ISS-issuesjsonl-697f8ecb [minor] RELEASE（closed）

eps = +inf 在两个归一化层里静默返回全 0，而门禁只挡了负值与 NaN

- 处置: （未写处置）

#### ISS-issuesjsonl-a56d7787 [minor] DISCOVER（closed）

BatchNorm2d::apply 的 eval 分支不查秩：rank-2 [2,2] 被广播成 [1,2,2,2] 的 8 元素输出，形状翻倍却不报错

- 处置: （未写处置）

#### ISS-issuesjsonl-3fa42e90 [minor] DISCOVER（closed）

train.save 的 lr 不查非有限：写出 "lr":"NaN" / "Infinity" 的检查点，peek 自己读不回来

- 处置: （未写处置）

#### ISS-issuesjsonl-23b3c1e4 [minor] RETRO（closed）

docs/architecture.md 的 nn 段落错落在 train 行：S88/S89 追加的 4 项说明写进了错误的包

- 处置: （未写处置）

#### ISS-issuesjsonl-52fe70d9 [minor] RETRO（closed）

Skill 1.4.5 的 scripts/事后复盘.py 不读 status：把 issues.jsonl 全部历史行都算成未关闭，blocking 被历史 blocker 置真

- 处置: （未写处置）

#### ISS-issuesjsonl-d0cefa59 [minor] DISCOVER（closed）

docs/ci.md 把 PC-2 的阈值写成「wasm 相对 native 劣化 > 4×」，门禁实际读基线里的 5.0×，照文档核验会算错

- 处置: （未写处置）

#### ISS-issuesjsonl-7e3d9959 [minor] GREEN（closed）

跨后端门限 0.5 ms 在 `--record` 的 filter 与基线字段 `cross_backend_min_native_ms` 各写一次，改一处就分裂成两套口径

- 处置: （未写处置）

#### ISS-issuesjsonl-c7bce8de [minor] DISCOVER（closed）

PC-3 的基线记了机器身份（env.cpu / cores），判定时却从不比对：reference 档换台机器跑，CPU 差异会被整片判成回归，报告里一行字都没有

- 处置: （未写处置）

#### ISS-issuesjsonl-6fbd68b1 [minor] INIT（closed）

0.1 同步门报 `status=failed`：本地 Skill 1.4.10 高于远端 1.4.9，但 `skillhub publish` 因未登录被拒

- 处置: （未写处置）

#### ISS-issuesjsonl-9f2b6221 [minor] INIT（closed）

发布卡点的根因不是缺 key：PATH 上的 `skillhub` 是第三个项目（v1k22/skillhub-registry 0.1.0），只有 info/list/pull/search/show/validate，没有 login/publish

- 处置: （未写处置）

#### ISS-issuesjsonl-51086ab6 [minor] VERIFY（closed）

S80 记的「check_errors 看不见以插值开头的错误消息」本轮关闭：真正的口径是「前缀太短」，比原记录严重（71→193 条，取决于扫描口径）

- 处置: （未写处置）

#### ISS-issuesjsonl-8200b6d2 [minor] VERIFY（closed）

docs/ci.md 的脚本表只列了 4 道门，漏掉 7 道

- 处置: （未写处置）

#### ISS-issuesjsonl-454c891b [minor] RELEASE（closed）

变更记录 1.4.30 节正文被占位符顶掉，留下 `PLACEHOLDER_NOT_USED，` 半句

- 处置: （未写处置）

#### ISS-issuesjsonl-f8f43071 [minor] RELEASE（closed）

bump_version.mjs 只搬两处版本引用，torch.mbt 的 VERSION 常量与 docs/usage.md 的版本标注每次都要手工补

- 处置: TARGETS 扩到四处（moon.mod / README.mbt.md / torch.mbt 的 pub const VERSION / docs/usage.md）并各带 current() 提取器，三分 changed / aligned / unmoved；unmoved 非空 exit 1；pending 点名 moon info。钉住用例：bump_version.mjs --self-test 的 allFour、verOk、usageOk、unmovedCaught、alignedKept 五项；实测旧版 changed 两项 rc=0、新版 changed 三项 + pending、四处读回均 0.1.258。

#### ISS-issuesjsonl-3d80240a [minor] RELEASE（closed）

bump_version.mjs 只搬两处版本引用就报成功（rc=0），torch.mbt 与 docs/usage.md 仍停在旧版本

- 处置: TARGETS 扩到四处（moon.mod / README.mbt.md / torch.mbt 的 pub const VERSION / docs/usage.md）并各带 current() 提取器，三分 changed / aligned / unmoved；unmoved 非空 exit 1；pending 点名 moon info。钉住用例：bump_version.mjs --self-test 的 allFour、verOk、usageOk、unmovedCaught、alignedKept 五项；实测旧版 changed 两项 rc=0、新版 changed 三项 + pending、四处读回均 0.1.258。

#### ISS-issuesjsonl-47c8ded6 [minor] RETRO（closed）

台账脚本在 Windows 上 write_text 默认按 os.linesep 翻译：关一条问题把整本 issues.jsonl 从 LF 改成 CRLF

- 处置: 关闭问题.py 1 处 + 事后复盘.py 4 处 write_text 全部加 newline="\n"；复跑事后复盘验证 复盘报告.md / 复盘报告-S112.md / issues.json / state.json / issues.jsonl 均保持 LF（回归证据：字节数 167975 与 LF 判定）

#### ISS-issuesjsonl-9ea435f4 [minor] VERIFY（closed）

CI 对 quality_gate.ps1 的唯一引用是一句注释：剥掉注释后真调用为 0，这面自称 CI 镜像的镜子 CI 从来没跑过

- 处置: R6 判据：stripYamlComments() 剥掉 YAML 注释后在 ci.yml 里找 quality_gate.ps1，找不到即 ok=false；ci.yml 新增 local-mirror job 真跑 -QualityOnly。钉住用的回归：local-mirror-selftest@2 的 ciCallOk（剥注释后能发现真调用）与 commentOnlyCaught（只有注释必须红）、以及真实仓库 RED 时唯一红项是 ciRunsMirror

#### ISS-issuesjsonl-bd2f7533 [minor] VERIFY（closed）

发布门不认工作区：核完版本号/tag 名/文档版本三个字符串就绿，脏工作区下 --tag 仍 ok:true——而 moon publish 打的是磁盘文件、tag 指 commit

- 处置: 新增 inspectVcs() 纯函数 + readVcs(tag)：带 --tag 时要求 git status --porcelain -uno 为空、tag 存在且 merge-base --is-ancestor tag HEAD 成立；CI 与本地镜像的 --verify-gates 不带 tag 故不判（工作区有构建产物是正常的）。钉住用的回归：release-ready-selftest@2 的 vcs 六条断言（cleanOk / dirtyCaught / noTagCaught / otherCommitCaught / wiredDirtyCaught / wiredCleanQuiet），另加一次真实双向验证：脏工作区 rc=1 点名「moon publish 发的是磁盘上的代码，tag 指的是 commit」，干净 + tag 指在 HEAD 时 ok:true、rc=0

#### ISS-issuesjsonl-e6ae94d6 [minor] VERIFY（closed）

发布链路是一张更短的清单：release.yml 是唯一会 moon publish 的工作流，却只跑 1 道门、不跑 --verify-gates，12 道门里另外 11 道的自检在发布链路上一次都没跑

- 处置: check_local_mirror.mjs 新增 R7 publishersWithoutVerifyGates()：扫 .github/workflows 下所有 yml，剥注释后含 moon publish 的必须含 --verify-gates，违者进 publishLackVerifyGates 并判红；release.yml 的 Release metadata 步骤加 --verify-gates，并补 Public interface drift（moon info + git diff --exit-code --ignore-cr-at-eol）. 钉住用的回归：local-mirror-selftest@3 的 publishCaught（缺 verify-gates 必须点名 release.yml）/ publishClean（合规样本不许报）/ nonPublisherIgnored（moon publish 只在注释里不算会发布）

#### ISS-issuesjsonl-50b1c38a [minor] VERIFY（closed）

发布证据是兜出来的：release.yml 三条证据命令（bench x2 + memcheck）全带 || true，失败也绿，报错文本被当成证据挂上 GitHub Release；且从无 test -s 断言

- 处置: check_local_mirror.mjs 新增 R8 evidenceNeverFails(workflows)：被 gh release create 归档的文件，其生产行不许带 || true（进 swallowedEvidence），且必须被 test -s 断言过（进 unassertedEvidence），两条都参与 ok 判定。release.yml 去掉三处 || true，新增 Assert evidence is real 步骤（test -s 三次 + 每文件至少 5 行）。钉住用的回归：local-mirror-selftest@4 的 evidenceSwallowCaught（带 || true 必须点名 bench-wasm.txt）/ evidenceClean（合规样本不许报）/ evidenceUnassertedCaught（没断言必须点名）/ nonEvidenceIgnored（重定向但没归档的不算证据，不许报）

#### ISS-issuesjsonl-e924d5dd [minor] VERIFY（closed）

证据断言只核非空与行数下限，不核形貌：五行报错堆栈也能过 Assert evidence is real；新增第十三道门 check_release_evidence 要求标题行与计量单位

- 处置: 新增第十三道门 scripts/check_release_evidence.mjs（release-evidence@1）：E1 按文件名认已登记形貌、没登记直接红；E2 标题行；E3 计量单位（bench 8 行 ms/iter + 1 个 ratio、memcheck 6 个 MiB）；E4 拒绝失败标记；零个文件不算通过。release.yml 的 Assert evidence is real 改为调这道门，quality_gate.ps1 的 skip 表登记它，ci.yml 新增 Release evidence shape 跑自检，check_local_mirror 的 R8b 扩展为接受门断言。钉住用的回归：release-evidence-selftest@1 的 garbageRejected（五行垃圾必须被拒——上一版断言会放行它）/ truncatedRejected / panicRejected / noUnitRejected / unknownRejected，以及 local-mirror-selftest@5 的 evidenceGateAccept 与 evidenceGateMiss

#### ISS-issuesjsonl-1e3bbcff [minor] VERIFY（closed）

--record 不看 profile：在 --profile=ci 档上录基线 rc=0，把「不该比绝对值」的测量写成 reference 判据，且 env.cpu 落成 unknown 使 PC-3 的跨机 skip 失效

- 处置: check_perf_commit.mjs 在 main() 读任何文件之前加早退判据：--record 与 --profile=ci 同时出现即退出 2、error record-not-in-ci，stderr 写明「一份不该比绝对值的测量会被写成要跟谁比的那把尺子」。因为不读文件，这条在 CI 的 quality 作业里也能验证。钉住用的回归：perf-commit-selftest@1 的子进程探针 recordInCi（必须 rc=2 且带 record-not-in-ci）+ 输出字段 recordInCiRejected；反向用例：reference 档 --record 仍 rc=0、items 沿用旧清单 15 项，ci 档判定仍 rc=0 不假红

#### ISS-issuesjsonl-43006786 [minor] VERIFY（closed）

--record 的 env 不真去问机器：不传 --cpu/--cores 时录出 cpu unknown / cores 0 的基线，而同一文件的判定侧 hostFingerprint 早已真问 os.cpus()；unknown 在 describeHostMismatch 里等于「比不出来照判」

- 处置: 修 check_perf_commit 录制侧复用 hostFingerprint 并加 record-needs-cpu 拒绝；新增 7 条自检用例 recordCpuProbed/recordCoresProbed/blankCpuIgnored/blankCoresIgnored/overrideRespected/noCpuBoundary/cpuBoundaryPassed，阈值不变；并把 --record 必须落真型号写成 docs/ci.md 的门禁规则

#### ISS-issuesjsonl-74b1e7fb [nit] TASK（closed）

梯度表对并列（tie）输入做有限差分没有意义，max_pool2d 全相等窗口的差分会误报

- 处置: （未写处置）

#### ISS-issuesjsonl-d0610197 [nit] VERIFY（closed）

docs/limits.md 未记录 F16/BF16 指数范围不钳制

- 处置: （未写处置）

#### ISS-issuesjsonl-79b71d4b [nit] DISCOVER（closed）

负轴在 view 类算子与归约类算子之间口径不一（transpose/unsqueeze 拒绝 -1）

- 处置: （未写处置）

#### ISS-issuesjsonl-2a68cd7f [nit] DISCOVER（closed）

numerics/tanh.mbt 第 2 行 docstring 里有一个字面 `\n` 文本残留

- 处置: （未写处置）

#### ISS-issuesjsonl-392ad0cd [nit] RED（closed）

对照用例第一次自己也红：断言写成 `== 0.1` 这个字面量，而 `from_data` 存的是它的 f32 邻居

- 处置: （未写处置）

#### ISS-issuesjsonl-894744f4 [nit] RETRO（closed）

台账把「arange 的 NaN 步长 → 死循环」写成了事实，实测是静默返回空张量：先事实后动作

- 处置: （未写处置）

#### ISS-issuesjsonl-36b04b91 [nit] VERIFY（closed）

moon info 的生成头注释措辞随工具版本变成「// Generated file」，13 个包的 .mbti 一起翻转

- 处置: （未写处置）

#### ISS-issuesjsonl-84490f75 [nit] RELEASE（closed）

同一个 eps 判据下三条消息文案三种措辞（non-negative / must not be negative），本轮统一

- 处置: （未写处置）

#### ISS-issuesjsonl-a29ff8cc [nit] RELEASE（closed）

`--record` 会重建 `cross_backend_items` 但不报告清单本身的增减，重录时某项目跨过 0.5 ms 就悄悄进出判定域

- 处置: （未写处置）

#### ISS-issuesjsonl-ddb6b0fb [nit] VERIFY（closed）

`check_release_ready.mjs --version` 在喂错版本时的行为未验证：临时脚本里写死的 `0.1.242` 也打印过 `"ok": true`

- 处置: （未写处置）

#### ISS-issuesjsonl-e8fb40a1 [nit] VERIFY（closed）

其余门禁脚本是否也静默忽略未知参数，未逐个核验

- 处置: （未写处置）

#### ISS-issuesjsonl-d40c7a3d [nit] VERIFY（closed）

仍有五个脚本未接严格 argv：check_coverage / check_perf_commit / check_bench / check_convbench / check_readme_sync

- 处置: （未写处置）

#### ISS-issuesjsonl-56fdee34 [nit] VERIFY（closed）

仍有四个脚本未接严格 argv：check_perf_commit / check_bench / check_convbench / check_readme_sync

- 处置: （未写处置）

#### ISS-issuesjsonl-6a9f51c7 [nit] VERIFY（closed）

仍有三个脚本未接严格 argv：check_bench / check_convbench / check_readme_sync

- 处置: （未写处置）

#### ISS-issuesjsonl-fc7194d6 [nit] VERIFY（closed）

仅剩两个脚本未接严格 argv：check_bench / check_convbench

- 处置: （未写处置）

#### ISS-issuesjsonl-734986c5 [nit] VERIFY（closed）

只剩 check_convbench.mjs 未接严格 argv（两个位置参数）

- 处置: （未写处置）

#### ISS-issuesjsonl-33ac1f18 [nit] RETRO（closed）

moon coverage report 的默认产物 bisect.coverage 被 git 跟踪，每次跑覆盖率都脏工作区，本轮靠 git checkout 事后补救

- 处置: bisect.coverage 加进 .gitignore 并 git rm --cached（moon coverage report 的默认 -f bisect 输出 68 KiB 本机数据）；它与同族的 bench-*.txt / convbench-*.txt / coverage-summary.txt 现在同一处置。钉住用的门禁：发布门的 git status --porcelain -uno 判据，被跟踪文件改一行即红（本轮正是靠它发现工作区脏），而 untracked 的报告产物按设计不参与判定
