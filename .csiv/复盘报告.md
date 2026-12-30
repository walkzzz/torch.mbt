# 事后复盘报告 · S268

- 时间: 2026-12-30T01:22:38Z  档位: M  未关问题: 45（已关闭 308，台账共 353）
- 严重度: 阻塞 0 / 重大 0 / 次要 34 / 建议 11
- 是否阻断自我迭代: 否

| # | 严重度 | 阶段 | 归属 | 摘要 |
|---|--------|------|------|------|
| 1 | minor | VERIFY | skill | PC-1 的下界在负载机上假红，两轮各指一项不同的指标 |
| 2 | minor | RETRO | skill | 运行全套测试.py 的通过数不稳定，自我迭代的收敛判据会被它带偏 |
| 3 | minor | RED | skill | 本轮 RED 顺序退化：先落实现分支再写测试，第一次红是测试自己的前提错，靠反向对照才补出真实证据 |
| 4 | minor | DISCOVER | project | 同一批数据的 per-channel 均值/方差被算了两遍：ops.batch_norm 一遍、update_running 又一遍 |
| 5 | minor | RELEASE | project | 公开结构体字段在 PATCH 版本里改名：`BestWeights.sizes` / `ParameterAnchor.sizes` → `shapes` |
| 6 | minor | DISCOVER | project | 「越界才报错」的写法在 optim 之外还有六处：dropout、调度器、plateau、groups、create.step、early_stop |
| 7 | minor | RETRO | project | S84（0.1.233）的「同形态」排查是按写法 grep 的，min_lr 因比较形状不同被漏，说明同族判据的排查口径要写成语义而非文本 |
| 8 | minor | RETRO | skill | 自我迭代.py 的「记录问题」不查重，且条目 ID 用 abs(hash(summary))（每进程随机化），导致 references/经验库.md 每轮重复追加同样 4–6 行 |
| 9 | minor | RETRO | skill | `事后复盘.py` 归档的上一轮报告（`复盘报告-SXX.md`）落地为 CRLF，与仓库 LF 口径不一致，每次提交后都留一条整文件改写的残留 |
| 10 | minor | VERIFY | project | 覆盖率分析混了多个目标/模式的 trace，`moon coverage analyze` 直接报 `conflicting trace metadata` 且 rc=1，没有 Total 行 |
| 11 | minor | RELEASE | project | `docs/errors.md` 在 HEAD 里是混合换行（58 个 CRLF + 21 个 LF），一次 Edit 就把它拉平成单一风格，`git add` 出 22/21 的假改动 |
| 12 | minor | RELEASE | skill | `--auto-bump patch` 在「本地版本 > 远端、但本地号已被并发会话占用」时不升版，直接 same-version-different-content |
| 13 | minor | VERIFY | skill | 记录问题.py 的 --help 把 detail 写成可选文字，源码里它其实是文件路径，路径不存在时静默降级成空串 |
| 14 | minor | release | project | 占号被抢后 CHANGELOG 段号不跟着变：bump 之后才由 release_ready 抓红，只能 amend 提交 |
| 15 | minor | S233 | train/regress_validated.mbt:222 与 train/fit_plateau.mbt:139 | seed = base + index 的 per-epoch 种子派生不可观测: lr=0 与空参数表两条冻结路都被 SGD 构造器封死, 需要零梯度批次设计或跨 target golden loss 向量 |
| 16 | minor | VERIFY | project | check_errors 反向校验的锚点在插值前带 '('，使 docs/errors.md 无法用自然句子登记 |
| 17 | minor | VERIFY | project | bump_version 只改 README.mbt.md，README.md 镜像要另跑 check_readme_sync --fix，否则 CI 首个 job 红 |
| 18 | minor | VERIFY | project | 记录问题.py 以 CRLF 追加 issues.jsonl，与索引的 LF 混行，eol 门在下次提交前变红 |
| 19 | minor | 探查 | project | csiv-runtime 的 gate/health 意图要求七维观测 JSON，本仓台帐不产出该文件，故「能不能发」判不出来 |
| 20 | minor | RELEASE（claim 阶段） | project | claim_version.mjs 在 rebase 冲突进行中仍返回 ok 并改写 docs/release-tags.md，冲突解决后该改动被 checkout 覆盖 |
| 21 | minor | RELEASE（rebase） | project | 冲突解决后 `git rebase --continue` 报「must edit all merge conflicts」：真因是工作区有未暂存改动 + GIT_EDITOR 传 Windows 反斜杠路径被 sh 吞掉 |
| 22 | minor | RELEASE（跨线） | project | 一条线占着 `next` 时另一条线无法推进 `next`，src 线空转约 25 分钟等 perf/gate 发 0.1.416 |
| 23 | minor | RELEASE（门禁） | project | 顶层常量只被 `#cfg(not(target="native"))` 分支使用时，native 构建报 unused_value，`--deny-warn` 当错误；check_deprecated_syntax 门重复报同一处 |
| 24 | minor | RELEASE（定向破坏） | project | 破坏脚本的锚点用 `moon fmt` 之前的文本，M8 首轮 PATCH-MISS（分支被拆成三行） |
| 25 | minor | RELEASE（定向破坏） | project | 默认测试目标是 wasm-gc，只在 native 分支生效的变异在默认目标下不可见（M11 SURVIVED） |
| 26 | minor | RELEASE（台账） | project | 已用表的一行被 PowerShell 反引号吃成三行反向斜杠残骸，`check_release_tags` 一路绿（解析器静默跳过非法行） |
| 27 | minor | TEST（判据强度） | project | `keepdim` 分支首版只断言形状，M11（坐标映射写错）在形状仍对的情况下会存活 |
| 28 | minor | RED | skill | 委托实现的守卫必须按「措辞归属」断言：conv1d 的核长守卫被删后 conv2d 仍会拒（M3） |
| 29 | minor | RED | skill | 同一文件里语义相近的块共享整段代码：group_norm 与 layer_norm 的方差行逐字相同，定向破坏首轮 PATCH-MISS |
| 30 | minor | GREEN | skill | group_norm 的 dGamma 断言首版写成「每通道都是 0」，红的是对的实现：组内和为零 ≠ 每通道为零 |
| 31 | minor | VERIFY | project | `msg_of` 的返回值带错误种类前缀（`e.to_str()` → `InvalidArgument: ...`），本版四条 assert_eq 期望值漏了前缀，白红一轮 |
| 32 | minor | S268 | nn/module.mbt | Module trait 新增 parameter_names 对外部实现者是破坏性变更（MoonBit trait 无默认实现可退） |
| 33 | minor | S268 | nn/checkpoint.mbt | save_state 只存 parameters()：BatchNorm 的 running_mean/running_var 不在状态里，推理前必须另行重建 |
| 34 | minor | S268 | tensor/binary.mbt | 二进制读取逐字节拼 UInt32/UInt64（每值 4/8 次循环），大模型装载的常数开销未做基准 |
| 35 | nit | RETRO | project | formal/MTorch/Clip.lean 的模型只覆盖 clip_grad_value 的值域语义，未覆盖本轮新增的"非有限不缩放"不动点 |
| 36 | nit | INIT | skill | SKILL.md 0.1 写的 `sync_publish.py auto --project-root` 与实际参数不符：脚本只收 `--mode auto` |
| 37 | nit | RETRO | project | ops/loss.mbt 的 class_index 挡住 NaN 靠的是 raw != raw.floor() 的副作用，不是显式意图，改一句 floor 检查就会重新漏 |
| 38 | nit | VERIFY | project | 剩下 29 条纯插值拼接的消息在反向门里检索不到（`\{name}: \{format_ms(s)} ms/iter`、`  a = \{a.describe()}`），现在只报不阻断 |
| 39 | nit | VERIFY | skill | 新写的门禁检查放进主流程后，自测分支被自己挡住：`--self-test` 先被「必须恰好两个位置参数」判死 |
| 40 | nit | release | project | check_errors 的反向判据要求 errors.md 每条消息单独一行：三条挤一行会被当成一条整串去源码里找 |
| 41 | nit | review | ir/prune.mbt:19-127 | ir/prune.mbt 的 prune() 与 dead_node_count() 是两份逐字重复的 DFS（:19-49 与 :95-127），本轮六个 survivor 全部成对出现即由此而来：改动一处必须双写 |
| 42 | nit | design | ir/einsum.mbt:189-212 | ir/einsum.mbt 用 -1 当 dims 的未绑定哨兵，与合法维度 0 只隔一格：>= 0 与 > 0 相差的是一个合法输入，而不是越界。建议把哨兵改成 -2 或拆成 seen: Array[Bool] + dims: Array[Int32] |
| 43 | nit | RELEASE（定向破坏） | project | 等价变异（`sqrt` ↔ `pow(s,0.5)`）应当在日志里写成「等价」，不要与「漏网」混在同一列 |
| 44 | nit | TASK | project | `moon check --deny-warn` 默认目标是 wasm-gc，native-only 分支要再跑一条 `--target native`；本仓没有门禁钉住「两条都跑」 |
| 45 | nit | TASK | skill | 定向破坏脚本的锚点必须按 `moon fmt` 之后的文本取（`ir/exec.mbt` 的 Cumsum/OneHot 两行被 fmt 折成四行），否则首轮 PATCH-MISS |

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

### ISS-issuesjsonl-9a3b7de1 [minor] DISCOVER

「越界才报错」的写法在 optim 之外还有六处：dropout、调度器、plateau、groups、create.step、early_stop

```
`nn/dropout.mbt:14` 的 `p < 0.0 || p >= 1.0`、`optim/scheduler.mbt` 的 `base <= 0.0`（五处）与 `gamma <= 0.0 || gamma > 1.0`（两处）、`optim/plateau.mbt:42/45` 的 `base` 与 `factor`、`optim/groups.mbt:26/40/66` 的 `scale`、`tensor/create.mbt:60` 的 `step <= 0.0`、`train/early_stop.mbt:33` 的 `min_delta < 0.0`——全部是同一形态：`NaN` 两侧比较都为假，一律通过。本轮只做 `optim/` 的三个优化器与裁剪（半径可控），这几处留给下一轮。
```
- 来源: issues.jsonl  建议: 同一改法（正向形式）+ 每组 1 条 NaN 用例；`tensor/create.mbt` 的 `step` 与 `arange` 相关，`NaN` 会让步数计算成 0（死循环风险），优先级最高。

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

### ISS-issuesjsonl-97dc7914 [minor] release

占号被抢后 CHANGELOG 段号不跟着变：bump 之后才由 release_ready 抓红，只能 amend 提交

```
S151 发版过程实录：
1) claim 0.1.307 成功后，CHANGELOG.md 顶部已有我上一轮写的 `## [0.1.306]` 段——那个号当时还是 next，后来被 src 线发布占走（c040b17）。
2) bump_version 0.1.307 + moon info + readme --fix 后跑 quality_gate -QualityOnly：25/27，红的两步都是 check_release_ready：
   problems: ["CHANGELOG.md 未记录当前版本 0.1.307"]
3) 处置：把 batch_norm 空批那节从 `## [0.1.306]` 拆到新建的 `## [0.1.307]`，0.1.306 段留给 src 线的 log_softmax/evaluate/覆盖率内容；重跑门禁 27/27。
原因：占号被抢时，已写在 CHANGELOG 的段号不会跟着变，也没有任何判据在 bump 之前比对「CHANGELOG 顶部段号 == release-tags.next」。
代价：多一次 amend 提交（未推送，无损），但若已推送就要多一个修正 commit。

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-f7884ff9 [minor] S233

seed = base + index 的 per-epoch 种子派生不可观测: lr=0 与空参数表两条冻结路都被 SGD 构造器封死, 需要零梯度批次设计或跨 target golden loss 向量

```
GD::new([], lr)`（空参数表，step 什么都不写）→ 构造器同样拒绝。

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

- `train` 包：**272**（267 → +5：evaluate 3 条、regress 2 条
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-0f626a12 [minor] VERIFY

check_errors 反向校验的锚点在插值前带 '('，使 docs/errors.md 无法用自然句子登记

```
node scripts/check_errors.mjs -> reverse problems: 新增的错误消息没有写进 docs/errors.md：「cross_entropy: every target is ignore_index (」。锚点取「最长静态片段」，消息形如 `... ignore_index (\{ignore_index}); ...` 时片段以 `(` 结尾。处置：改消息去掉插值，改用自然句 `cross_entropy: every target is ignore_index; nothing to train on`，登记行逐字可读。
建议修法：锚点末尾的孤立标点（( : , ）trim 掉，或在 docs/errors.md 写明「带插值的消息请把插值放在句末」。
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-8c3ad20e [minor] VERIFY

bump_version 只改 README.mbt.md，README.md 镜像要另跑 check_readme_sync --fix，否则 CI 首个 job 红

```
CI 52438720224 -> readme-sync@1 ok=false `README.md has drifted from README.mbt.md`；本地 quality_gate 是绿的（本地镜像门走 check_local_mirror），差异只在 CI 的 readme-sync 步骤。处置：bump 后补跑 `node scripts/check_readme_sync.mjs --fix`。
建议修法：把 check_readme_sync --fix 接进 bump_version.mjs 的收尾，或让 bump 直接写两份。
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-76dbf1c3 [minor] VERIFY

记录问题.py 以 CRLF 追加 issues.jsonl，与索引的 LF 混行，eol 门在下次提交前变红

```
本轮 quality_gate -QualityOnly 首轮 36/37，唯一红项 `node scripts/check_eol.mjs`：
`.csiv/issues.jsonl: 工作区文件混合换行（索引是 lf）`。

成因：`记录问题.py` 追加 JSONL 时按 Windows 默认 CRLF 写行，而文件在索引里是 LF；
`git add` 时的 `core.autocrlf` 提示（`CRLF will be replaced by LF`）正是同一个现象。
本轮之前的提交 a0cdd62 把该文件带进了索引，之后每次追加都会让工作区与索引的换行不一致，
eol 门在下一次提交前变红。

处置：`node scripts/check_eol.mjs --fix` 之后工作区与索引一致，门禁复跑 37/37 ALL GATES PASSED。

建议修法：`记录问题.py` / `关闭问题.py` 打开文件时显式 `newline="\n"`（与 `设计过程.py` 一致），
或在 eol 门之前自动跑 `--fix`。
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-e71c4655 [minor] 探查

csiv-runtime 的 gate/health 意图要求七维观测 JSON，本仓台帐不产出该文件，故「能不能发」判不出来

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-10f3339c [minor] RELEASE（claim 阶段）

claim_version.mjs 在 rebase 冲突进行中仍返回 ok 并改写 docs/release-tags.md，冲突解决后该改动被 checkout 覆盖

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-42104d18 [minor] RELEASE（rebase）

冲突解决后 `git rebase --continue` 报「must edit all merge conflicts」：真因是工作区有未暂存改动 + GIT_EDITOR 传 Windows 反斜杠路径被 sh 吞掉

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-1e300cde [minor] RELEASE（跨线）

一条线占着 `next` 时另一条线无法推进 `next`，src 线空转约 25 分钟等 perf/gate 发 0.1.416

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-cf4910f2 [minor] RELEASE（门禁）

顶层常量只被 `#cfg(not(target="native"))` 分支使用时，native 构建报 unused_value，`--deny-warn` 当错误；check_deprecated_syntax 门重复报同一处

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-880f9ba0 [minor] RELEASE（定向破坏）

破坏脚本的锚点用 `moon fmt` 之前的文本，M8 首轮 PATCH-MISS（分支被拆成三行）

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-bc8d8fc0 [minor] RELEASE（定向破坏）

默认测试目标是 wasm-gc，只在 native 分支生效的变异在默认目标下不可见（M11 SURVIVED）

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-ecda6067 [minor] RELEASE（台账）

已用表的一行被 PowerShell 反引号吃成三行反向斜杠残骸，`check_release_tags` 一路绿（解析器静默跳过非法行）

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-45d9780e [minor] TEST（判据强度）

`keepdim` 分支首版只断言形状，M11（坐标映射写错）在形状仍对的情况下会存活

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-bce0af56 [minor] RED

委托实现的守卫必须按「措辞归属」断言：conv1d 的核长守卫被删后 conv2d 仍会拒（M3）

```
锚点：break421 M3。删掉 conv1d 自己的 `kernel larger than padded input` 守卫后，conv2d 拿到已补齐的 [N,C,1,L'] 仍以 `conv2d kernel larger than padded input` 拒绝；「抛了错」这种断言在此变异下是绿的，只有逐字消息断言才红。结论：锚点是「再套一层」的入口（delegating wrapper）时，守卫的正确性可能由被委托方兜底，而守卫的意义变成「消息里出现哪个名字」——判据必须断言归属，否则「守卫在谁身上」这件事永远不被测。
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-8ff3b250 [minor] RED

同一文件里语义相近的块共享整段代码：group_norm 与 layer_norm 的方差行逐字相同，定向破坏首轮 PATCH-MISS

```
锚点：break421 M10（2 命中）。`let variance = mean_dim(mul(centered, centered), 1, keepdim=true)` 在 ops/norm.mbt 里出现两次；把锚点扩到含 `n * num_groups` 的四行后命中。与 S264 的 M8 同型（同一串在两个函数里各有一份）：**锚点必须带最近的一行独特上下文**，而「同族实现被抽成一份」之后这个坑会更密。
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-dc7d2f73 [minor] GREEN

group_norm 的 dGamma 断言首版写成「每通道都是 0」，红的是对的实现：组内和为零 ≠ 每通道为零

```
锚点：`ops/g11_finish_sprint266_wbtest.mbt` 的反向用例首轮。group 1 的 normed 为 -1.632993/0/0.816497/0.816497，逐通道和是 -1.632993（c2）与 +1.632993（c3），只有组级别相消。判据写反时实现是对的、断言是错的；代价是四轮测试 + 一条 Phase 文档方法论记录。这类「判据自己错」不会出现在门禁里，只能靠手算复核。
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-fc78c81c [minor] VERIFY

`msg_of` 的返回值带错误种类前缀（`e.to_str()` → `InvalidArgument: ...`），本版四条 assert_eq 期望值漏了前缀，白红一轮

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-80b1866a [minor] S268

Module trait 新增 parameter_names 对外部实现者是破坏性变更（MoonBit trait 无默认实现可退）

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-5114ae36 [minor] S268

save_state 只存 parameters()：BatchNorm 的 running_mean/running_var 不在状态里，推理前必须另行重建

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-003a0b78 [minor] S268

二进制读取逐字节拼 UInt32/UInt64（每值 4/8 次循环），大模型装载的常数开销未做基准

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-16c5cd46 [nit] RETRO

formal/MTorch/Clip.lean 的模型只覆盖 clip_grad_value 的值域语义，未覆盖本轮新增的"非有限不缩放"不动点

```
`formal/README.md` 的 `MTorch/Clip.lean` 行声明"a clipped value stays in [lo, hi]; clipping is idempotent; in-range value passed through"，讲的是 `clip_grad_value`。本轮给 `clip_grad_norm` 定的"非有限范数不缩放、如实返回"没有任何形式化对照物；check_formal 仍 rc=0（它比对的是覆盖清单而非语义完备）。
```
- 来源: issues.jsonl  建议: 在 Lean 侧补一条 `isFinite norm = false → scale = 1` 的引理并把 `clip_grad_norm` 的范数返回也纳入模型；不急，属清单完备性。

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

### ISS-issuesjsonl-5366f390 [nit] release

check_errors 的反向判据要求 errors.md 每条消息单独一行：三条挤一行会被当成一条整串去源码里找

```
S153 实录：
1) arange 旧实现：`if !(step > 0.0) { raise ... }` 之后直接 `ceil((end - start) / step).to_int()`。
   实测 arange(NaN,3) / arange(0,NaN) / arange(0,3,step=inf) 三者都返回 shape=[0]，无异常（测试里 catch 到的是空串）。
2) 修复后 tensor 包 99/99；全量四目标 1226/1226。
3) check_errors 第一次红：三条新消息未登记 errors.md。登记时把三条挤在一行，反向判据报
   「tensor/create.mbt 里都找不到消息「arange start must be finite` / `arange end must be finite` / ...」」——拆三行转绿。
4) moon fmt --check 在 release 后第一次门禁红：新测试文件的数组字面量换行不符合 fmt；moon fmt 后重提交。

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-a192f519 [nit] review

ir/prune.mbt 的 prune() 与 dead_node_count() 是两份逐字重复的 DFS（:19-49 与 :95-127），本轮六个 survivor 全部成对出现即由此而来：改动一处必须双写

```
[
 {
  "file": "ir/audit.mbt",
  "line": 45,
  "mutation": "id > n_inputs + n_nodes",
  "killed": true,
  "first": "PanicError",
  "sha_ok": true
 },
 {
  "file": "ir/model.mbt",
  "line": 43,
  "mutation": "slot > graph.input_count()",
  "killed": true,
  "first": "PanicError",
  "sha_ok": true
 },
 {
  "file": "ir/model.mbt",
  "line": 112,
  "mutation": "taken = taken - 1",
  "killed": true,
  "first": "PanicError",
  "sha_ok": true
 },
 {
  "file": "ir/prune.mbt",
  "line": 29,
  "mutation": "if id > input_count",
  "killed": true,
  "first": "",
  "sha_ok": true
 },
 {
  "file": "ir/prune.mbt",
  "line": 31,
  "mutation": "if pos > 0",
  "killed": true,
  "first": "",
  "sha_ok": true
 },
 {
  "file": "ir/prune.mbt",
  "line": 60,
  "mutation": "if src > input_count",
  "killed": false,
  "first": "",
  "sha_ok": true
 },
 {
  "file": "ir/prune.mbt",
  "line": 78,
  "mutation": "if id > input_count",
  "killed": false,
  "first": "",
  "sha_ok": true
 },
 {
  "file": "ir/prune.mbt",
  "line": 104,
  "mutation": "if id > input_count",
  "killed": true,
  "first": "[walkzzz/torch] test ir/prune_first_node_sprint236_wbtest.mbt:32 (\"an output that names the first node keeps it and only it\") failed: ir/prune_first_node_sprint236_wbtest.mbt:35:3-35:36@walkzzz/torch FAILED: `1 != 0`",
  "sha_ok": true
 },
 {
  "file": "ir/prune.mbt",
  "line": 106,
  "mutation": "if pos > 0",
  "killed": true,
  "first": "[walkzzz/torch] test ir/prune_first_node_sprint236_wbtest.mbt:32 (\"an 
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-76a07369 [nit] design

ir/einsum.mbt 用 -1 当 dims 的未绑定哨兵，与合法维度 0 只隔一格：>= 0 与 > 0 相差的是一个合法输入，而不是越界。建议把哨兵改成 -2 或拆成 seen: Array[Bool] + dims: Array[Int32]

```
[
 {
  "file": "ir/einsum.mbt",
  "line": 39,
  "mutation": "(code > 65",
  "killed": true,
  "sha_ok": true,
  "hits": [
   "[walkzzz/torch] test ir/einsum_labels_sprint237_wbtest.mbt:35 (\"the ends of the letter table are labels: A, Z, a, z\") failed: walkzzz/torch/core.TorchError.InvalidArgument"
  ]
 },
 {
  "file": "ir/einsum.mbt",
  "line": 193,
  "mutation": "if dims[code] > 0",
  "killed": true,
  "sha_ok": true,
  "hits": [
   "[walkzzz/torch] test ir/einsum_labels_sprint237_wbtest.mbt:56 (\"a label whose dimension is zero is still a bound label\") failed: ir/einsum_labels_sprint237_wbtest.mbt:58:3-61:4@walkzzz/torch FAILED: `\"no error\" != \"InvalidArgument: einsum operand repeats a label; diagonal form is not supported\"`"
  ]
 },
 {
  "file": "ir/einsum.mbt",
  "line": 212,
  "mutation": "if seen > 0",
  "killed": true,
  "sha_ok": true,
  "hits": [
   "[walkzzz/torch] test ir/einsum_labels_sprint237_wbtest.mbt:56 (\"a label whose dimension is zero is still a bound label\") failed: ir/einsum_labels_sprint237_wbtest.mbt:63:3-66:4@walkzzz/torch FAILED: `\"no error\" != \"InvalidArgument: einsum operand repeats a label; diagonal form is not supported\"`"
  ]
 },
 {
  "file": "nn/seed.mbt",
  "line": 61,
  "mutation": "(anchor - offset)",
  "killed": true,
  "sha_ok": true,
  "hits": [
   "[walkzzz/torch] test nn/sub_layer_seed_sprint237_wbtest.mbt:20 (\"a sub-layer seed is anchor + offset, folded into the non-negative half axis\") failed: nn/sub_layer_seed_sprint237
```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-8c3ae432 [nit] RELEASE（定向破坏）

等价变异（`sqrt` ↔ `pow(s,0.5)`）应当在日志里写成「等价」，不要与「漏网」混在同一列

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-a32e0677 [nit] TASK

`moon check --deny-warn` 默认目标是 wasm-gc，native-only 分支要再跑一条 `--target native`；本仓没有门禁钉住「两条都跑」

```

```
- 来源: issues.jsonl  建议: （无）

### ISS-issuesjsonl-886450b7 [nit] TASK

定向破坏脚本的锚点必须按 `moon fmt` 之后的文本取（`ir/exec.mbt` 的 Cumsum/OneHot 两行被 fmt 折成四行），否则首轮 PATCH-MISS

```

```
- 来源: issues.jsonl  建议: （无）

## 已关闭（不计入上面统计，列出来供核对）

| # | 严重度 | 阶段 | 摘要 | 处置 |
|---|--------|------|------|------|
| 1 | blocker | DISCOVER | softmax/log_softmax 在零宽维度上整数除零，进程崩溃（0xc0000094） | （未写处置） |
| 2 | blocker | DISCOVER(round2) | 广播把 0 与 1 合成 1，空张量被放大成非空后越界，PanicError 整进程崩 | （未写处置） |
| 3 | blocker | RELEASE | 本机 SkillHub 凭据被清空（`~/.skillhub/credentials.json` 的 orgs 为空），1.4.31 无法发布 | 判据过窄，改为按回执判定：orgs 为空只说明该国文件里没有组织级条目，不等于不能上传——本机回执 history 有 11 条成功记录（1.4.32→1.8.0，versionId 648951→649197 递增、zipBytes/up |
| 4 | blocker | release | pad 单轴 padding 在 Int32 溢出：pad(zeros([1,1,1]),[2147483647,0]) 让 Array::make 负长度 PanicError 打死进程 | 单轴和抬到 Int64 并判 numel_cap，超限抛 pad result needs N elements on axis k；门禁登记 docs/errors.md；回归用例 ops/size_overflow_sprint156_ |
| 5 | blocker | release | conv2d 输出尺寸在 Int32 溢出：padding=1073741823 让缓冲长度回绕成 1 而坐标按 2^31 个位置算，越界写 PanicError | 输出尺寸与缓冲长度抬到 Int64，逐步乘越限即停（防判据自己溢出 Int64），抛 conv2d output needs N elements；门禁登记 docs/errors.md；回归用例同 ops/size_overflow_sp |
| 6 | blocker | process | CI 连续 6 次红而本地门禁全绿：新门未声明 mixingProbes，且发版清单用零散单门替代了 quality_gate.ps1，两边判据不是同一条 | 门禁与流程双固化：check_deprecated_syntax 自检补 mixingProbes 空声明；发版前跑 scripts/quality_gate.ps1（与 CI 同清单，29/29 通过）；AGENTS.md 写明单门自检不 |
| 7 | blocker | release | 两份手写 numel_of 不拒负轴：numel_of([-1,4]) 返回 -4，调用方 Array::make(-4) 以 PanicError 打死进程；core.numel 一直拒 | 规则与用例固化：ops/util.mbt 与 tensor/view.mbt 的 numel_of 都改为委托 @core.numel，判据只剩 core/shape.mbt 一处（改上限口径只改一处）；回归用例 ops/numel_neg |
| 8 | blocker | release | 第 16 道门的判据小于承诺：check_deprecated_syntax 只数 deprecated_syntax 一个类别名，deprecated 与 unused_value 从门外走；门全绿而 --deny-warn 四目标全红 | 门禁判据扩到全部警告类别并与 CI 同尺：check_deprecated_syntax.mjs 改跑 moon check --deny-warn --target native，countWarnings 数全部 Warning (ki |
| 9 | blocker | pre-release | nn.Module 声明为 pub 而非 pub(open)，包外无法实现——所有训练 API 收 &Module，自带模块这条路是关的 | nn/module.mbt 由 pub trait 改为 pub(open) trait 并写明理由；新增 train/confusion_class_count_sprint187_wbtest.mbt，该文件住在 train 包却 im |
| 10 | blocker | pre-release | optim 的 Optimizer / OptimizerState / LrSchedule 三个 trait 都是 pub，包外无法实现——所有训练入口收 &Optimizer，换优化器这条路是关的 | 三个 trait 改 pub(open) 并各加后果注释；用例 train/custom_optimizer_sprint188_wbtest.mbt 在 train 包里定义 S188Opt/S188Plan 交给 fit 跑两 epoc |
| 11 | major | DISCOVER | cross_entropy / nll_loss 在空批次上返回 NaN，nll_loss 还不校验 target 长度 | （未写处置） |
| 12 | major | DISCOVER | docs/limits.md 未记录空维归一化、非有限输入归一化、损失空集三种边界 | （未写处置） |
| 13 | major | DISCOVER(round2) | layer_norm 在空批次 [0,D] 上崩：逐行减均值是 [N,D]-[N,1] 广播，N=0 命中同一条 0×1 缺陷 | （未写处置） |
| 14 | major | DISCOVER(round2) | einsum 用 0 当「标签不存在」哨兵，与「尺寸为 0 的标签」混淆，误报 output label 不在操作数里 | （未写处置） |
| 15 | major | DISCOVER | max_pool2d 用 -1.0e308 当窗口最大值的初值，全 NaN 窗口被夹成 -inf，且 arg 恒指 0 让梯度落到非最大值元素 | （未写处置） |
| 16 | major | DISCOVER | Tensor::max_value/min_value 与 argmax/row_argmax 对 NaN 是顺序相关的：同一个多重集换个顺序得到不同结果 | （未写处置） |
| 17 | major | VERIFY | 把 NaN 判定直接写进池化内层循环会触发 PC-3 性能承诺门：native/max_pool2d 1.45x > 1.35x | （未写处置） |
| 18 | major | DISCOVER | sqrt 对负输入返回 0：sqrt(-1) = 0、sqrt(-4) = 0，应有 NaN | （未写处置） |
| 19 | major | DISCOVER | relu(NaN) = 0，与 S62 定下的 NaN 传播口径相反 | （未写处置） |
| 20 | major | DISCOVER | embedding_gather 用 to_int 兜底索引：3.5 读第 3 行、NaN 读第 0 行 | （未写处置） |
| 21 | major | DISCOVER | serialize 写得出、deserialize 读不回：非有限值被当成「不是数字」 | （未写处置） |
| 22 | major | DISCOVER | checksum 对非有限张量被静默重算，等于不校验 | （未写处置） |
| 23 | major | DISCOVER | F16/BF16 的 cast_value 把 ±inf 变成 NaN | （未写处置） |
| 24 | major | DISCOVER | 优化器动量缓冲读端只认 Number，跑飞后的状态无法 resume | （未写处置） |
| 25 | major | DISCOVER | allclose / Tolerance::allows 对无穷同时反答：相等的判不等，异号的判相等 | （未写处置） |
| 26 | major | DISCOVER | 空批次的注意力用 PanicError 结束进程（heads[0] 读空数组） | （未写处置） |
| 27 | major | DISCOVER | uniform 的非法采样区间用 PanicError 结束进程（low > high / 非有限 / low == high） | （未写处置） |
| 28 | major | DISCOVER | 负轴在图上被解析、在 eager 被拒绝：Transpose(d0=-1) 声明得通、执行抛 InvalidArgument | （未写处置） |
| 29 | major | GREEN | numel 在 Int32 里连乘回绕：形状说四十亿元素、缓冲区为空，且 from_data 的长度校验用同一个回绕值抵消 | （未写处置） |
| 30 | major | GREEN | 广播结果的元素数从不检查（broadcast_shape 只合并轴不乘），图上声明处也不检查 | （未写处置） |
| 31 | major | GREEN | cat 在首块轴 0 为空时把之后所有块偏量算成 0：静默错值，形状正确 | （未写处置） |
| 32 | major | GREEN | cat 的 rank-0 输入读越界（PanicError，进程级退出 0xc0000409） | （未写处置） |
| 33 | major | GREEN | cat 不校验 dtype/device，且绕开 tracked_output：静默截断 + 静默断开自动微分 | （未写处置） |
| 34 | major | GREEN | Tensor::copy 保留 requires_grad 却不挂闭包：副本是个「声称要梯度的叶子」 | （未写处置） |
| 35 | major | GREEN | argmax 用输入的 dtype 存下标：bool 折成 1、f16 超 2048 只能存偶数且会越过上界 | （未写处置） |
| 36 | major | GREEN | load_parameters 校验了形状，却把载荷里的 Double 直接写进活参数的 data：f16 参数能装下 f32 才表示得出的值 | （未写处置） |
| 37 | major | VERIFY | 性能门禁的噪声大于预算：固定 5 次迭代取均值 + 比值取最小-of-N + 固定 1.35x，三处让判定不可复现 | （未写处置） |
| 38 | major | GREEN | 梯度裁剪在它唯一该起作用的地方失灵：inf 梯度被 max_norm/(inf+1e-6)=0 缩放成 NaN，同一张量里有限的元素也被抹成 0，per_param 还记账成 max_norm 谎报已裁 | （未写处置） |
| 39 | major | GREEN | 四个训练驱动把裁剪算出的范数丢掉（ignore(clip_grad_norm(...))），非有限梯度照样落地；fit 系列更在 History::append 处才死 | （未写处置） |
| 40 | major | GREEN | `ZeroGrads` 走的是「清空」而不是「清零」：动量不衰减、weight decay 不生效、Adam 矩冻结而 t 白走一步 | （未写处置） |
| 41 | major | DISCOVER/RED/GREEN | 三个调度器的 min_lr 地板只查越界：NaN 两侧比较皆假，CosineAnnealingLR / WarmupCosineLR / ReduceLROnPlateau 全放行 | （未写处置） |
| 42 | major | DISCOVER/RED/GREEN | 两个 BCE 的 target 门只查越界：NaN 标签被两侧比较同时放过，整个 batch 的 loss 变 NaN 而梯度只坏一项 | （未写处置） |
| 43 | major | DISCOVER | PC-2 的判定域由本次测量自己决定：每次判定都按「本轮 native 中位数 ≥ 0.5 ms」筛参与项，同机复跑贴边项抖动就改参与项数，承诺表写死的项数随之失效 | （未写处置） |
| 44 | major | DISCOVER | 判定域搬进基线后，写它的那一步仍在按本次测量重新投票：`--record` 重录即重算 `cross_backend_items`，0.1.242 固化的 15 项一次重录就静默变成 14 项 | （未写处置） |
| 45 | major | VERIFY | 反向错误门只认第一个 `\{` 之前的静态前缀，短于 12 字符就整条丢弃且不留痕迹：全仓 948 条 raise 消息有 193 条在检查范围外（两成） | （未写处置） |
| 46 | major | VERIFY | 发布门不认识命令行参数就当没写过：`--tag` 拼错（`--tga`/`--tags`）会让 G4 里唯一核对 tag 与版本的检查整段消失，报告仍是 "ok": true | （未写处置） |
| 47 | major | VERIFY | 其余五个文档门对拼错的参数一句不吭：`--tgas` 喂给 check_errors / check_scope / check_limits / check_formal / check_quickstart 全部 rc=0 | （未写处置） |
| 48 | major | VERIFY | 覆盖率门的三条命令行都被吞掉了：`--minlib=99` / `--min-lib 99` / 多余位置参数一律静默退回默认 80，`--min-lib=abc` 更让 `ok:false` 配上 0 退出码 | （未写处置） |
| 49 | major | VERIFY | `--record=x` 把「重录基线」静默变成一次「判定并绿」：基线一个字节没变，报告 `ok:true` | （未写处置） |
| 50 | major | RED | self-test 的子进程断言未防递归，`--self-test` 无限 spawn 把执行环境拖到离线 | （未写处置） |
| 51 | major | VERIFY | `--fix` 拼错让「修」变成「查」，而「查」也返回 `ok:true` 且没有 `fixed` 字段；这个门还是九门里唯一没有 self-test 的 | （未写处置） |
| 52 | major | VERIFY | 不传文件时 bench 门拿上一次的 bench-wasm.txt 判绿：这一次没跑，被读成这一次通过了 | （未写处置） |
| 53 | major | VERIFY | `--min-metric=20`（少一个 s）与 `--min-metrics 20`（空格）都静默退回 15：门槛降了 5，少 5 条度量也绿 | （未写处置） |
| 54 | major | VERIFY | `--summary=out/a=b.md` 让表写到了 `out/a`：一个 `=` 把输出换了位置，报告照绿 | （未写处置） |
| 55 | major | VERIFY | check_convbench 读不到文件时甩 Node 堆栈：门崩溃了，convbench-gate@1 报告一次都没打印 | （未写处置） |
| 56 | major | VERIFY | `filter(!a.startsWith('--'))` 吞掉一切未知开关（`--tgas` rc=0），`--help` 被误诊为「缺两份输入」；判词形状随参数个数变化 | （未写处置） |
| 57 | major | RETRO | 自我迭代的 baseline 自带 3 个 fail：S103 留下的「经验库.md」改动让 ISO-001 恒红，收敛判据退化成「自己对自己」 | 原诊断被证伪：references/经验库.md 早在 _tree_hashes 里被显式排除，converged 判据并不是根因。真因是 ISO-001 用全量 sha256 把并发会话的 version 行/变更记录追加判成污染——S1 |
| 58 | major | VERIFY | 十一道门里只有 check_release_ready 自己抄了一份 argv，且它的错误文本自打自 | （未写处置） |
| 59 | major | VERIFY | `--tag v0.1.999 --self-test` 把 tag 静默丢掉：rc=0，那个 tag 一个字都没被检查 | （未写处置） |
| 60 | major | VERIFY | 唯一不可 import 的门：顶层 await main() + 函数内 process.exit，import 就等于跑一次发布检查 | （未写处置） |
| 61 | major | VERIFY | 没有任何一道门在检查「门自己还在不在」：新增或漏写一道门，文档会静静地变成假话 | （未写处置） |
| 62 | major | VERIFY | 三道门在 CI 里从不跑 --self-test：readme_sync / coverage / convbench 只判定不自证 | （未写处置） |
| 63 | major | VERIFY | 门清单自证只核了三道证据（磁盘 / argv / 文档），对「CI 里跑没跑」完全无感 | （未写处置） |
| 64 | major | VERIFY | LIC-001 要求「zip 内有 LICENSE」，而 SkillHub 打包白名单拒收无扩展名文件——门禁要求的产物被平台判非法 | （未写处置） |
| 65 | major | VERIFY | ISO-001 用全量 sha256 判隔离，把并发会话的合法版本递增判成「用例污染本体」，连带 blocking 恒红两轮 | （未写处置） |
| 66 | major | VERIFY | 门禁清单的四道证据全是字符串匹配，一道门自检彻底坏掉时清单照样报全绿 | （未写处置） |
| 67 | major | VERIFY | release_ready 的第五道证据只看退出码：自检空转成 exit(0) 仍判全绿 | inspectGates 新增 exitOnlySelfTest：rc=0 但 stdout 不是带 schema 的 JSON 即判红；selfProves() 只认 JSON + schema + ok!=false。钉住用例：self |
| 68 | major | SYNC | sync_publish --mode auto 把「版本号相等」当成「内容相同」：本机凭据与回执全空仍报 up-to-date | sync_publish.py 的 auto 分支 local==remote 不再直接报 up-to-date：先取本机回执并核内容指纹——指纹一致才 up-to-date，指纹不一致报 same-version-different-co |
| 69 | major | VERIFY | 门禁清单只扫 check_*.mjs：bump_version 的自检可从 CI 静默删除，且 missingSelfTest 判据查错字符串 | 新增 TOOL_SELF_TESTS 与 inspectToolCoverage()，对 bump_version.mjs 用与门完全相同的三条静态判据，结果进 gates.tools；--verify-gates 时工具也真跑 selfP |
| 70 | major | VERIFY | 门禁清单把自己豁免出 --verify-gates：递归理由不成立，导致检查者本人无人检查 | 去掉自身豁免：清单自己进 runOne() 并写 gates.selfChecked；递归护栏改为 spawn 带 CSIV_GATE_CHILD=1、子进程遇自己记 selfSkippedRecursion 并 push problem（ |
| 71 | major | VERIFY | 本地镜像门禁是一张更短的清单：quality_gate.ps1 自称 CI 镜像却只跑 6/11 门、从不跑 --verify-gates、全仓零引用 | 新增第十二道门 check_local_mirror.mjs：R1 镜像门∪显式 $skip 表必须等于磁盘 check_*.mjs（多一个少一个都红）、R2 $skip 每项必须带非空理由、R3 镜像必须跑 --verify-gates、 |
| 72 | major | VERIFY | 共享 argv 解析器只拒缺值不拒空值：--tag= / --version= 让发布门 rc=0 且核了个空，--min= 把覆盖率门槛归零，--since= 让反向错误门一条不查还报 ok | parseArgs 新增空值拒绝：--k= 与 --k 空串都报取值为空并退出 1，trim 后为空同样拒绝；checkReleaseReady 判定层用 version 非 null 代替真值判断做纵深防御；自检新增 emptyValue |
| 73 | major | RETRO | 归档脚本 sed 派生未替到大写路径常量，S126 复盘覆盖 S124 归档且 S126 归档缺失 | 新增 ledgerArchiveProblems 判据核文件名与首行任务号，接入门禁 check_release_ready 落 facts.ledgerArchives；钉住用例为 self-test 的 mismatchCaught 与 |
| 74 | major | RETRO | PC-3 用半数项超预算当整机慢信号，0.5 是拍的阈值导致同机负载假红 | 改看中位漂移：先算所有可判项 r 的中位数 drift，drift 超 1.15 且项数达 8 时剥离漂移只看单项超常，无则 notJudged machine-slow 并带 reason；钉住用例为 self-test 的 driftN |
| 75 | major | DISCOVER | 漂移分支把逐项噪声补偿丢了，1.45x 重复性的机器上 1.40x 相对慢被判成回归 | 漂移分支单项预算改为 relBudget = max(1.35, 该项噪声)，越过噪声带才判红并写明已按本机重复性放宽到多少；钉住用例为 self-test 的 driftNoiseRelaxed 与 driftNoiseStillCaug |
| 76 | major | DISCOVER | 中位漂移把 wasm 与 native 混算，单后端整体慢 40% 被报成整机慢 20% | 中位漂移改为按后端分组，每组独立判断是否达门槛，某项只跟自己所在后端的中位数比；报告按组写各组中位与项数，两后端都达门槛才说整机；钉住用例为 self-test 的 backendSplitReported 与 backendBothHig |
| 77 | major | DISCOVER | reference_drift_max_ratio 写成按后端的对象时静默失效，整机慢翻转成 30 项假红且无任何提示 | 已修：新增纯函数 driftCapOf 把「没给」（默认 1.15）与「给错」（返回 problem）分开，capProblems 非空时 PC-3 if 链首项判红并报出类型与可接受形态，不再让 NaN 比较静默退化成逐项判。用例钉住：c |
| 78 | major | DISCOVER | PC-2 的「分辨率不足」项只报个数不报名字，注释承诺逐项列出，读者的盲区成了不可核对的数字 | 已修：PC-2 的 lowRes 新增 lowResNote，正常通过时写成「N 项分辨率不足（A; B; C 等）」，超过上限判红那句也报前 3 项，截断口径与 missing 一致；把注释里「逐项列出」的承诺兑现。用例钉住：check_ |
| 79 | major | DISCOVER | PC-2 域外项只报个数且把「本来就太短」与「够长却没覆盖」混成一类，写入侧分三类报名字、判定侧退化成一个数字 | 已修：PC-2 的域外项拆成 unlistedWide（本轮 ≥ 0.5 ms 却不在清单内，逐项点名并标为域缺口、提示 --record 重建）与 unlistedFast（本轮 < 0.5 ms，本来不该入域），detail 分两句写， |
| 80 | major | DISCOVER | PC-5 用子串认关键指标，log_softmax 冒充 softmax；两侧条数不等也不判——同一份输入 PC-5 说结构完备、PC-2 说没测到 | 已修：PC-5 的五个必检指标改按 REQUIRED_EXACT 精确名认（行首锚 + 空格，/^softmax / 使 log_softmax 自然落选），精确名不在但存在近似项时点名「只有近似项 …, 不是同一项」；另补两侧条数不等判红 |
| 81 | major | pre-release | PC-3 把本轮没测到的项算进 N 项超常，处置方向被指反 | PC-3 红消息拆成两条：超过回归预算 与 本轮没测到 分说，missing 元素只存后端项名；self-test 增 3 条断言（缺测不含项超常与缺测、超预算不含没测到、两类同时出现分两段且超预算在前），门禁口径写进 docs/perf- |
| 82 | major | process | 并发执行线连续抢占版本号，本线修复无法发布 | 0.1.291 把 S135 的 PC-3 修复合入 main 并发布：commit 9a4d623、tag v0.1.291、moon publish 返回 200 OK，本条 blocking 解除；门禁检查器 scripts/chec |
| 83 | major | RELEASE | 两条执行线读同一份 roadmap，同一夜在 tensor 五行上各写一套等价用例 | 0.1.292 落地两条线写域与占号规则：AGENTS.md 的 Concurrent agent lines 规定 perf/gate 线与 src 线各自的目录边界，CHANGELOG 与 roadmap 只追加各自的节；docs/re |
| 84 | major | VERIFY | driftCapOf 把门槛对象的「键缺失」与「键在但值不是有限数字」混为一谈，{"wasm":"1.20","default":1.1} 静默退到 1.1，判定被无声改掉 | 已修：对象内部分三档（键在值错判红并印出该值、不退回 default；键不在才退 default；default 自身写错单独说）；用例 driftCapShapesOk 以四种形态钉住该判据；规则写入 docs/perf-commitme |
| 85 | major | VERIFY | docs/errors.md 的表格行有 7/59 从未被 errors 门校验：条件列的转义竖线与多实现位置都被 rows() 静默丢弃，掩盖了 N/n 大小写与 got-省略号两处真错 | 已修：rows 认转义竖线（先换占位符再切列）与多实现位置（paths 数组），checkRow 定型首项必须逐字包含、其余位置只要求存在并列进 sameJudge，unparsedRows 让解析不出的行判红而不是静默丢弃；用例 esca |
| 86 | major | VERIFY | errors 反向门缺中间一档：两段够长但各自不足 12 字符的消息（全仓 10 条）从未被核对，且无插值的短消息既无锚点又不算 hidden，两条路都不进——彻底不可见 | 已修：scanAddedLines 改三档（anchors/joint/hidden），joint 要求最长两段（各 ≥4）都在文档里，缺哪段直接点名；hiddenItems 逐条带 longest/need 并印「差几个字符」；无插值短消 |
| 87 | major | VERIFY | --self-test 与其它参数混用被静默忽略：参数不生效而 rc=0 | 新增 lib/argv.mjs 的 rejectSelfTestMixing 并在十三门 self-test 分支首行调用；每门子进程断言核 rc=1 且文案含「--self-test 不接受」，纯自检 rc=0；判据固化为门禁行为（che |
| 88 | major | VERIFY | 性能门基线里多出来的后端键一条判据都读不到：第三个后端的回归被整体静默而报告 ok:true | 抽出 KNOWN_TARGETS 常量并由 PC-3 逐项循环/漂移门槛/按后端分组共用；新增 PC-0 审计 reference / noise / reference_drift_max_ratio 的键集，名单外且非 default  |
| 89 | major | VERIFY | bump_version 只取第一个位置参数：--dryrun 拼错即触发四处文件真写盘，--self-test 与版本号混用 rc=0 | bump_version 改走 scripts/lib/argv.mjs（positional:1、flags: dry-run/self-test），未知参数 argv-error@1 退出 1；--self-test 与版本号/--dr |
| 90 | major | VERIFY | 三门能力旗标与 --self-test 混用被静默忽略：--build / --online / --record 都不生效而 rc=0 | check_formal / check_scope / check_perf_commit 各接 rejectSelfTestMixing（extra: build / online / record），resolveOptions 增返 |
| 91 | major | VERIFY | 清单自证六道证据都管不到「门接没接混用拒绝」，每加三道门就要人工重扫一次 | 新增第七道证据：门自报 mixingProbes、--verify-gates 逐个真跑并要求 rc≠0 且文案含「--self-test 不接受」；用例钉住两条通路（删声明 -> mixingUndeclared；判据恒 false -> |
| 92 | major | VERIFY | 第七道只扫 check_*.mjs：bump_version 声明的 mixingProbes 没有任何代码执行，mixingDeclared 也漏算 | 第七道的 subjects 改为「门 ∪ TOOL_SELF_TESTS」，工具自检 stdout 收进同一张表按同一判据真跑；用例钉住两条工具侧通路（声明改成不拒的参数 -> mixingRejected；删声明 -> mixingUnd |
| 93 | major | VERIFY | docs/errors.md 索引里混合换行：按行替换的脚本会随机漏改 | 新增 check_eol 门（EC-1 索引混合即红、EC-2 .csiv 外必须 LF），--fix 改写工作区为 LF 并 git add；用例钉住字节判据/索引判据/解析/fix 幂等与 .csiv 豁免（19 条断言），两文件确认  |
| 94 | major | VERIFY | rejectSelfTestMixing 不看是否真跑自检：check_eol --fix 被误判成混用 | rejectSelfTestMixing 补前置判断 args.flags.has("self-test")，判据自足不依赖调用点；用例由 check_eol 自检里两条子进程探针钉住（不带 self-test 放行 / 带了则 rc=1  |
| 95 | major | VERIFY | check_eol 的解析器认不出带属性的记录，check 0 个文件仍报绿 | 正则改为 attr\/([^\t]*)\t 吃到 tab 为止；新增 EC-5 门禁判据（total≠parsed 即红）与自检断言 parseNoDropOk / parseDropCaught / parseAttrOk |
| 96 | major | RELEASE | quality_gate.ps1 / sync_s61.ps1 缺 UTF-8 BOM，PS 5.1 下 parse error | 两个 .ps1 补 BOM 并在 PS 5.1 下验证 25/25；新增 EC-6 门禁判据与自检断言 bomMissingCaught / bomNotPs1Ok / fixBomOk，--fix 自动补 BOM |
| 97 | major | VERIFY | 工作区混合换行不在判据内：门绿而脚本读的是坏内容 | 新增 EC-3 判据（w/mixed 即红）与自检断言 workMixedCaught / workCrlfOk / indexMixedBeatsWork；三个文件已 --fix 并归一 LF |
| 98 | major | RELEASE | docs/release-tags.md 是两条执行线唯一的版本号契约，却没有任何门读过它 | 新增门禁 scripts/check_release_tags.mjs（RT-0..RT-5，自检 16 条断言）并接入 quality_gate.ps1 27 步 / ci.yml Release tag ledger / docs/ci |
| 99 | major | RELEASE | $skip 表承诺「CI 里跑」，此前没有任何判据核过：被豁免的门可能从所有执行路径消失 | check_local_mirror 增 R10 门禁规则：$skip 每道门在某个工作流（剥注释后）里必须有一行 scripts/<门>.mjs 且不含 --self-test，违者进 skippedNeverRuns；自检新增 4 条断 |
| 100 | major | RELEASE | 两条线的占号在本地看不见：claim 前不核远端，撞号只能在 push 冲突时暴露 | tags.py 的 claim 已加四道远端校验（fetch 后读 origin/main：claimed 非空且不同号拒、同号但非本线拒、远端 next 不同号拒、不高于已用最大版本拒），实测本地 claim 0.1.306 rc=2 且 |
| 101 | major | release | 撞号防护只存在于不入库的临时脚本里：换机器就没了，claim_version.mjs 已入库 | scripts/claim_version.mjs 入库：claim 四道远端校验（fetch 读 origin/main）、release 按版本号降序插入、拿不到远端必须显式 --offline、isMain 守卫保证 import 安 |
| 102 | major | release | arange 长度在 Int32 回绕：4e9 静默返回空张量、1e10 触发十几 GB 分配，上限判据看到的是回绕后的形状 | 按 Float 算长度、转 Int32 之前判上限，core 新增 numel_cap() 作单一出处；回归用例 tensor/arange_length_sprint154_wbtest.mbt 三条（4e9 / 1e10 / 上限内不变 |
| 103 | major | gate | check_errors 反向判据被同款文案顶替：删掉新消息的登记行，门仍 rc=0（共享最长片段 elements, above the） | 反向判据改为锚点必须与源文件同行（anchorVerdict + scanAddedLines 取 +++ b/<path>），自检新增三条断言（同款另一条 / 只有文件没锚点 / 两段齐全）；负向验证：删登记行后 rc 从 0 变 1 |
| 104 | major | release | cat 首轴 Int32 累加回绕：4 个 [2^30,0]（numel 为 0，免费构造）拼出 [0,0] 空张量，40 亿行的请求静默变成空 | total 改 Int64 累加，写回 out_shape 前判 numel_cap 并抛 cat result needs N rows in the first axis；门禁登记 docs/errors.md 的 cat result |
| 105 | major | release | concat 拼接轴 Int32 相加：2^31 回绕成负数，用户看到的是「负维度」而不是「首轴装不下」，排查被带偏 | 拼接轴改 Int64 求和并判 numel_cap，抛 concat result needs N elements on axis d；门禁登记 docs/errors.md；回归用例 ops/concat_broadcast_limit |
| 106 | major | process | ops 的形状越限护栏在覆盖率报告里是未覆盖行：每一轮都要等到某个入口撞出 PanicError 才知道该修哪里 | 新增 ops/shape_limit_contract_sprint158_wbtest.mbt：8 个放大形状入口（broadcast / pad 单轴多轴 / cat / concat / conv2d 两种 padding / sta |
| 107 | major | release | ops/util.mbt::numel_of 是 Int32 累乘的静默回绕：越限时算出一个看起来合法的缓冲长度，报错点离出错点隔好几层；且按轴累乘会把带 0 轴的空张量误判越界 | 规则与用例固化：numel_of 改 Int64 逐步累乘、超 numel_cap 抛 InvalidArgument（文案与 core.numel 逐字一致），0 轴先短路避免误判；broadcast_index_map 同步带 rais |
| 108 | major | process | 第二个本地/CI 判据不对称：CI 跑 moon check --deny-warn（13 警告=13 errors），本地跑不带 --deny-warn 的版本，0.1.314 的 CI 红因就是这个 | 规则固化：AGENTS.md 明写 CI 用 moon check --deny-warn --target 每目标、本地单门不带它就等于放松判据；release-ready 增加 mixingChecked 与 mixingHint 让「 |
| 109 | major | release | tensor/view.mbt 的 numel_of 是第三份 Int32 累乘：zeros([0]).reshape([65536,65536]) 通过校验（0==0），越限要等下游 @core.numel 才拒 | 规则与用例固化：view.mbt 的 numel_of 改 0 轴短路 + Int64 逐步累乘 + 超 cap 抛 InvalidArgument，与 core.numel 同一判据；permute_data 改用 data.length |
| 110 | major | release | gather / embedding_gather 的索引范围判据写在 to_int 之后：to_int 会饱和（2^32 到达 2147483647），判据测的是饱和器不是索引，消息报的是用户从未写过的数；embed_index_wbtest 把这个饱和值当契约钉住了 | 判据移到 Double 域：gather 与 embedding_gather 都改判 raw < 0.0 // raw >= limit.to_double() 后再转换，消息原样回引用户给的值，inf 由范围检查落网；删掉 gather |
| 111 | major | release | ir/exec.mbt 的属性转换（20 处 attr().to_int()）与 take_rows 的索引张量也先转换后判范围：程序直接 add_node 的图不经过 ints_of，2^32 的 stride 到下游是 2147483647，消息回引用户从未写过的数 | 新增 int_attr_value / attr_int 两个入口：先判 v != v.floor()、再判 Int32 范围、最后才 to_int，消息点名属性并原样回引；20 处调用点全部换过来，what 按上下文逐个取；int_val |
| 112 | major | release | accum 一族（train_epoch_accum / train_epoch_mse_accum / fit_validated_accum）缺 batch_size 判据：batch_size=0 被报成 micro_batch 8 exceeds batch_size 0，指向合法的默认值，真正越界的参数没被点名 | 三处都补 batch_size <= 0 判据并排在 micro_batch 判据之前（两个同时非法时先点名真正出错的参数）；与 batching/evaluate/confusion/regress 四处的既有判据对齐；docs/erro |
| 113 | major | REFACTOR | 占权重的层（Conv2d/Linear/BatchNorm2d/MHA embed_dim）构造期不判尺寸，kernel_size=0 会建出比输入更大的 bias 广播层 | 已修：nn/conv.mbt 补 Conv2d 五条构造判据、nn/linear.mbt 补两条、nn/norm.mbt 补 BatchNorm2d num_features、nn/attention.mbt 补 embed_dim；用例  |
| 114 | major | REFACTOR | 判据归责错位：TransformerBlock 的 embed_dim=0 被报成「ffn width」，heads 与 BatchNorm1d 的 num_features 由被委托的层报错 | 已修：nn/transformer.mbt 加 embed_dim 与 heads 两条（排在 ffn 宽度之前）、nn/batchnorm1d.mbt 加自己的 num_features 判据；用例 nn/ctor_blame_sprin |
| 115 | major | REFACTOR | SGD::new 不判 weight_decay：负值把权重推向增长（实测 1.0 一步变 1.5），Adam/AdamW/RMSprop 都已拒 | 已修：optim/sgd.mbt::SGD::new 补正向写法 !(weight_decay >= 0.0)，位置在 nesterov 之后与 Adam 顺序一致；用例 optim/sgd_weight_decay_sign_sprint |
| 116 | major | RELEASE | optimizer load_state_json 直接赋值 lr，绕过 require_close：payload lr=-0.5 让下一步反着走（1.0->1.5）、0.0 冻死、+inf 变 -Infinity | optim/state.mbt 新增 state_lr(obj) 判 lr>=0 且 <+inf（0 放行，cosine 的 min_lr=0 是合法终点），三处调用点换成它；用例 optim/lr_judgement_sprint173_ |
| 117 | major | RELEASE | 四个构造器与三个 set_learning_rate 的 lr 判据 !(lr > 0.0) 放过 +inf，接受无穷步长 | optim/groups.mbt 新增 judge_learning_rate(lr, what)：先 lr>0 保留原文，再 lr<+inf 报 must be finite，七处调用点全部换掉；用例 optim/lr_judgement |
| 118 | major | RELEASE | Adam 的 load_state_json 只 check_buffer_layout 不判 v 的值：v=-1 被接受，一步后参数变 NaN（RMSprop 的 square_avg 判了同一个量） | optim/state.mbt 新增 check_second_moment(buffers, key) 逐元素判负值，v 与 square_avg 共用，RMSprop 内联扫描删除且消息不变；用例 optim/state_second_ |
| 119 | major | RELEASE | train 的 peek_in 判 step < 0 与 epoch < 0：+inf 与任何超 2^31 的有限数被 to_int() 饱和成 2147483647，续训位置与全部调度器曲线静默错位 | train/training_state.mbt::peek_in 两个计数器改成 0 <= x < 2^31，负数沿用原句；用例 train/training_step_bounds_sprint175_wbtest.mbt 三条（inf |
| 120 | major | RELEASE | ReduceLROnPlateau 的 load_state_json 四个计数器只判 x < 0：+inf 与超 2^31 的有限数被 to_int() 饱和，bad 饱和让续训立刻降到 min_lr、cooldown_left/reductions 饱和让之后永不降档 | core/shape.mbt 新增 count_fits_int32（0 <= value <= numel_limit）；plateau 四个计数器各判一次，消息 plateau state records {what}={value}， |
| 121 | major | SPECIFY | conv2d / max_pool2d / avg_pool2d 各自把 kernel 越界判了两遍，两处 raise 同一句消息，第二道在算术上恒假（死守卫） | 已删三处第二道守卫（conv2d:53-55 / max_pool2d:236-238 / avg_pool2d:32-34），原处留注写明 padded_h-kh>=0 与 stride>0，用例 ops/pool_refusals_sp |
| 122 | major | SPECIFY | model_from_json_string 重复解析 graph.inputs，四条 raise 因 graph_from_json 先执行而永不可达，同一字段两套错误词汇 | 抽出 pub fn input_shapes_of（serialize.mbt），graph_from_json 与 model_from_json_string 共用；model.mbt 那条解析路径与四条消息一并删除；用例 ir/mod |
| 123 | major | VERIFY | deserialize 对 fingerprint 存在但非数字静默跳过，重排 data 后写一个字符串即可关闭 0.1.336 的重排检测 | format.mbt 的 fingerprint 非数字分支由 None => () 改为 raise（新消息 fingerprint is present but not a number…），并用两条断言钉住：字符串与 null 两种值 |
| 124 | major | VERIFY | S182 删 ops 侧死守卫时未全仓搜同模式，ir/shape_infer.mbt 仍留两份同句死守卫（max/avg pooling） | 删除 ir/shape_infer.mbt 的 MaxPool2d/AvgPool2d 两处第二道守卫（各留注释写明 k<=x[2]+stride>=1 ⇒ oh>=1 与它来自 S182 已删的 ops 侧）；infer_shapes 索 |
| 125 | major | pre-release | einsum的六条拒绝中,对角形式分支与label_in命中分支零覆盖,四条无测试守着 | 新增 ir/einsum_refusals_sprint186_wbtest.mbt（3 条测试 / 7 组断言）逐行钉住六条拒绝，并用一条 spec ij,jj->i 同时到达对角分支与 label_in 的命中分支；测试还断言尺寸检查先 |
| 126 | major | pre-release | confusion_matrix 的 classes 按批覆盖，批次间类别数变化时静默错位且无报错 | train/confusion.mbt 首批定宽，后续批次宽度不一致即 raise confusion_matrix class count changed between batches；用例覆盖双向（2→3、3→2）与同宽两批、单批；d |
| 127 | major | pre-release | core/shape.mbt 与 ops/util.mbt 各有一份走不到的 out_strides==0 分支，S181 只在 ops 侧留了注释而全仓搜因标识符改名漏了第二份 | 两处死分支一并删除并各留注写明算术（contiguous_strides 的 stride==0 蕴含某后继维为 0，进而 numel==0，外层循环不进入）；规则改写为「删守卫之后要搜的是算术不是行文」——线索形状是 contiguous |
| 128 | major | pre-release | fit_validated_accum 的 batch_size/micro_batch 三条判据零覆盖，是 batch_size 判据家族的第三份（S169、S182 各测过一份） | 新增 train/accum_validated_batch_sprint190_wbtest.mbt（3 条测试 / 7 组断言），逐行钉住 batch_size<=0（0 与 -3）、micro_batch<=0、micro_batch |
| 129 | major | pre-release | assert_ops_check 的失败分支结构不可达——它既是表的唯一来源又是断言者，而表全过，两条 detail 分支零覆盖 | 拆出 pub fn assert_op_checks(rows) 并让 assert_ops_check 委托它，失败行可注入、调用方可断言子集；新增 gradcheck/assert_ops_check_sprint191_wbtest. |
| 130 | major | pre-release | Dropout::new 用无种子的 chacha8()，两个 Dropout 层从同一随机流起点出发，遮罩逐位相同：dropout 的独立噪声在层间消失，正则化静默退化，无报错 | Dropout::new 加 seed~ 参数并与 Linear::new 同约定：seed >= 0 复现、默认 -1 用 -1 - fresh_id() 在负半轴派生新流（显式正 seed 撞不上）；tensor.seed_bytes  |
| 131 | major | src | 复合层用固定常数当默认种子：两个默认注意力逐位相同、seed=211 别名、顶端回绕让三子层同流 | 派生收进 nn/seed.mbt 的 sub_layer_anchor / sub_layer_seed，MHA 与 TransformerBlock 共用；规则：默认种子必须由 fresh_id 派生而非常数（chacha8 对任何负 s |
| 132 | major | RELEASE | LSTMCell/GRUCell 的默认种子也是固定常数 401/407（S199 同族第三、第四处）：两个默认单元逐位相同，seed=401/407 是默认值别名 | 已修：nn/lstm.mbt 与 nn/rnn.mbt 的 base 改由 nn/seed.mbt 的 sub_layer_anchor 派生（x_proj offset 0、h_proj offset 2），不再写 401/407 常数。 |
| 133 | major | RELEASE | topk 与 row_topk 对 NaN 的判定不一致且都不可用；docs/limits.md 写的「按索引顺序退化」没有任何输入能产生 | 已修：ops/topk.mbt 的插入排序与 train/topk.mbt 的 row_topk 都改成显式判 NaN（NaN 是最大值，largest 真排最前、假排最后，多个 NaN 之间保留低索引在前），与 max/argmax 口径 |
| 134 | major | VERIFY | 同一判据两张表：shape_infer 九处属性读取仍是裸 to_int()，max_pool2d kernel=2.5 装载即过、执行才拒，reshape 目标 2.5 被截成 2 后报成元素数不对 | 判据移入 ir/attr.mbt 由执行与推断共用；shape_infer 九处改走 attr_int/int_attr_value，dim_of 加 what；permute 判定次序对齐；新增用例 ir/shape_infer_attr |
| 135 | major | VERIFY | narrow 的上界 start+length 在 Int32 里回绕，两侧抄同一句因而一起放行，执行侧越界读是 panic 而非 TorchError | 已修：ops/index.mbt 与 ir/shape_infer.mbt 都把上界算在 Int64（end = start + length），越界即拒，消息里的 {end} 是真值 2147483648。用例钉住：ir/narrow_r |
| 136 | major | GATE | check_errors 反向核对只扫以 raise 开头的新增行，改消息字面量时 checked=0，门绿但没看（三层原因互相依赖） | 已修：scripts/check_errors.mjs 改为按 raise 语句扫描（上下文行可开头、括号平衡先剥字符串、diff 取 --unified=3）。检查器自检新增三条探针（上下文头+新增消息/删除消息/带括号跨行）并进 all |
| 137 | major | S235 | GRUCell 前向的门切片位置无判据: 2*hidden 改成 2/hidden 存活; 既有用例只问形状/动过/零状态等价/四参数有梯度, 从未读具体数值 | 已补用例 nn/gru_reference_sprint235_wbtest.mbt 两条 (手写参考实现逐元素对 + 三片切片互不相同), 破坏 :89 与 :90 各一点名 :22, 复扫 rnn 6/6 |
| 138 | major | RELEASE | tag 被 force 移动后 Release 工作流不幂等：GitHub Release 步骤 409 直接红，后面 publish/install 全 skip | release.yml 的 Create release with evidence 改成幂等：gh release view 成功则 gh release upload --clobber 覆盖三份证据并 edit 标题，失败才 crea |
| 139 | minor | DISCOVER | docs/errors.md 的校验是单向的：源码新增报错不会让门禁变红 | （未写处置） |
| 140 | minor | VERIFY | 反向门禁首版正则只认 raise @core.X(，core/ 内部不带限定的 raise 漏检（负例 rc 仍为 0） | （未写处置） |
| 141 | minor | VERIFY | 覆盖率报告在源码行数变化后会报 counter length mismatch，必须先 moon clean | （未写处置） |
| 142 | minor | SPECIFY | select/masked_fill 要求掩码与数据同 dtype，BOOL 掩码被拒，但这一边界此前没有任何文档或测试 | （未写处置） |
| 143 | minor | RETRO | 事后复盘.py 不读 issues.jsonl 的 status 字段：已关闭的历史问题仍被计入「阻断自我迭代」 | （未写处置） |
| 144 | minor | VERIFY | 新增 raise 文案未进 docs/errors.md，errors-gate@2 反向门先红 | （未写处置） |
| 145 | minor | VERIFY | PC-3 在本机连续复跑时抖动：每次跑出不同的 1.4–1.8x 违约项，且包含 exp/log/randn/图编译等本轮未改动路径 | （未写处置） |
| 146 | minor | VERIFY | PC-3 的绝对值基线没有机器状态前置条件，连续三轮整体 1.6–2.0x 超标 | 整机负载不再影响单项判定：PC-3 新门禁先算可判项 r 的中位漂移，超 reference_drift_max_ratio 阈值 1.15 且项数达 8 时剥离漂移只看单项超 1.35 的项，无则记 machine-slow 不可判定；回 |
| 147 | minor | VERIFY | uniform 是唯一不带 device~ 的构造器（rand / randn / zeros / full 都带） | （未写处置） |
| 148 | minor | VERIFY | PC-3 单指标抖动仍可越线（本轮首次 1.47x，重测 1.03x），基线绝对值的机器状态前置未解决 | 单项抖动在整机同向漂移下不再越线判红：新门禁拿中位漂移做基线剥离，只有相对漂移仍超 1.35 阈值才判回归；回归用例 driftQuietOk 与 driftOutlierCaught 覆盖 1.12x 不报与 2.00x 仍报 |
| 149 | minor | DISCOVER | 「已由测试与文档钉住」被当成「有意设计」的口径过宽：S70 的 copy 就是被钉住的错误语义 | （未写处置） |
| 150 | minor | VERIFY | 性能门禁在本机已到「同一份代码一会儿红一会儿绿」的程度：五次复跑两档全绿只有一次 | （未写处置） |
| 151 | minor | DISCOVER | 同一形状的外部写入点只剩 Embedding::load_table 一处绕过 cast_value（best/sweep 的快照回写已在 0.1.227 修） | 确认行为正确而非未修：weight.dtype 只可能是 F32（Embedding::new 用 uniform 默认 dtype，nn/embedding_table_dtype_sprint88_wbtest.mbt 断言 emb.t |
| 152 | minor | DISCOVER | numerics 的精度 docstring 是「~」口径，实测略超（approx_exp 1.58e-7 vs 声称 ~1.2e-7；fast_tanh 6.04e-8 vs ~5e-8） | （未写处置） |
| 153 | minor | RETRO | 四个训练驱动入口用 ignore(clip_grad_norm(...)) 丢弃返回的范数，修复后爆炸批次会让权重变 ±inf（此前是 NaN），无人按范数决定丢步 | （未写处置） |
| 154 | minor | GREEN | batches 在两个 epoch 驱动里报批数、在两个 accum 驱动里报步数，docstring 却统一写「optimizer steps taken」 | （未写处置） |
| 155 | minor | GREEN | ZeroGrads 在有动量或 Adam 状态时的实际位移只有文档说明，没有测试钉住 | （未写处置） |
| 156 | minor | GREEN | 文档把一个没实现的行为当成事实写了一版：`ZeroGrads` 的「动量照常衰减」在 0.1.223 里不成立，还进了 limits/usage/acceptance 三处 | （未写处置） |
| 157 | minor | DISCOVER | 三条精度声明两条偏乐观、一条把同伴说好了两个数量级；旁边的测试只检到 1e-6、网格步长 0.23 | （未写处置） |
| 158 | minor | DISCOVER | BatchNorm2d 把有偏方差折进 running_var：eval 态激活被放大 sqrt(count/(count-1))，count=2 时 41% | （未写处置） |
| 159 | minor | GREEN | 3 份测试把旧的有偏口径钉在断言里（5.25 / 2.5 / 3.25 / (2/3)^0.5），修实现时必须逐条改到无偏值 | （未写处置） |
| 160 | minor | DISCOVER | 快照回写按 numel 校验，而两处 docstring 写的是形状：[2,3] 的快照能写进 [3,2] 的参数 | （未写处置） |
| 161 | minor | GREEN | 改口径时一条既有断言跟着红：sprint-46 的 anchor 拒绝消息钉的是“covers 4 values but the model has 6” | （未写处置） |
| 162 | minor | DISCOVER | cross_entropy / nll_loss 对截断后的整数做范围检查：1.5 成第 1 类、-0.5 与 NaN 成第 0 类且不报错 | （未写处置） |
| 163 | minor | VERIFY | 新增 raise 消息没写进 docs/errors.md，errors 门（errors-gate@2）第一次 rc=1 | （未写处置） |
| 164 | minor | VERIFY | PC-3 第一批在 39% 负载上红了两项、降负载后第二批全绿：绝对基线仍缺机器状态前置条件 | 整机负载不再影响单项判定：PC-3 新门禁先算可判项 r 的中位漂移，超 reference_drift_max_ratio 阈值 1.15 且项数达 8 时剥离漂移只看单项超 1.35 的项，无则记 machine-slow 不可判定；回 |
| 165 | minor | GREEN | 整性检查先于范围检查，两条新用例的期望句子要跟着改（-0.5 报 "is not an integer" 而非 "outside"） | （未写处置） |
| 166 | minor | DISCOVER | train 侧读标签仍是 to_int 直读：targets_i32 / accuracy / top_k_accuracy 与损失的口径不一致 | （未写处置） |
| 167 | minor | VERIFY | check_errors 看不见以插值开头的错误消息（`"\\{what} target class …"` 的静态前缀长度为 0） | （未写处置） |
| 168 | minor | RETRO | `.csiv` 的文本文件在 ledger 提交之后被整份改成 LF，下一次 diff 变成 577/721 行全翻转 | 台账文本已按 LF 归一（.csiv/issues.jsonl 实测 crlf=0 / lf=219，state.json 同样 crlf=0），.gitattributes 已把全仓钉成 LF，check_eol 正式跑 562 文件 p |
| 169 | minor | GREEN | 空批把 0.0/0.0 = NaN 折进 running_mean，running_var 却一点没动（S77 count == 1 的上一格） | （未写处置） |
| 170 | minor | DISCOVER | update_running 是 pub，单独调用时传 rank < 4 的张量仍会越界读 shape[3] | （未写处置） |
| 171 | minor | DISCOVER | ops.batch_norm 对 N = 0 仍算出 NaN，只是落在空输出缓冲里没被写——空批在 ops 层没有明确口径 | 空批语义钉成回归：ops/batch_norm_empty_batch_sprint151_wbtest.mbt 三条用例（N=0 / H=0 / W=0 三形状返回同形状空张量、空批 backward 后 gamma/beta 梯度为 0 |
| 172 | minor | GREEN | BatchNorm2d::new 的两个超参没有值域：momentum 越界即外推发散、eps 为负让根号变虚数 | （未写处置） |
| 173 | minor | RELEASE | eps 的值域只剩 ops 层入口没查：LayerNorm / GroupNorm 已于 0.1.234 收口 | （未写处置） |
| 174 | minor | DISCOVER | SGD / RMSprop 的 momentum 校验写成 `m < 0.0 // m >= 1.0`，NaN 两侧比较都为假 → 被放过（0.1.232 已修） | （未写处置） |
| 175 | minor | GREEN | 优化器包的 12 处区间判断都是「越界才报错」，NaN 与任何数比较都为假 → 一路放行 | （未写处置） |
| 176 | minor | GREEN | 「越界才报错」在 optim 之包外还剩六处：dropout、调度器 base/gamma、plateau、groups、arange.step、early_stop | （未写处置） |
| 177 | minor | DISCOVER | arange 的 start = NaN 与 step = +inf 仍静默返回空张量，没说要不要拒 | 同上：arange start/end/step 三条有限性断言，测试见 tensor/arange_nonfinite_sprint153_wbtest.mbt（非有限 start/end/step 各一组，旧实现在这三组上全部返回空张量 |
| 178 | minor | GREEN | 两个归一化层的 eps 完全没有值域，LayerNorm 的 normalized_shape 也没有下限 | （未写处置） |
| 179 | minor | RELEASE | eps = +inf 在两个归一化层里静默返回全 0，而门禁只挡了负值与 NaN | （未写处置） |
| 180 | minor | VERIFY | PC-3 第一批单项假红（native/plan DP 1.53×），重采第二批即全绿——S80 那条 open 的又一例 | 整机负载不再影响单项判定：PC-3 新门禁先算可判项 r 的中位漂移，超 reference_drift_max_ratio 阈值 1.15 且项数达 8 时剥离漂移只看单项超 1.35 的项，无则记 machine-slow 不可判定；回 |
| 181 | minor | DISCOVER | Embedding::load_table 只比形状不比 dtype：i32/i64/bool 表被当成向量装进 f32 权重 | S88 已修：nn/embedding_table_dtype_sprint88_wbtest.mbt 断言 i32/i64/bool 表按 dtype 装载、不被当成 f32 向量；本条属台账滞后，关闭时不改代码。关闭原因标注更正：S21 |
| 182 | minor | DISCOVER | BatchNorm2d::apply 的 eval 分支不查秩：rank-2 [2,2] 被广播成 [1,2,2,2] 的 8 元素输出，形状翻倍却不报错 | （未写处置） |
| 183 | minor | DISCOVER | train.save 的 lr 不查非有限：写出 "lr":"NaN" / "Infinity" 的检查点，peek 自己读不回来 | （未写处置） |
| 184 | minor | RETRO | docs/architecture.md 的 nn 段落错落在 train 行：S88/S89 追加的 4 项说明写进了错误的包 | （未写处置） |
| 185 | minor | RETRO | Skill 1.4.5 的 scripts/事后复盘.py 不读 status：把 issues.jsonl 全部历史行都算成未关闭，blocking 被历史 blocker 置真 | （未写处置） |
| 186 | minor | DISCOVER | docs/ci.md 把 PC-2 的阈值写成「wasm 相对 native 劣化 > 4×」，门禁实际读基线里的 5.0×，照文档核验会算错 | （未写处置） |
| 187 | minor | GREEN | 跨后端门限 0.5 ms 在 `--record` 的 filter 与基线字段 `cross_backend_min_native_ms` 各写一次，改一处就分裂成两套口径 | （未写处置） |
| 188 | minor | DISCOVER | PC-3 的基线记了机器身份（env.cpu / cores），判定时却从不比对：reference 档换台机器跑，CPU 差异会被整片判成回归，报告里一行字都没有 | （未写处置） |
| 189 | minor | INIT | 0.1 同步门报 `status=failed`：本地 Skill 1.4.10 高于远端 1.4.9，但 `skillhub publish` 因未登录被拒 | （未写处置） |
| 190 | minor | INIT | 发布卡点的根因不是缺 key：PATH 上的 `skillhub` 是第三个项目（v1k22/skillhub-registry 0.1.0），只有 info/list/pull/search/show/validate，没有 login/publish | （未写处置） |
| 191 | minor | VERIFY | S80 记的「check_errors 看不见以插值开头的错误消息」本轮关闭：真正的口径是「前缀太短」，比原记录严重（71→193 条，取决于扫描口径） | （未写处置） |
| 192 | minor | VERIFY | docs/ci.md 的脚本表只列了 4 道门，漏掉 7 道 | （未写处置） |
| 193 | minor | RELEASE | 变更记录 1.4.30 节正文被占位符顶掉，留下 `PLACEHOLDER_NOT_USED，` 半句 | （未写处置） |
| 194 | minor | RELEASE | bump_version.mjs 只搬两处版本引用，torch.mbt 的 VERSION 常量与 docs/usage.md 的版本标注每次都要手工补 | TARGETS 扩到四处（moon.mod / README.mbt.md / torch.mbt 的 pub const VERSION / docs/usage.md）并各带 current() 提取器，三分 changed / ali |
| 195 | minor | RELEASE | bump_version.mjs 只搬两处版本引用就报成功（rc=0），torch.mbt 与 docs/usage.md 仍停在旧版本 | TARGETS 扩到四处（moon.mod / README.mbt.md / torch.mbt 的 pub const VERSION / docs/usage.md）并各带 current() 提取器，三分 changed / ali |
| 196 | minor | RETRO | 台账脚本在 Windows 上 write_text 默认按 os.linesep 翻译：关一条问题把整本 issues.jsonl 从 LF 改成 CRLF | 关闭问题.py 1 处 + 事后复盘.py 4 处 write_text 全部加 newline="\n"；复跑事后复盘验证 复盘报告.md / 复盘报告-S112.md / issues.json / state.json / issue |
| 197 | minor | VERIFY | CI 对 quality_gate.ps1 的唯一引用是一句注释：剥掉注释后真调用为 0，这面自称 CI 镜像的镜子 CI 从来没跑过 | R6 判据：stripYamlComments() 剥掉 YAML 注释后在 ci.yml 里找 quality_gate.ps1，找不到即 ok=false；ci.yml 新增 local-mirror job 真跑 -QualityOn |
| 198 | minor | VERIFY | 发布门不认工作区：核完版本号/tag 名/文档版本三个字符串就绿，脏工作区下 --tag 仍 ok:true——而 moon publish 打的是磁盘文件、tag 指 commit | 新增 inspectVcs() 纯函数 + readVcs(tag)：带 --tag 时要求 git status --porcelain -uno 为空、tag 存在且 merge-base --is-ancestor tag HEAD  |
| 199 | minor | VERIFY | 发布链路是一张更短的清单：release.yml 是唯一会 moon publish 的工作流，却只跑 1 道门、不跑 --verify-gates，12 道门里另外 11 道的自检在发布链路上一次都没跑 | check_local_mirror.mjs 新增 R7 publishersWithoutVerifyGates()：扫 .github/workflows 下所有 yml，剥注释后含 moon publish 的必须含 --verify |
| 200 | minor | VERIFY | 发布证据是兜出来的：release.yml 三条证据命令（bench x2 + memcheck）全带 // true，失败也绿，报错文本被当成证据挂上 GitHub Release；且从无 test -s 断言 | check_local_mirror.mjs 新增 R8 evidenceNeverFails(workflows)：被 gh release create 归档的文件，其生产行不许带 // true（进 swallowedEvidence |
| 201 | minor | VERIFY | 证据断言只核非空与行数下限，不核形貌：五行报错堆栈也能过 Assert evidence is real；新增第十三道门 check_release_evidence 要求标题行与计量单位 | 新增第十三道门 scripts/check_release_evidence.mjs（release-evidence@1）：E1 按文件名认已登记形貌、没登记直接红；E2 标题行；E3 计量单位（bench 8 行 ms/iter + 1 |
| 202 | minor | VERIFY | --record 不看 profile：在 --profile=ci 档上录基线 rc=0，把「不该比绝对值」的测量写成 reference 判据，且 env.cpu 落成 unknown 使 PC-3 的跨机 skip 失效 | check_perf_commit.mjs 在 main() 读任何文件之前加早退判据：--record 与 --profile=ci 同时出现即退出 2、error record-not-in-ci，stderr 写明「一份不该比绝对值的 |
| 203 | minor | VERIFY | --record 的 env 不真去问机器：不传 --cpu/--cores 时录出 cpu unknown / cores 0 的基线，而同一文件的判定侧 hostFingerprint 早已真问 os.cpus()；unknown 在 describeHostMismatch 里等于「比不出来照判」 | 修 check_perf_commit 录制侧复用 hostFingerprint 并加 record-needs-cpu 拒绝；新增 7 条自检用例 recordCpuProbed/recordCoresProbed/blankCpuIg |
| 204 | minor | VERIFY | 发布门的 vcs.dirty 不区分代码与过程文件：只改 .csiv 台账也会被判决为工作区不干净，与 SKILL 要求发现问题立刻落盘 issues.jsonl 在每次发布前必然对撞，逼出两次台账提交 | inspectVcs 分出 dirtyProcess：新增 PROCESS_PREFIXES/porcelainPath/splitProcessDirty，只对 code 报问题，报告带 vcsProcessOnly；新增 6 条自检用例 |
| 205 | minor | VERIFY | --auto-bump 只挂在 local <= remote 一条分支上，local > remote 时报 same-version-different-content 却不读该参数，note 还建议去加 --auto-bump patch：建议与执行断开 | bump_version 增加 apply 参数使 --dry-run 不落盘；新增 bump_then_publish 统一四处升版路径（publish 的 local>remote 与 local<=remote、auto 的两处 sa |
| 206 | minor | VERIFY | quality_gate.ps1 把只打印的 moon version --all 包成 Invoke-Step，进了 passed steps 计数；一步什么都没验却让 24 这个数多了一 | 移出 Invoke-Step 改为 info only 打印；汇总改为 passed steps N / N；新增镜像规则 R9 nonAssertingSteps 与 3 条自检用例钉住（合成样本点名、真实文件不误报、步骤数下限） |
| 207 | minor | VERIFY | 发布门只查 tagIsAncestor，tag 之后再有源码提交照样绿；而 release.yml 四个 job 都 ref: tag、构建的是 tag 那份，与本地 moon publish 的磁盘代码不是同一份 | readVcs 新增 commitsAfter 与 commitsAfterAny（rev-list --count 排除 .csiv），inspectVcs 对 commitsAfter>0 报两条路发出两份；报告加 commitsAft |
| 208 | minor | RETRO | S120 归档首行无任务号，归档归属不可从内容核实 | 把 S120 归档首行补成任务号，101203 变 101198 字节仅 1 行差异；由新增判据 ledgerArchiveProblems 抓出，钉住用例为 self-test 的 untitledCaught 断言，该断言要求首行缺任务 |
| 209 | minor | RETRO | 中位数判据在少于 8 项时会把单项回归读成整机漂移 | 加 DRIFT_MIN_ITEMS 下限 8，样本不足时不许走漂移分支照常逐项判；钉住用例为 self-test 的 driftNeedsSamples 断言，2 项里 1 项慢 1.5x 必须判红且 skipped 为假 |
| 210 | minor | RETRO | 修一类缺陷时只修报出来的四门，扫全门才发现 check_bench / check_release_evidence 漏网 | 本条已沉淀为规则：修「参数被静默忽略」这类缺陷必须枚举全部 check_*.mjs 入口（本轮十三门逐一 --self-test a 复核），并在 docs/ci.md 与该门禁段落写明该口径；新增门按 rejectSelfTestMixi |
| 211 | minor | RETRO | S141 的 argv 契约只铺到门没铺到工具：TOOL_SELF_TESTS 在另一套清单里，同族缺陷无判据 | 沉淀为规则：修「入口的参数契约」时入口集合按「能不能接受命令行」枚举——scripts/check_*.mjs ∪ TOOL_SELF_TESTS，不能按文件名像不像门枚举；本轮把 bump_version 接入 argv 与混用拒绝，do |
| 212 | minor | RETRO | 前两轮围着「已出过事的那一类」扫，换成「按 SPEC 枚举每门每个能力参数」才一次扫净 | 沉淀为规则：修「参数被静默忽略」类缺陷时，枚举单位是「该入口认识的每一个参数 × 该入口的每一种模式」，不是文件名/参数位置；docs/ci.md 的覆盖口径改为条件式「凡有 --self-test 又有其它能力参数的门全部接入」，并写明三 |
| 213 | minor | VERIFY | 给自检输出加非布尔字段会打红 every(v === true) 算出的 ok：check_convbench 实测 | check_convbench 的 ok 过滤名单补 mixingProbes 并加注释；规则入库：给自检输出加字段前先看 ok 怎么算，every(v === true) 会把诊断字段判成失败；用例由该门自检 itself 钉住（mixi |
| 214 | minor | RETRO | 当轮能看见的不一致被写进 deferred，下一轮第一件事就是回来补上一轮的洞 | 规则入库：deferred 只收「受外部条件阻挡、现在做不了」的条目；写之前先问「下一轮修需要什么现在拿不到的东西」，答不上来就同一轮对齐。本轮已把该条从 deferred 移出并当轮修完（0.1.301），用例即两条工具侧通路实测 |
| 215 | minor | VERIFY | 新门第一版读工作区换行：core.autocrlf 下 40+ 正常文件被判红 | 扫描改读 git ls-files --eol 的 i/ 状态；--fix 复查改字节判据（索引要 git add 才变）；用例 verdictOfIndex 五种输入 + parseEolListing 解析 + fixRewrote/f |
| 216 | minor | VERIFY | git checkout -- . 抹掉未提交改动（本轮第二次踩） | 规则：负向验证与还原一律用 shutil.copyfile 备份 + shutil.move 还原，禁用 git checkout -- <path>；写入 roadmap S68n 与复盘报告，作为第二次踩坑的强制纪律 |
| 217 | minor | RELEASE | tags.py release 重跑会插入重复行且新行落在表中间 | 规则：release 后必须立刻跑顺序修正脚本并核对 0.1.X 行唯一；复盘记录；下次把 tags.py 的插入锚点改为「上一版本行」而不是硬编码 0.1.298 |
| 218 | minor | RELEASE | tags.py release 的插入锚点硬编码 0.1.298，新版本总落在表中间 | tags.py 的 release 改为按版本号排序插入，不再依赖 0.1.298 锚点；本轮 0.1.307 插入后 check_release_tags 正式跑 problems=[] 且 next 正确推进到 0.1.308 |
| 219 | minor | gate | check_release_ready 的自检把工具数量写死成 1：加第二个带自检的工具即 inventoryOk=false、整门 rc=1 | 改成 inv.tools?.count === TOOL_SELF_TESTS.length；三处 inspectToolCoverage 注入样本显式传 tools:[bump_version.mjs]；check_release_rea |
| 220 | minor | create | arange 的 start/end 从未要求有限：非有限值让长度为 0，成功返回空张量，与空区间不可区分 | arange 增加三条判据（start/end 用 is_nan/is_inf，step 补 is_inf），文案 arange start/end/step must be finite；tensor/arange_nonfinite_s |
| 221 | minor | process | 13 条 deprecated_syntax 警告（匿名 fn 调 raising 函数未标 raise）：三条判据全绿而它一条不少，将来会一次性变成编译错误 | 用例与门禁双固化：三轮 wbtest 的匿名 fn 补 raise（接收侧类型放宽为 () -> Tensor raise）；新增 scripts/check_deprecated_syntax.mjs（deprecated-syntax- |
| 222 | minor | release | conv2d 负 padding 被下游误诊成 kernel larger than padded input：用户去查 kernel，真错在 padding 符号 | 规则与用例固化：conv.mbt 在参数行加 padding < 0 判据抛 conv2d padding must not be negative；docs/errors.md 登记该消息；回归用例 ops/conv_padding_si |
| 223 | minor | RELEASE | quality_gate -QualityOnly 必须在 bump_version 之前跑，AGENTS.md 只写了「发版前」没写位置 | 未修，登记为流程缺口：AGENTS.md 的 Tooling 段已写明「发版前跑 quality_gate.ps1」，但未写明「在 bump_version.mjs 之前」；本轮实测 bump 后跑必红两项（mbti drift 需要 .m |
| 224 | minor | RELEASE | 把错误消息收进 helper 会让 docs/errors.md 登记的实现位置失效（check_errors 判「文档行的第一条路径里要有消息原文」） | docs/errors.md 把 SGD/Adam/RMSprop 三行合并成参数化行 {what} learning rate must be positive（位置改 optim/groups.mbt），并新增 finite 与 opt |
| 225 | minor | RELEASE | 三个 optimizer 的 steps 判据只有 steps < 0.0：1e999 被接受，inf.to_int() 饱和成 2147483647，偏差修正恒为 1 | optim/state.mbt 新增 state_steps(obj)：0 <= steps < 2^31，否则 optimizer state records {steps} steps；用例 optim/state_second_mom |
| 226 | minor | RELEASE | 第一版的 finite 判据撞了 S64 的规格（nonfinite_state_wbtest 两条），说明判据的边界该画在符号而不是有限性上 | 判据只画在符号上（check_second_moment），不判有限性；用例 optim/state_second_moment_sprint174_wbtest.mbt 第 4 条正面钉住 v=inf 仍可读且续训后参数不动，规则写进 . |
| 227 | minor | RELEASE | S174 修 optim 的 steps 时没有反扫「谁还在用同一个 to_int() 转换」——train 的 step/epoch 是同形状，晚一轮才修 | 规则固化：同族对照要在修完之后再扫一遍「谁还在用同一个转换」，写进 .csiv/evid/S175-training-counters.md 第六节；本轮据此找到 train 的 step/epoch 并一次修掉，用例 training_s |
| 228 | minor | RELEASE | 同一个 to_int() 上界判据写了三次字面量 2147483648.0 才被抽成 core.count_fits_int32（0.1.330 / 0.1.331 / 0.1.332） | 抽成 core 的 pub fn count_fits_int32，判据上界复用已有的 numel_limit，三处调用点全部换掉；函数注释写明 to_int() 饱和不报错与三个受害者的版本号，core/shape.mbt 成为唯一需要读 |
| 229 | minor | RELEASE | 第一版把 plateau 的负数情形也并进新消息，撞了 state_payload_sprint32_wbtest:206 钉住的 IoError 与原句（两种坏形状该分开） | 分两层：负数保留 plateau state records a negative counter（IoError，0.1.32 起），超范围用新句 plateau state records {what}={value}（InvalidA |
| 230 | minor | S177 | core.count_fits_int32 只判范围不判整数性：小数计数器被 to_int() 静默截断 | 判据补第三段 value == value.floor()，三个读取点一行未改；用例 core/count_int32_sprint177_wbtest.mbt 判据表 + optim/fractional_counter_sprint17 |
| 231 | minor | S177 | 优化器 steps=1.9 被接受并读回第 1 步，写回 JSON 时小数已抹平 | 同一判据修复覆盖，state_steps 走 count_fits_int32；用例 optim/fractional_counter_sprint177_wbtest.mbt 第 1 条（小数被拒且 steps 未动、紧跟整数仍能加载） |
| 232 | minor | S177 | 续训 step=0.5 / epoch 小数被接受并截断，学习率曲线按错位置计算 | 同一判据修复覆盖，state_steps 走 count_fits_int32；用例 optim/fractional_counter_sprint177_wbtest.mbt 第 1 条（小数被拒且 steps 未动、紧跟整数仍能加载） |
| 233 | minor | S177 | plateau 四计数器 seen=2.7 被接受并读回 2，bad 与 patience 比较晚一档 | 同一判据修复覆盖，state_steps 走 count_fits_int32；用例 optim/fractional_counter_sprint177_wbtest.mbt 第 1 条（小数被拒且 steps 未动、紧跟整数仍能加载） |
| 234 | minor | S178 | 张量文档 shape 项接受小数：2.5 截断成 2 后与 data 长度吻合，checksum 只看 data 测不到 | shape 项补整数性判据 n != n.floor()，符号与乘积仍交 numel 原句；用例 tensor/shape_integer_sprint178_wbtest.mbt 3 条（小数拒且整数版仍加载 / 多轴 / 负维度原句）， |
| 235 | minor | S179 | 张量文档 data 项与其 dtype 矛盾：i32/i64 小数、bool 非 0/1 被 cast_value 静默改写，checksum 求和看不见 | 非浮点 dtype 下用 cast_value(n) != n 判不可表示；用例 tensor/dtype_repr_sprint179_wbtest.mbt 4 条（三 dtype / 保住和的截断 / round trip / f32  |
| 236 | minor | S180 | checksum 是求和，张量文档重排与等和替换都能通过校验（[1,2] 与 [2,1] 同为 3） | 追加位置加权 fingerprint 字段，存在才判、缺失跳过以兼容旧文档；用例 tensor/fingerprint_sprint180_wbtest.mbt 4 条（重排 / 等和替换 / 往返 / 旧文档） |
| 237 | minor | pre-release | seed_bytes 把 seed 折叠成 seed % 1e8，导致 seed=1 与 seed=100000001 共享同一 ChaCha8 流；折叠没换来定长（补点已经定长），只丢掉高位可区分性 | 删除折叠：seed_bytes 写整个 Int32，十进制单射，最宽 11 字符 + 前缀 12 = 23 <= 32；pad 从 mut 变 let，pad<0 clamp 一并删除（for 0..<pad 负上界迭代零次，从未改变结果） |
| 238 | minor | pre-release | fit(seed=) 只决定批序，不进模型：模型含无种子 Dropout 时两次运行权重分叉，「seed 固定即可复现」的隐含承诺不成立；S193 之前被「所有 Dropout 共享固定流」的缺陷掩盖 | 契约化而非改行为：fit 的 docstring、usage.md 训练段、limits.md 训练语义表三处写明 seed 只管批序，重放模型需给随机层带种子（Dropout::new(p, seed=) 与 Linear::new 同约 |
| 239 | minor | docs-truth | 已知边界登记表两处与代码不一致（分支已删、同臂重复登记） | 两处台账已校正：broadcast_index_map 的零 stride 分支改为「已消除」并写明 S189 的算术理由（零 stride 蕴含 numel==0），clip_grad_norm_per_param 的重复登记合并为一行、 |
| 240 | minor | docs-truth | limits.md 三条落伍：pool/conv 输出下界 S182 已删仍写保留，Init 不可达理由误称三种取值 | 三条已校正：pool 与 conv 的输出下界改「已消除」并写明 S182 删的是哪一道、两处算术已拆开写；初始化器 None 分支的不可达理由改写为真实路径（7 个变体，进入前已吃掉 Zeros/Normal）。规则：这条规则在 S195 |
| 241 | minor | docs-truth | equal_mask 的防御 catch 消息为 "unreachable"，零信息且不在错误表里 | 文案改为 equal_mask could not materialise {n} output values: {e.to_str()}，并登记进 docs/errors.md，check_errors 的 reverse.checked |
| 242 | minor | docs-truth | limits.md 第 111/112 行仍写「不可达」，而守卫在 0.1.345（S185）已删 | 两条已改「（已消除）」并写明版本（0.1.345 / S185），同时补了一句更重要的区别：ops 侧同一算术是 0.1.335（S182）删的，形状推断侧 0.1.345 才删，隔十个版本。沉淀为门禁：limits-gate@2 要求标「 |
| 243 | minor | src | Linear/Conv2d 的 bias 种子在 seed=Int32::max 回绕成哨兵，bias 静默退化为未播种固定流 | 新增 bias_seed_of 在 Int64 里派生（溢出落 0，无新别名），Linear 与 Conv2d 都改用它。用例 nn/seed_derive_sprint198_wbtest.mbt 2 条 / 10 组断言，含「非负输入必 |
| 244 | minor | RELEASE | 新增门禁要改三处（脚本表 / ci.yml self-test / mixingProbes）散落在三条元门禁里，只在红了之后才知道缺哪一处 | 已在 docs/ci.md 第 5 节脚本表前加「新增一道门要改三处」清单（脚本表加一行 / ci.yml 显式跑 --self-test / self-test JSON 声明 mixingProbes，并给出照着抄后跑 check_re |
| 245 | minor | RELEASE | train/probe_s188_control_wbtest.mbt 只 println 零断言，躺了十三个版本，把测试总数抬高 1（假绿） | 已修：删除该文件（1347 → 1346，减的是那条假用例）。规则沉淀为门禁 scripts/check_probe_tests.mjs（probe-tests-gate@1）：判据「打印了且一个断言都没有」，自检 5 条样本要求恰好抓 1 |
| 246 | minor | DOC | docs/roadmap.md 的设计过程止于 0.1.309，0.1.52-0.1.147 与 0.1.310-0.1.358 共 145 版无出处 | 补全 docs/roadmap.md：新增 Phase 0.5（0.1.52-0.1.147，96 行表）+ Phase 7/8/9/10（0.1.310-0.1.358 全 49 版，按族分组），顶部版本号改 0.1.358；规则：每次发 |
| 247 | minor | GATE | 判据的单一出处只写进了文档：ir/ 下裸 to_int() 读属性没有任何检查器，修好一处无法证明只此一处 | 新增第十六道门（检查器）check_attr_int_reads.mjs：R1 禁止 ir/ 生产代码出现 attr(...).to_int()/attrs[...].to_int()（逐处点名行号与原文），R2 要求 ir/attr.mb |
| 248 | minor | VERIFY | conv2d 的 padding/输出尺寸/词句/错误类型在装载校验与执行两条路两套判据（0.1.312/0.1.317 只修执行侧），负 padding 装载期被放行、huge padding 原因被掉包成 kernel larger | 已修：ir/shape_infer.mbt 的 Conv2d 分支补齐 padding<0 判据、输出尺寸 Int64 逐步乘越限即停、四句文案与错误类型对齐 ops/conv.mbt。用例钉住：ir/conv2d_infer_parity |
| 249 | minor | VERIFY | pad 的单轴上限 numel_cap 只有执行侧在判（0.1.312 只修 ops/pad.mbt），推断侧 Int32 回绕后接受并返回负数轴长 | 已修：ir/shape_infer.mbt 的 Pad 分支把单轴和抬到 Int64、越 numel_cap 即拒，文案取 ops/pad.mbt 原句。用例钉住：ir/pad_cap_infer_parity_sprint208_wbte |
| 250 | minor | GREEN | core.numel 的上限判据在边界处没有断言：变异 <= → < 存活，[2147483647, 2] 会被当成合法并返回 2147483647 | S211 新增 core/numel_cap_edge_sprint211_wbtest.mbt（3 例）：[2147483647] 与 [2147483647,1] 合法、[2147483647,2] 必须报 needs 42949672 |
| 251 | minor | GREEN | 两个日程器的 epoch<=0 早退没有断言：变异成 < 后 CosineAnnealingLR 的 lr(0) 比 base 差 1 ulp（ExponentialLR 那条是等价变异体） | S213 新增 optim/scheduler_epoch_zero_sprint213_wbtest.mbt：两组实测 1-ulp 对（一偏大、一偏小）断言 lr(0) 逐位等于 base，负 epoch 同口径，另加两条「过了 0 必须 |
| 252 | minor | test | Dropout 的 seed=0 没有断言：>= 改成 > 后 191 条 nn 用例全绿 | nn/dropout_seed_zero_sprint215_wbtest.mbt 两条：seed=0 两次构造逐位复现 + 与无种子十次里至少九次不同；定向破坏 >= -> > 后 rc=2 打出「seed=0 没有复现」，还原 SHA2 |
| 253 | minor | test | LSTMCell 的门序（[i;f;g;o] 的 2*hidden / 3*hidden 切片）没有数值判据：改成 / 后 193 条 nn 用例仍绿 | nn/lstm_gate_layout_sprint216_wbtest.mbt 两条解析值用例：输入通路与 h_proj 通路各放 100/200 探针，用 sigmoid(200)==1、tanh(100)==1 让四个门的 (c,h) |
| 254 | minor | test | Conv2d 的 fan_out 只在非默认初始化下出场，而用例从未传过 init~：改成整数除后全套仍绿 | nn/conv_fans_sprint217_wbtest.mbt：同种子同形状下逐位比对「Conv2d 建层权重」与「显式 fan_in=in*k*k、fan_out=out*k*k 的 xavier_uniform 张量」，再加 fan |
| 255 | minor | TEST | einsum 的合法字母区间四个端点（A/Z/a/z）没有判据：任一端改严格不等后全套仍绿，合法 spec 会被判「不是 ASCII 字母」 | 已在 0.1.372 修复：ops/einsum_label_boundary_sprint219_wbtest.mbt 两侧钉住（四角可用 + 四邻居被拒）；五处定向破坏全红、还原 SHA256 一致、复跑 33/33 killed |
| 256 | minor | TEST | scatter_add 的索引进位上界只被远远越界试过：idx == last 未测，>= 改 > 后静默写进下一行首元素 | 已在 0.1.373 修复：ops/scatter_index_bounds_sprint220_wbtest.mbt 三侧钉住（idx==last 被拒并点名 [0,last)、idx==-1 被拒且输入未变、idx==last-1 合法 |
| 257 | minor | VERIFY | ir/shape_infer.mbt 四条守卫的边界输入从未被尝试：stack 轴插入、gather 非轴越界、conv2d numel 连乘、dim_of 轴上界，四处变异存活 | 新增 ir/shape_infer_gaps_sprint221_wbtest.mbt 四条钉住：stack 用非方形 [2,3] 断三个插入位置；gather 合法侧与非轴加宽拒绝侧都断（含消息）；conv2d 用 2*2*32768*3 |
| 258 | minor | VERIFY | clip_grad_norm 与 clip_grad_norm_per_param 的 eps 写在分母里，亚 eps 区间（max_norm < norm < 1e-6）没有任何判据：改减号后梯度被反向放大、norm==1e-6 时变 inf | 新增 optim/clip_epsilon_sprint222_wbtest.mbt 三条：全局裁剪断方向（grad 5e-7, max 1e-7 结果为正且 /g/<=1e-7）与零点有限（grad 1e-6 不变 inf/NaN），逐参 |
| 259 | minor | SPECIFY | conv2d 的多通道与 batch backward 从未被梯度用例覆盖：既有用例全是 [1,1,4,4] 对 [1,1,3,3]，weight 梯度串到相邻通道、样本 1 的梯度写进样本 0 都不会被发现 | ops/conv_channel_bookkeeping_sprint223_wbtest.mbt 三条（0.1.376）：c=2/o=3 的通道记账、n=2/c=2 的 batch 段、4x4+核2+stride2 的 NaN 兜底取址； |
| 260 | minor | SPECIFY | transpose 的越界守卫是一句四连判断，既有两条用例只覆盖 a0<0 与 a1>=rank，a0==rank 这个格子从未被访问：放宽成 > 就从 InvalidArgument 变成越界 PanicError | tensor/view_transpose_axis_boundary_sprint224_wbtest.mbt：三个越界组合钉同一句文案 + 合法的 transpose(-2,-1)；修后 view.mbt 35/35 killed MS |
| 261 | minor | SPECIFY | log_softmax 的每一条用例都走 dim=1（inner==1），outer 与 base 里的 i 从未生效；同文件的 softmax 有 dim=0 用例，两个函数共用布局代码但只有一个被验过非末轴 | ops/activation_axis_and_gelu_sprint225_wbtest.mbt 第一条：log_softmax(dim=0) 的 [2,3] 三列取互不相同的差 3/4/8，断言每列差、每列绝对值与 sum 的梯度；破坏 |
| 262 | minor | SPECIFY | gelu 的 backward 奇次项符号反向只让梯度差 0.37%，而 gradcheck 的容差是 5e-2，缺陷落在比噪声大、比容差小的那一段 | 同文件第二条：gelu 的 backward 与中心差分在 x=1.0/-1.5 处对齐，h=1e-3（f32 存储下 1e-5 会被量化噪声吃掉），容差 2e-4·(1+/numeric/)；:62 破坏红在断言 |
| 263 | minor | SPECIFY | batch_norm 的 beta 在所有用例里都是 0，前向 + beta 改成 - beta 不可见；gradcheck 的 row_vjp 只差输入 x，手写的 gg/gb 参数累加器没有任何用例读过（layer_norm 走原语组合所以无此风险） | ops/batch_norm_affine_and_param_grad_sprint226_wbtest.mbt 两条：前向 gamma=[2,-0.5]/beta=[0.5,1.25] 对手算值（:116 破坏红）；参数梯度用非均匀 c |
| 264 | minor | SPECIFY | topk 的行基址反解在前向 :65 与反向 :129 各写一遍，两份都只在 rank 2 上被验过（o<shape[0] 恒成立，rest/size 恒为 0），size==0 → size!=0 两处同时存活 | ops/topk_rank3_line_base_sprint227_wbtest.mbt 两条：[2,3,3] 六条线、argmax 互不相同，前向钉 6 个值 + largest=false 的 12 个值，反向钉槽位 1,5,6,10 |
| 265 | minor | SPECIFY | l2_distance 的 self-other 只在『一边是零向量』的用例里被验过（device_move_sprint36:98 的 a=[0,0]），- 改成 + 后 5.0 照样过；b.l2_distance(a) 是同一式子的另一方向，不是第二条判据 | tensor/l2_distance_nonzero_sprint228_wbtest.mbt：两边非零 sqrt(20)、对称、自身距离 0、单坐标差 1；:261 破坏红在该用例。判据规则：用例里的零向量/零参数/零下标要先问『这个零是 |
| 266 | minor | design | Adam/AdamW 的 beta 守卫是半开区间 [0,1)，用例只压了上端（beta1=1.0/beta2=1.5 被拒），beta=0 这个合法端点从未被构造：把 beta1>=0.0 改成 >0.0 两处同时存活（S229） | S229 新增 optim/adam_zero_beta_sprint229_wbtest.mbt（beta1=beta2=0 的接受面 + eps=0.5 的解析值行为面 + 负 beta 仍被拒），定向破坏 :36/:74 分别点名 s |
| 267 | minor | design | ir/graph.mbt 三条上界守卫（node/add_node 输入/set_outputs）的边界 idx==limit 从未被构造：既有用例喂的是 99、9(limit=2)、node(0)，把 >= 改成 > 三处同时存活（S230） | S230 新增 ir/graph_boundary_sprint230_wbtest.mbt 三条，每条钉守卫两侧（limit 被拒 + limit-1 被接受），定向破坏 :51 触发越界取址 PanicError、:80/:112 断言 |
| 268 | minor | design | train/batching.mbt:17 的 LCG 步进从未被取值断言：既有断言只问「同种子同结果」「是排列」「三后端同值」，+ 改 - 后 1402 条仍全绿，而模块文档承诺的是跨版本可复现（S231） | S231 新增 train/shuffle_golden_sprint231_wbtest.mbt 三条钉住取值本身（三组 golden 排列按 Fisher-Yates 独立算参考值、seed=0 回退 12345、负种子取正、epoch |
| 269 | minor | design | train/confusion.mbt 三处 >=（count 行/列、目标类）与 train/validate.mbt:139 的 every <= 1 的边界从未被构造（既有用例只喂 5、-1、99 这类远越界值与负号），其中 :30 的列越界被绕过之后不崩而是读到第 1 行第 0 列（S232） | S232 新增 train/boundary_sprint232_wbtest.mbt 三条钉住四道守卫的边界两侧（count 两轴 == classes 且先压最后一格合法值、confusion_matrix 目标类 == classes |
| 270 | minor | S233 | evaluate 的三道参数守卫(rank/numel/batch_size)文案在仓库里只出现在源码, 无任何用例比对; batch_size=0 被绕过时报的是 epoch_batches 那一层 | 已补用例 train/evaluate_guards_sprint233_wbtest.mbt 与 train/regress_split_and_seed_sprint233_wbtest.mbt, 定向破坏三条全红并点名, 复扫 eva |
| 271 | minor | S233 | fit_regression_validated 的 every 守卫被绕过之后 every=1 落进空 split 守卫, 参数指错层 | 已补用例 train/evaluate_guards_sprint233_wbtest.mbt 与 train/regress_split_and_seed_sprint233_wbtest.mbt, 定向破坏三条全红并点名, 复扫 eva |
| 272 | minor | S233 | fit_regression_validated 的 split 方向 =:i % every == 0 改成 != 会把训练集与验证集整体互换, 既有用例 both 非空所以存活 | 已补用例 train/evaluate_guards_sprint233_wbtest.mbt 与 train/regress_split_and_seed_sprint233_wbtest.mbt, 定向破坏三条全红并点名, 复扫 eva |
| 273 | minor | S234 | Tolerance::allows 的预算边界是闭区间承诺: diff == atol + rtol*/expected/ 那一格从未构造, <= 改成 < 存活 (既有用例只覆盖无穷/NaN 与远小于预算的漂移) | 已补用例 core/tolerance_boundary_sprint234_wbtest.mbt 三条 (预算等值点两侧+越界一格+预算按 expected 算), 定向破坏 :81 两红并点名, 复扫 9/9 |
| 274 | minor | mutation-scan | sysinfo 整包零用例：format_bytes 的两个变异（1024.0*1024.0 -> /、mib >= 1.0 -> >）全存活，MS = 0 | 0.1.391 新增 sysinfo/format_bytes_boundary_sprint238_wbtest.mbt，复扫 2/2 |
| 275 | minor | mutation-scan | rmsprop 的 eps 符号被既有断言的量级掩掉：只有 g 约掉之后的性质被验证，eps=1e-8 的 + / - 都满足 | 0.1.391 新增 optim/rmsprop_boundary_sprint238_wbtest.mbt（eps=0.5 闭式），复扫 13/13 |
| 276 | minor | mutation-scan | cmd/bench/metrics.mbt 的 format_latency 整函数零调用：同包用例只测 percentile/summarize/plan_iterations，两个乘除变异（:121 :123）全活 | 0.1.392 新增 cmd/bench/metrics_format_sprint239_wbtest.mbt，复扫 16/19（三格判等价） |
| 277 | minor | mutation-scan | fit_plateau_accum:61 的 seed=base + index 无观察者：既有用例都不传 seed，seed? 分支整段未执行 | 0.1.392 新增 train/fit_plateau_seed_sprint239_wbtest.mbt（驱动 vs 手动三轮 loss 等式），复扫 2/2 |
| 278 | nit | TASK | 梯度表对并列（tie）输入做有限差分没有意义，max_pool2d 全相等窗口的差分会误报 | （未写处置） |
| 279 | nit | VERIFY | docs/limits.md 未记录 F16/BF16 指数范围不钳制 | （未写处置） |
| 280 | nit | DISCOVER | 负轴在 view 类算子与归约类算子之间口径不一（transpose/unsqueeze 拒绝 -1） | （未写处置） |
| 281 | nit | DISCOVER | numerics/tanh.mbt 第 2 行 docstring 里有一个字面 `\n` 文本残留 | （未写处置） |
| 282 | nit | RED | 对照用例第一次自己也红：断言写成 `== 0.1` 这个字面量，而 `from_data` 存的是它的 f32 邻居 | （未写处置） |
| 283 | nit | VERIFY | check_errors 不接受「族级省略」写法：docs/errors.md 里写 `RMSprop ... must be ...` 会被判「源码里找不到这条消息」 | 已修：根因是表格解析而非省略号写法。rows 先换占位符再切列，认转义竖线；paths 认多实现位置；checkRow 定型为首项必须逐字包含、其余进 sameJudge；unparsedRows 让解析不出的行判红。用例 escapedP |
| 284 | nit | RETRO | 台账把「arange 的 NaN 步长 → 死循环」写成了事实，实测是静默返回空张量：先事实后动作 | （未写处置） |
| 285 | nit | VERIFY | moon info 的生成头注释措辞随工具版本变成「// Generated file」，13 个包的 .mbti 一起翻转 | （未写处置） |
| 286 | nit | RELEASE | 同一个 eps 判据下三条消息文案三种措辞（non-negative / must not be negative），本轮统一 | （未写处置） |
| 287 | nit | RELEASE | `--record` 会重建 `cross_backend_items` 但不报告清单本身的增减，重录时某项目跨过 0.5 ms 就悄悄进出判定域 | （未写处置） |
| 288 | nit | RELEASE | `--record` 的清单结论只写 stderr，CI 只归档 stdout 产物时事后看不到「这次重录域变了」 | 差异先做成结构：itemsDiff 返回 first prev_count count added removed，describeItemsDiff 只负责渲染；resolveItems 三个返回点都带 diff，沿用档另带 unlist |
| 289 | nit | RELEASE | 报告的 `notJudged` 只有检查项 id，没有原因：`--profile=ci` 跳过与「非参考机」跳过混在同一个数组里 | notJudged 改成 id reason detail 对象数组，reason 取 host-mismatch 或 ci-profile；新增 NOT_JUDGED_REASONS 白名单与 collectNotJudged，缺 rea |
| 290 | nit | VERIFY | `check_release_ready.mjs --version` 在喂错版本时的行为未验证：临时脚本里写死的 `0.1.242` 也打印过 `"ok": true` | （未写处置） |
| 291 | nit | VERIFY | 其余门禁脚本是否也静默忽略未知参数，未逐个核验 | （未写处置） |
| 292 | nit | VERIFY | 仍有五个脚本未接严格 argv：check_coverage / check_perf_commit / check_bench / check_convbench / check_readme_sync | （未写处置） |
| 293 | nit | VERIFY | 仍有四个脚本未接严格 argv：check_perf_commit / check_bench / check_convbench / check_readme_sync | （未写处置） |
| 294 | nit | VERIFY | 仍有三个脚本未接严格 argv：check_bench / check_convbench / check_readme_sync | （未写处置） |
| 295 | nit | VERIFY | 仅剩两个脚本未接严格 argv：check_bench / check_convbench | （未写处置） |
| 296 | nit | VERIFY | 只剩 check_convbench.mjs 未接严格 argv（两个位置参数） | （未写处置） |
| 297 | nit | RETRO | moon coverage report 的默认产物 bisect.coverage 被 git 跟踪，每次跑覆盖率都脏工作区，本轮靠 git checkout 事后补救 | bisect.coverage 加进 .gitignore 并 git rm --cached（moon coverage report 的默认 -f bisect 输出 68 KiB 本机数据）；它与同族的 bench-*.txt / c |
| 298 | nit | RELEASE | 流程对撞：SKILL 要求发现问题立刻落盘 issues.jsonl，而 release_ready --tag 要求发布前工作区干净——两条硬规则在发布前必然冲突，只能多做一次空提交 | inspectVcs 分出 dirtyProcess：新增 PROCESS_PREFIXES/porcelainPath/splitProcessDirty，只对 code 报问题，报告带 vcsProcessOnly；新增 6 条自检用例 |
| 299 | nit | RETRO | 放宽后 detail 仍写最大单项 X ≤ 1.35x，1.40 ≤ 1.35 自相矛盾且自检不查 | 结论句按是否真有项越线分两种写法：没有越线才说 ≤ 1.35x，有被放宽的项改说越过理想阈值并给出最宽噪声；回归用例 driftNoiseRelaxed 的断言同时要求 detail 出现重复性带内，措辞与数字必须一致 |
| 300 | nit | RETRO | 多项判红时用 join 空格串接，两项粘成一串，且 over 死变量与 widened.budget 字段名骗人 | 改为 join 空格分隔并删掉恒为真的三元，同时清掉 S128 遗留的 over 死变量与 widened.budget 骗人字段名；回归用例为 driftNotes 块与新断言，多项判红时 detail 可逐项读出 |
| 301 | nit | RELEASE | driftCapOf 对象分支不区分键缺失与值类型不认识，多余键静默忽略 | 已修：对象内部分三档（键在值错判红并印出该值、不退回 default；键不在才退 default；default 自身写错单独说）；用例 driftCapShapesOk 以四种形态钉住该判据；规则写入 docs/perf-commitme |
| 302 | nit | pre-release | PC-3 红消息里同一个比值印两遍 2.00x（2.00x） | 0.1.291 改为印判它的预算，输出 1.50x（预算 1.35x）而不是 1.50x（1.50x）；门禁检查器新增 self-test 断言 pc3NoEcho：正则回引同一个数，禁止同值回声；规则记在 docs/perf-commit |
| 303 | nit | RELEASE | release-tags.md 是 CRLF，用 LF 旧串替换失败；且「;」串联使 git commit/tag 在断言失败后仍执行 | 沉淀为规则：(1) 写文件脚本与 git 动作不得用「;」串联，必须分次调用或用 &&；(2) 按字符串替换 docs/ 下的表格式文档前先读原文判断 EOL，统一改走 split/join 逐行替换。本条为操作层纪律，已在复盘指纹存档记录 |
| 304 | nit | DOCS | ci.md 说 quality_gate skip 表是三道，实际四道 | ci.md 改为四道并补「$skip 只豁免正式跑、--self-test 仍由 --verify-gates 真跑」与 BOM 要求的说明 |
| 305 | nit | S181 | conv2d / avg_pool2d 的九条拒绝语句零测试覆盖，比较改反则全套测试仍绿 | 逐条实测后写成断言，用例 ops/conv_refusals_sprint181_wbtest.mbt 三条 8 组；三处故意不可达在文件头写明 |
| 306 | nit | VERIFY | train/accum_batch_size_sprint169_wbtest.mbt 头注释写着定稿前删，却留了十三轮跑 println 而非断言 | 已改成 5 条 assert_true（batch_size=0/-5、两者皆 0 时归咎 batch size、micro_batch 越界、合法 bs=4/mb=2 接受），测试条数不变；文件 train/accum_batch_siz |
| 307 | nit | GREEN | 变异得分的口径没随结论上报：单包 --cmd 下同一个 view.mbt:277 既报 MS 0.875（survivor 的断言在 ops 包）又报 MS 0.625（survivor 全在包内），两个数字都不属于这个文件 | S212 修在工具侧而不是项目侧：skills 1.49.0 的变异.py 自报 scope（package/consumers/restricted/hint），规则 12 新增 ⑥；--selftest 五条覆盖四分支，把 restri |
| 308 | nit | S235 | ops/conv.mbt 四个 survivor 早前只记不可达三字, 不是可复核论证; 本轮重写等价论证 (s==0 构造不出; 累加器只问 NaN 性; found==0 时赋值恒等) | 等价论证重写进 .csiv/evidence/s235-gru-reference-and-conv-equivalence.md 第 3 节, revisit_if 记入 (累加器一旦被读数值即失效) |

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

#### ISS-issuesjsonl-7b5c7149 [blocker] release（closed）

pad 单轴 padding 在 Int32 溢出：pad(zeros([1,1,1]),[2147483647,0]) 让 Array::make 负长度 PanicError 打死进程

- 处置: 单轴和抬到 Int64 并判 numel_cap，超限抛 pad result needs N elements on axis k；门禁登记 docs/errors.md；回归用例 ops/size_overflow_sprint156_wbtest.mbt 四条（pad 单轴 / conv 小缓冲 / conv 判据不漏 / 合法路径不变），四目标 1235/1235

#### ISS-issuesjsonl-2d9a4014 [blocker] release（closed）

conv2d 输出尺寸在 Int32 溢出：padding=1073741823 让缓冲长度回绕成 1 而坐标按 2^31 个位置算，越界写 PanicError

- 处置: 输出尺寸与缓冲长度抬到 Int64，逐步乘越限即停（防判据自己溢出 Int64），抛 conv2d output needs N elements；门禁登记 docs/errors.md；回归用例同 ops/size_overflow_sprint156_wbtest.mbt

#### ISS-issuesjsonl-00c2b8f9 [blocker] process（closed）

CI 连续 6 次红而本地门禁全绿：新门未声明 mixingProbes，且发版清单用零散单门替代了 quality_gate.ps1，两边判据不是同一条

- 处置: 门禁与流程双固化：check_deprecated_syntax 自检补 mixingProbes 空声明；发版前跑 scripts/quality_gate.ps1（与 CI 同清单，29/29 通过）；AGENTS.md 写明单门自检不等价并记事故量词；check_local_mirror R1/R6/R7 继续守镜像清单；0.1.318 发布后 CI 全绿

#### ISS-issuesjsonl-8f908c52 [blocker] release（closed）

两份手写 numel_of 不拒负轴：numel_of([-1,4]) 返回 -4，调用方 Array::make(-4) 以 PanicError 打死进程；core.numel 一直拒

- 处置: 规则与用例固化：ops/util.mbt 与 tensor/view.mbt 的 numel_of 都改为委托 @core.numel，判据只剩 core/shape.mbt 一处（改上限口径只改一处）；回归用例 ops/numel_negative_axis_sprint165_wbtest.mbt 两条（负轴首位/末位/与 core 逐字相同；上限与 0 轴不变），四目标 1249/1249；0.1.321 发布

#### ISS-issuesjsonl-2dd86495 [blocker] release（closed）

第 16 道门的判据小于承诺：check_deprecated_syntax 只数 deprecated_syntax 一个类别名，deprecated 与 unused_value 从门外走；门全绿而 --deny-warn 四目标全红

- 处置: 门禁判据扩到全部警告类别并与 CI 同尺：check_deprecated_syntax.mjs 改跑 moon check --deny-warn --target native，countWarnings 数全部 Warning (kind)，零警告且退出码 0 才过，schema 升 no-compile-warnings-gate@2；检查器自检 self-test 用三类警告样例钉住计数 3、类别集合与定位；docs/ci.md 同步；quality_gate 29/29；0.1.322 发布

#### ISS-issuesjsonl-26de5ddf [blocker] pre-release（closed）

nn.Module 声明为 pub 而非 pub(open)，包外无法实现——所有训练 API 收 &Module，自带模块这条路是关的

- 处置: nn/module.mbt 由 pub trait 改为 pub(open) trait 并写明理由；新增 train/confusion_class_count_sprint187_wbtest.mbt，该文件住在 train 包却 impl 了 nn.Module，是门已开的活证据（用例）。规则：凡是收 &Trait 的公开 API，其 Trait 必须是 pub(open)——否则扩展点是关的；这条写进 S187 复盘，下轮起对 optim 的 Optimizer 等同类 trait 逐个核对。

#### ISS-issuesjsonl-341a00ba [blocker] pre-release（closed）

optim 的 Optimizer / OptimizerState / LrSchedule 三个 trait 都是 pub，包外无法实现——所有训练入口收 &Optimizer，换优化器这条路是关的

- 处置: 三个 trait 改 pub(open) 并各加后果注释；用例 train/custom_optimizer_sprint188_wbtest.mbt 在 train 包里定义 S188Opt/S188Plan 交给 fit 跑两 epoch，四条断言（steps==2、lr==0.4、seen==4、参数值变化）各自挡一种假通过；阈值：验证「step 被调用」必须断言参数值变化，步数与梯度计数在零梯度下都能成立（C==1 的 cross_entropy 恒 0，已记入 docs/limits.md 作为数学边界，不加判据）。规则：收 &Trait 的公开 API 其 Trait 必须 pub(open)，核对方式是在另一个包里写一行 impl 看是否报 4145。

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

#### ISS-issuesjsonl-e03a9519 [major] VERIFY（closed）

共享 argv 解析器只拒缺值不拒空值：--tag= / --version= 让发布门 rc=0 且核了个空，--min= 把覆盖率门槛归零，--since= 让反向错误门一条不查还报 ok

- 处置: parseArgs 新增空值拒绝：--k= 与 --k 空串都报取值为空并退出 1，trim 后为空同样拒绝；checkReleaseReady 判定层用 version 非 null 代替真值判断做纵深防御；自检新增 emptyValueRejected 与 nonEmptyStillPasses 两条用例，后者防全拒误伤

#### ISS-issuesjsonl-60ab7508 [major] RETRO（closed）

归档脚本 sed 派生未替到大写路径常量，S126 复盘覆盖 S124 归档且 S126 归档缺失

- 处置: 新增 ledgerArchiveProblems 判据核文件名与首行任务号，接入门禁 check_release_ready 落 facts.ledgerArchives；钉住用例为 self-test 的 mismatchCaught 与 live 断言，RED 用 S126 内容塞回 S124 格子复现 rc=1

#### ISS-issuesjsonl-f1a0f595 [major] RETRO（closed）

PC-3 用半数项超预算当整机慢信号，0.5 是拍的阈值导致同机负载假红

- 处置: 改看中位漂移：先算所有可判项 r 的中位数 drift，drift 超 1.15 且项数达 8 时剥离漂移只看单项超常，无则 notJudged machine-slow 并带 reason；钉住用例为 self-test 的 driftNotJudged 与 driftOutlierCaught，三场景 A/B 实测假红转不可判定、真回归仍红

#### ISS-issuesjsonl-5489c5ac [major] DISCOVER（closed）

漂移分支把逐项噪声补偿丢了，1.45x 重复性的机器上 1.40x 相对慢被判成回归

- 处置: 漂移分支单项预算改为 relBudget = max(1.35, 该项噪声)，越过噪声带才判红并写明已按本机重复性放宽到多少；钉住用例为 self-test 的 driftNoiseRelaxed 与 driftNoiseStillCaught 两条成对断言，配合 D/E 场景真命令 A/B 实测 1.68x 转不可判定、2.60x 仍红

#### ISS-issuesjsonl-e096b9ff [major] DISCOVER（closed）

中位漂移把 wasm 与 native 混算，单后端整体慢 40% 被报成整机慢 20%

- 处置: 中位漂移改为按后端分组，每组独立判断是否达门槛，某项只跟自己所在后端的中位数比；报告按组写各组中位与项数，两后端都达门槛才说整机；钉住用例为 self-test 的 backendSplitReported 与 backendBothHigh 两条成对断言，配合 F/G 场景真命令 A/B 实测混合 1.20x 变 wasm 1.40x

#### ISS-issuesjsonl-dad8b81b [major] DISCOVER（closed）

reference_drift_max_ratio 写成按后端的对象时静默失效，整机慢翻转成 30 项假红且无任何提示

- 处置: 已修：新增纯函数 driftCapOf 把「没给」（默认 1.15）与「给错」（返回 problem）分开，capProblems 非空时 PC-3 if 链首项判红并报出类型与可接受形态，不再让 NaN 比较静默退化成逐项判。用例钉住：check_perf_commit.mjs --self-test 三条新断言 driftCapPerBackend（对象门槛 {wasm:1.12,native:1.1} 下两后端按各自门槛判整机慢、detail 报 1.12x / 1.10x）、driftCapUnreadable（门槛写 loose 时 ok=false 且 detail 含「取值不认识」）、driftCapOfOk（六种形态的纯函数断言）；门禁回归：十三门 --verify-gates ok、四目标 × debug/release 各 1189/1189、release_ready v0.1.279 rc=0，阈值口径写入 docs/perf-commitment.md §2 第 4.4 条与 §3 PC-3 行

#### ISS-issuesjsonl-4c95e6e3 [major] DISCOVER（closed）

PC-2 的「分辨率不足」项只报个数不报名字，注释承诺逐项列出，读者的盲区成了不可核对的数字

- 处置: 已修：PC-2 的 lowRes 新增 lowResNote，正常通过时写成「N 项分辨率不足（A; B; C 等）」，超过上限判红那句也报前 3 项，截断口径与 missing 一致；把注释里「逐项列出」的承诺兑现。用例钉住：check_perf_commit.mjs --self-test 新增 lowResNamed（把 conv2d 的 native 压到 0.40 ms 造 1 项 lowRes，断言 ok=true 且 detail 含「1 项分辨率不足（conv2d 3x32x32 -> 8x32x32 k3）」）与 lowResCapNamed（4 项 lowRes 时断言 detail 含「上限 3）：elementwise add [256, 1024]; matmul 128x784」）；门禁回归：十三门 --verify-gates ok、四目标 × debug/release 各 1189/1189、release_ready v0.1.280 rc=0；口径写入 docs/perf-commitment.md §2 第 4.5 条与 §3 PC-2 行

#### ISS-issuesjsonl-b9f11205 [major] DISCOVER（closed）

PC-2 域外项只报个数且把「本来就太短」与「够长却没覆盖」混成一类，写入侧分三类报名字、判定侧退化成一个数字

- 处置: 已修：PC-2 的域外项拆成 unlistedWide（本轮 ≥ 0.5 ms 却不在清单内，逐项点名并标为域缺口、提示 --record 重建）与 unlistedFast（本轮 < 0.5 ms，本来不该入域），detail 分两句写，截断口径与 missing 一致。用例钉住：check_perf_commit.mjs --self-test 新增 unlistedFastSplit（正常基线断言写「2 项本轮 < 0.5 ms，不进判定域」且不含「但不在清单内」）与 unlistedWideNamed（把 IR execute 的 native 由 0.20 抬到 0.80 造域外够长项，断言 detail 含「1 项本轮 ≥ 0.5 ms 但不在清单内：IR execute 6 nodes (bs=32)（够长却没覆盖，属域缺口）」且 fast 类仍为 1 项）；门禁回归：十三门 --verify-gates ok、四目标 × debug/release 各 1189/1189、release_ready v0.1.281 rc=0；口径与阈值写入 docs/perf-commitment.md §2 第 4.6 条与 §3 PC-2 行

#### ISS-issuesjsonl-4e27ea57 [major] DISCOVER（closed）

PC-5 用子串认关键指标，log_softmax 冒充 softmax；两侧条数不等也不判——同一份输入 PC-5 说结构完备、PC-2 说没测到

- 处置: 已修：PC-5 的五个必检指标改按 REQUIRED_EXACT 精确名认（行首锚 + 空格，/^softmax / 使 log_softmax 自然落选），精确名不在但存在近似项时点名「只有近似项 …, 不是同一项」；另补两侧条数不等判红（结构完备包含两侧是同一批项）。用例钉住：check_perf_commit.mjs --self-test 新增 requiredExactNotSubstring（删掉 softmax 整行后断言 PC-5 ok=false 且 detail 含「缺指标: softmax（只有近似项 log_softmax [256, 1024] dim=1，不是同一项）」）、pc5Symmetry（断言出现「两侧条数不等」且 native 比 wasm 多 1，用差值判不写死条数）、pc5CleanOk（正常基线 PC-5 仍绿）；门禁回归：真实 perf ok=True、十三门 --verify-gates 全绿、四目标 × debug/release 各 1189/1189、release_ready v0.1.282 rc=0；口径写入 docs/perf-commitment.md §2 第 4.7 条与 §3 PC-5 行

#### ISS-issuesjsonl-fea6eb94 [major] pre-release（closed）

PC-3 把本轮没测到的项算进 N 项超常，处置方向被指反

- 处置: PC-3 红消息拆成两条：超过回归预算 与 本轮没测到 分说，missing 元素只存后端项名；self-test 增 3 条断言（缺测不含项超常与缺测、超预算不含没测到、两类同时出现分两段且超预算在前），门禁口径写进 docs/perf-commitment.md 4.8 与 docs/ci.md

#### ISS-issuesjsonl-9cc8f7fa [major] process（closed）

并发执行线连续抢占版本号，本线修复无法发布

- 处置: 0.1.291 把 S135 的 PC-3 修复合入 main 并发布：commit 9a4d623、tag v0.1.291、moon publish 返回 200 OK，本条 blocking 解除；门禁检查器 scripts/check_perf_commit.mjs 的 --self-test 用例 pc3MissingNotOver 与 pc3BothSplit 钉住两类定性，规则记在 docs/perf-commitment.md 4.8

#### ISS-issuesjsonl-eaf4752b [major] RELEASE（closed）

两条执行线读同一份 roadmap，同一夜在 tensor 五行上各写一套等价用例

- 处置: 0.1.292 落地两条线写域与占号规则：AGENTS.md 的 Concurrent agent lines 规定 perf/gate 线与 src 线各自的目录边界，CHANGELOG 与 roadmap 只追加各自的节；docs/release-tags.md 作为号归属单一事实源，要求占号在跑门禁之前完成、占号提交不动 moon.mod 故窗口内门禁保持绿。规则文件本身即本轮交付，后续同类撞车由写域边界与占号提交这条规则拦截

#### ISS-issuesjsonl-41a3ed27 [major] VERIFY（closed）

driftCapOf 把门槛对象的「键缺失」与「键在但值不是有限数字」混为一谈，{"wasm":"1.20","default":1.1} 静默退到 1.1，判定被无声改掉

- 处置: 已修：对象内部分三档（键在值错判红并印出该值、不退回 default；键不在才退 default；default 自身写错单独说）；用例 driftCapShapesOk 以四种形态钉住该判据；规则写入 docs/perf-commitment.md §4.10；0.1.293 已发布

#### ISS-issuesjsonl-ed90f7cf [major] VERIFY（closed）

docs/errors.md 的表格行有 7/59 从未被 errors 门校验：条件列的转义竖线与多实现位置都被 rows() 静默丢弃，掩盖了 N/n 大小写与 got-省略号两处真错

- 处置: 已修：rows 认转义竖线（先换占位符再切列）与多实现位置（paths 数组），checkRow 定型首项必须逐字包含、其余位置只要求存在并列进 sameJudge，unparsedRows 让解析不出的行判红而不是静默丢弃；用例 escapedPipeOk / multiPathOk / checkRowOk / unparsedOk 四条断言钉住，同轮改掉被掩盖的两处文档真错（N 写成 n、got 省略号写成插值），0.1.294 已发布

#### ISS-issuesjsonl-bc75b257 [major] VERIFY（closed）

errors 反向门缺中间一档：两段够长但各自不足 12 字符的消息（全仓 10 条）从未被核对，且无插值的短消息既无锚点又不算 hidden，两条路都不进——彻底不可见

- 处置: 已修：scanAddedLines 改三档（anchors/joint/hidden），joint 要求最长两段（各 ≥4）都在文档里，缺哪段直接点名；hiddenItems 逐条带 longest/need 并印「差几个字符」；无插值短消息也进 hidden。用例 jointOk / jointVerdictOk / hiddenCoversOk 三条 self-test 断言钉住，规则写进 docs/errors.md 顶部与 docs/ci.md 门表，0.1.295 已发布

#### ISS-issuesjsonl-d14ae5df [major] VERIFY（closed）

--self-test 与其它参数混用被静默忽略：参数不生效而 rc=0

- 处置: 新增 lib/argv.mjs 的 rejectSelfTestMixing 并在十三门 self-test 分支首行调用；每门子进程断言核 rc=1 且文案含「--self-test 不接受」，纯自检 rc=0；判据固化为门禁行为（check_* --self-test a 全 rc=1），docs/ci.md 新增段落说明

#### ISS-issuesjsonl-850087d7 [major] VERIFY（closed）

性能门基线里多出来的后端键一条判据都读不到：第三个后端的回归被整体静默而报告 ok:true

- 处置: 抽出 KNOWN_TARGETS 常量并由 PC-3 逐项循环/漂移门槛/按后端分组共用；新增 PC-0 审计 reference / noise / reference_drift_max_ratio 的键集，名单外且非 default 即判红并点名；断言 backendKeysAudited 四组用例钉住（干净绿 / 三处各加键红 / default 不误判）

#### ISS-issuesjsonl-04184298 [major] VERIFY（closed）

bump_version 只取第一个位置参数：--dryrun 拼错即触发四处文件真写盘，--self-test 与版本号混用 rc=0

- 处置: bump_version 改走 scripts/lib/argv.mjs（positional:1、flags: dry-run/self-test），未知参数 argv-error@1 退出 1；--self-test 与版本号/--dry-run 混用由 rejectSelfTestMixing 拒绝；自检新增 argvOk 两个子进程断言（1.0.2 --dryrun 拒、1.0.2 --self-test 拒，BUMP_SELFTEST_CHILD 护栏），用例钉住「拼写错误不再写盘」

#### ISS-issuesjsonl-e4bbf66b [major] VERIFY（closed）

三门能力旗标与 --self-test 混用被静默忽略：--build / --online / --record 都不生效而 rc=0

- 处置: check_formal / check_scope / check_perf_commit 各接 rejectSelfTestMixing（extra: build / online / record），resolveOptions 增返 args 供三处审计；三门各加带护栏子进程断言，用例钉住「混用 rc=1 且文案含 --self-test 不接受、纯自检仍绿」

#### ISS-issuesjsonl-8d7af53a [major] VERIFY（closed）

清单自证六道证据都管不到「门接没接混用拒绝」，每加三道门就要人工重扫一次

- 处置: 新增第七道证据：门自报 mixingProbes、--verify-gates 逐个真跑并要求 rc≠0 且文案含「--self-test 不接受」；用例钉住两条通路（删声明 -> mixingUndeclared；判据恒 false -> mixingRejected）与判据本身（gateMixing.readOk / judgeOk）

#### ISS-issuesjsonl-8ccd0eaf [major] VERIFY（closed）

第七道只扫 check_*.mjs：bump_version 声明的 mixingProbes 没有任何代码执行，mixingDeclared 也漏算

- 处置: 第七道的 subjects 改为「门 ∪ TOOL_SELF_TESTS」，工具自检 stdout 收进同一张表按同一判据真跑；用例钉住两条工具侧通路（声明改成不拒的参数 -> mixingRejected；删声明 -> mixingUndeclared）与干净树 mixingDeclared=14

#### ISS-issuesjsonl-fd8251ed [major] VERIFY（closed）

docs/errors.md 索引里混合换行：按行替换的脚本会随机漏改

- 处置: 新增 check_eol 门（EC-1 索引混合即红、EC-2 .csiv 外必须 LF），--fix 改写工作区为 LF 并 git add；用例钉住字节判据/索引判据/解析/fix 幂等与 .csiv 豁免（19 条断言），两文件确认 i/lf

#### ISS-issuesjsonl-83a775d9 [major] VERIFY（closed）

rejectSelfTestMixing 不看是否真跑自检：check_eol --fix 被误判成混用

- 处置: rejectSelfTestMixing 补前置判断 args.flags.has("self-test")，判据自足不依赖调用点；用例由 check_eol 自检里两条子进程探针钉住（不带 self-test 放行 / 带了则 rc=1 且文案命中）

#### ISS-issuesjsonl-1094b529 [major] VERIFY（closed）

check_eol 的解析器认不出带属性的记录，check 0 个文件仍报绿

- 处置: 正则改为 attr\/([^\t]*)\t 吃到 tab 为止；新增 EC-5 门禁判据（total≠parsed 即红）与自检断言 parseNoDropOk / parseDropCaught / parseAttrOk

#### ISS-issuesjsonl-d6c12710 [major] RELEASE（closed）

quality_gate.ps1 / sync_s61.ps1 缺 UTF-8 BOM，PS 5.1 下 parse error

- 处置: 两个 .ps1 补 BOM 并在 PS 5.1 下验证 25/25；新增 EC-6 门禁判据与自检断言 bomMissingCaught / bomNotPs1Ok / fixBomOk，--fix 自动补 BOM

#### ISS-issuesjsonl-ae4ed890 [major] VERIFY（closed）

工作区混合换行不在判据内：门绿而脚本读的是坏内容

- 处置: 新增 EC-3 判据（w/mixed 即红）与自检断言 workMixedCaught / workCrlfOk / indexMixedBeatsWork；三个文件已 --fix 并归一 LF

#### ISS-issuesjsonl-08c2bf15 [major] RELEASE（closed）

docs/release-tags.md 是两条执行线唯一的版本号契约，却没有任何门读过它

- 处置: 新增门禁 scripts/check_release_tags.mjs（RT-0..RT-5，自检 16 条断言）并接入 quality_gate.ps1 27 步 / ci.yml Release tag ledger / docs/ci.md；RT-1 顺序、RT-2 next、RT-5 moon.mod 三条负向断言各自命中后还原复验绿，规则已落成门禁

#### ISS-issuesjsonl-da747f64 [major] RELEASE（closed）

$skip 表承诺「CI 里跑」，此前没有任何判据核过：被豁免的门可能从所有执行路径消失

- 处置: check_local_mirror 增 R10 门禁规则：$skip 每道门在某个工作流（剥注释后）里必须有一行 scripts/<门>.mjs 且不含 --self-test，违者进 skippedNeverRuns；自检新增 4 条断言（skippedRunsOk / skippedSelfTestOnlyCaught / skippedNeverRunsCaught / skippedCommentOnlyCaught），并用删掉 ci.yml 两行的负向验证钉住

#### ISS-issuesjsonl-807cd6ee [major] RELEASE（closed）

两条线的占号在本地看不见：claim 前不核远端，撞号只能在 push 冲突时暴露

- 处置: tags.py 的 claim 已加四道远端校验（fetch 后读 origin/main：claimed 非空且不同号拒、同号但非本线拒、远端 next 不同号拒、不高于已用最大版本拒），实测本地 claim 0.1.306 rc=2 且文件零改动；结构性缺口（表只有一个 claimed 槽）另记 nit

#### ISS-issuesjsonl-85bf217f [major] release（closed）

撞号防护只存在于不入库的临时脚本里：换机器就没了，claim_version.mjs 已入库

- 处置: scripts/claim_version.mjs 入库：claim 四道远端校验（fetch 读 origin/main）、release 按版本号降序插入、拿不到远端必须显式 --offline、isMain 守卫保证 import 安全；自检 15 条纯函数断言 + mixingProbes 声明；进 TOOL_SELF_TESTS / docs/ci.md / ci.yml，check_release_ready --verify-gates 会核它的自检、文档与 CI 接线

#### ISS-issuesjsonl-031970e3 [major] release（closed）

arange 长度在 Int32 回绕：4e9 静默返回空张量、1e10 触发十几 GB 分配，上限判据看到的是回绕后的形状

- 处置: 按 Float 算长度、转 Int32 之前判上限，core 新增 numel_cap() 作单一出处；回归用例 tensor/arange_length_sprint154_wbtest.mbt 三条（4e9 / 1e10 / 上限内不变），四目标 1228/1228；docs/errors.md 登记 arange range needs 行

#### ISS-issuesjsonl-a1c89721 [major] gate（closed）

check_errors 反向判据被同款文案顶替：删掉新消息的登记行，门仍 rc=0（共享最长片段 elements, above the）

- 处置: 反向判据改为锚点必须与源文件同行（anchorVerdict + scanAddedLines 取 +++ b/<path>），自检新增三条断言（同款另一条 / 只有文件没锚点 / 两段齐全）；负向验证：删登记行后 rc 从 0 变 1

#### ISS-issuesjsonl-b6ca0afb [major] release（closed）

cat 首轴 Int32 累加回绕：4 个 [2^30,0]（numel 为 0，免费构造）拼出 [0,0] 空张量，40 亿行的请求静默变成空

- 处置: total 改 Int64 累加，写回 out_shape 前判 numel_cap 并抛 cat result needs N rows in the first axis；门禁登记 docs/errors.md 的 cat result needs 行；回归用例 tensor/cat_reshape_numel_sprint155_wbtest.mbt 三条（4x[2^30,0] / reshape 回绕形状 / 合法拼接不变），四目标 1231/1231

#### ISS-issuesjsonl-b929975f [major] release（closed）

concat 拼接轴 Int32 相加：2^31 回绕成负数，用户看到的是「负维度」而不是「首轴装不下」，排查被带偏

- 处置: 拼接轴改 Int64 求和并判 numel_cap，抛 concat result needs N elements on axis d；门禁登记 docs/errors.md；回归用例 ops/concat_broadcast_limit_sprint157_wbtest.mbt 三条（concat 越限 / 广播乘积 2^32 / 合法路径不变），四目标 1238/1238

#### ISS-issuesjsonl-ab980645 [major] process（closed）

ops 的形状越限护栏在覆盖率报告里是未覆盖行：每一轮都要等到某个入口撞出 PanicError 才知道该修哪里

- 处置: 新增 ops/shape_limit_contract_sprint158_wbtest.mbt：8 个放大形状入口（broadcast / pad 单轴多轴 / cat / concat / conv2d 两种 padding / stack）逐个喂越限输入，断言必须落 TorchError 或形状自洽返回；PanicError 会让进程退出，故文件跑完即证明；四目标 1239/1239；0.1.314 发布

#### ISS-issuesjsonl-131c17fd [major] release（closed）

ops/util.mbt::numel_of 是 Int32 累乘的静默回绕：越限时算出一个看起来合法的缓冲长度，报错点离出错点隔好几层；且按轴累乘会把带 0 轴的空张量误判越界

- 处置: 规则与用例固化：numel_of 改 Int64 逐步累乘、超 numel_cap 抛 InvalidArgument（文案与 core.numel 逐字一致），0 轴先短路避免误判；broadcast_index_map 同步带 raise；docs/errors.md 该消息实现位置补 ops/util.mbt；回归用例 ops/numel_of_judge_sprint160_wbtest.mbt 三条（越限/0 轴与合法/继承判据），四目标 1242/1242；0.1.316 发布

#### ISS-issuesjsonl-03a1722e [major] process（closed）

第二个本地/CI 判据不对称：CI 跑 moon check --deny-warn（13 警告=13 errors），本地跑不带 --deny-warn 的版本，0.1.314 的 CI 红因就是这个

- 处置: 规则固化：AGENTS.md 明写 CI 用 moon check --deny-warn --target 每目标、本地单门不带它就等于放松判据；release-ready 增加 mixingChecked 与 mixingHint 让「未检查」不再与「干净」同形；发版前跑 quality_gate.ps1（29/29）；0.1.319 发布后 CI 全绿

#### ISS-issuesjsonl-48281447 [major] release（closed）

tensor/view.mbt 的 numel_of 是第三份 Int32 累乘：zeros([0]).reshape([65536,65536]) 通过校验（0==0），越限要等下游 @core.numel 才拒

- 处置: 规则与用例固化：view.mbt 的 numel_of 改 0 轴短路 + Int64 逐步累乘 + 超 cap 抛 InvalidArgument，与 core.numel 同一判据；permute_data 改用 data.length 不重算；docs/errors.md 实现位置补 tensor/view.mbt；回归用例 tensor/view_numel_judge_sprint164_wbtest.mbt 三条，四目标 1247/1247；0.1.320 发布

#### ISS-issuesjsonl-9dbf3a18 [major] release（closed）

gather / embedding_gather 的索引范围判据写在 to_int 之后：to_int 会饱和（2^32 到达 2147483647），判据测的是饱和器不是索引，消息报的是用户从未写过的数；embed_index_wbtest 把这个饱和值当契约钉住了

- 处置: 判据移到 Double 域：gather 与 embedding_gather 都改判 raw < 0.0 || raw >= limit.to_double() 后再转换，消息原样回引用户给的值，inf 由范围检查落网；删掉 gather 循环后的重复范围检查（一条规则只留一处）；回归用例 ops/index_range_double_domain_sprint167_wbtest.mbt 两条覆盖 2^32/2^31/-1e10/inf/越界一位/负/1.5/NaN 与合法路径，embed_index_wbtest 的 inf 断言改为 Infinity；四目标 1255/1255；0.1.323 发布

#### ISS-issuesjsonl-6068f442 [major] release（closed）

ir/exec.mbt 的属性转换（20 处 attr().to_int()）与 take_rows 的索引张量也先转换后判范围：程序直接 add_node 的图不经过 ints_of，2^32 的 stride 到下游是 2147483647，消息回引用户从未写过的数

- 处置: 新增 int_attr_value / attr_int 两个入口：先判 v != v.floor()、再判 Int32 范围、最后才 to_int，消息点名属性并原样回引；20 处调用点全部换过来，what 按上下文逐个取；int_values 的范围判据与整数判据并排；docs/errors.md 登记 must be an integer, got 与 is outside the Int32 range 两行；回归用例 ir/exec_attr_int_sprint168_wbtest.mbt 两条；四目标 1257/1257；0.1.324 发布

#### ISS-issuesjsonl-a4e954e3 [major] release（closed）

accum 一族（train_epoch_accum / train_epoch_mse_accum / fit_validated_accum）缺 batch_size 判据：batch_size=0 被报成 micro_batch 8 exceeds batch_size 0，指向合法的默认值，真正越界的参数没被点名

- 处置: 三处都补 batch_size <= 0 判据并排在 micro_batch 判据之前（两个同时非法时先点名真正出错的参数）；与 batching/evaluate/confusion/regress 四处的既有判据对齐；docs/errors.md 登记 batch_size must be positive, got；回归用例 train/accum_batch_size_sprint169_wbtest.mbt 两条覆盖四种越界组合与合法路径；四目标 1258/1258；0.1.325 发布

#### ISS-issuesjsonl-7a3eef1d [major] REFACTOR（closed）

占权重的层（Conv2d/Linear/BatchNorm2d/MHA embed_dim）构造期不判尺寸，kernel_size=0 会建出比输入更大的 bias 广播层

- 处置: 已修：nn/conv.mbt 补 Conv2d 五条构造判据、nn/linear.mbt 补两条、nn/norm.mbt 补 BatchNorm2d num_features、nn/attention.mbt 补 embed_dim；用例 nn/layer_ctor_guards_sprint170_wbtest.mbt 5 条钉住（含 kernel_size=0 原本会产出比输入更大的 bias 广播层这一条的对照），docs/errors.md +9 行，发版 0.1.326

#### ISS-issuesjsonl-ec342262 [major] REFACTOR（closed）

判据归责错位：TransformerBlock 的 embed_dim=0 被报成「ffn width」，heads 与 BatchNorm1d 的 num_features 由被委托的层报错

- 处置: 已修：nn/transformer.mbt 加 embed_dim 与 heads 两条（排在 ffn 宽度之前）、nn/batchnorm1d.mbt 加自己的 num_features 判据；用例 nn/ctor_blame_sprint171_wbtest.mbt 4 条钉住（含 ffn_dim=-3 仍报 ffn、整除消息保持原样两条反向断言）；docs/errors.md +3 行；发版 0.1.327

#### ISS-issuesjsonl-f0c65b20 [major] REFACTOR（closed）

SGD::new 不判 weight_decay：负值把权重推向增长（实测 1.0 一步变 1.5），Adam/AdamW/RMSprop 都已拒

- 处置: 已修：optim/sgd.mbt::SGD::new 补正向写法 !(weight_decay >= 0.0)，位置在 nesterov 之后与 Adam 顺序一致；用例 optim/sgd_weight_decay_sign_sprint172_wbtest.mbt 2 条钉住（负值与 NaN 均拒 + 同参数同零梯度下 +0.5 让 1.0 变 0.5，钉住「符号决定方向」而不只是钉门）；docs/errors.md +1 行；发版 0.1.328

#### ISS-issuesjsonl-c95c2c07 [major] RELEASE（closed）

optimizer load_state_json 直接赋值 lr，绕过 require_close：payload lr=-0.5 让下一步反着走（1.0->1.5）、0.0 冻死、+inf 变 -Infinity

- 处置: optim/state.mbt 新增 state_lr(obj) 判 lr>=0 且 <+inf（0 放行，cosine 的 min_lr=0 是合法终点），三处调用点换成它；用例 optim/lr_judgement_sprint173_wbtest.mbt 第 1 条钉住负值与 Infinity，第 2 条钉住 0.0 放行且参数不动（对照组 0.5）

#### ISS-issuesjsonl-5138b7a6 [major] RELEASE（closed）

四个构造器与三个 set_learning_rate 的 lr 判据 !(lr > 0.0) 放过 +inf，接受无穷步长

- 处置: optim/groups.mbt 新增 judge_learning_rate(lr, what)：先 lr>0 保留原文，再 lr<+inf 报 must be finite，七处调用点全部换掉；用例 optim/lr_judgement_sprint173_wbtest.mbt 第 3 条钉住七个入口拒 inf、且 0 与 -0.5 仍报 must be positive

#### ISS-issuesjsonl-21c6784f [major] RELEASE（closed）

Adam 的 load_state_json 只 check_buffer_layout 不判 v 的值：v=-1 被接受，一步后参数变 NaN（RMSprop 的 square_avg 判了同一个量）

- 处置: optim/state.mbt 新增 check_second_moment(buffers, key) 逐元素判负值，v 与 square_avg 共用，RMSprop 内联扫描删除且消息不变；用例 optim/state_second_moment_sprint174_wbtest.mbt 第 1 条钉住两处同句、第 2 条钉住负 m 仍合法（防判据过界）、第 4 条钉住发散矩仍可读（防后来者加 finite 破 S64）

#### ISS-issuesjsonl-ed281d5e [major] RELEASE（closed）

train 的 peek_in 判 step < 0 与 epoch < 0：+inf 与任何超 2^31 的有限数被 to_int() 饱和成 2147483647，续训位置与全部调度器曲线静默错位

- 处置: train/training_state.mbt::peek_in 两个计数器改成 0 <= x < 2^31，负数沿用原句；用例 train/training_step_bounds_sprint175_wbtest.mbt 三条（inf 两条分别拒、3e9 有限越界也拒、边界 2147483647 合法 / 2147483648 拒）

#### ISS-issuesjsonl-430fac84 [major] RELEASE（closed）

ReduceLROnPlateau 的 load_state_json 四个计数器只判 x < 0：+inf 与超 2^31 的有限数被 to_int() 饱和，bad 饱和让续训立刻降到 min_lr、cooldown_left/reductions 饱和让之后永不降档

- 处置: core/shape.mbt 新增 count_fits_int32（0 <= value <= numel_limit）；plateau 四个计数器各判一次，消息 plateau state records {what}={value}，负数保留原 IoError 原句；state.mbt 与 training_state.mbt 改用同一谓词。用例 optim/plateau_counters_sprint176_wbtest.mbt 三条（inf 与 3e9 逐计数器被拒、2147483647 合法、负数原句）

#### ISS-issuesjsonl-4eefb1a8 [major] SPECIFY（closed）

conv2d / max_pool2d / avg_pool2d 各自把 kernel 越界判了两遍，两处 raise 同一句消息，第二道在算术上恒假（死守卫）

- 处置: 已删三处第二道守卫（conv2d:53-55 / max_pool2d:236-238 / avg_pool2d:32-34），原处留注写明 padded_h-kh>=0 与 stride>0，用例 ops/pool_refusals_sprint182_wbtest.mbt 与 ir/graph_refusals_sprint182_wbtest.mbt 钉住删除后行为不变

#### ISS-issuesjsonl-40762f97 [major] SPECIFY（closed）

model_from_json_string 重复解析 graph.inputs，四条 raise 因 graph_from_json 先执行而永不可达，同一字段两套错误词汇

- 处置: 抽出 pub fn input_shapes_of（serialize.mbt），graph_from_json 与 model_from_json_string 共用；model.mbt 那条解析路径与四条消息一并删除；用例 ir/model_shape_envelope_sprint183_wbtest.mbt 四条钉住存活词汇（含合法文档仍装载），被删那套若加回立刻与四条冲突

#### ISS-issuesjsonl-dd73118f [major] VERIFY（closed）

deserialize 对 fingerprint 存在但非数字静默跳过，重排 data 后写一个字符串即可关闭 0.1.336 的重排检测

- 处置: format.mbt 的 fingerprint 非数字分支由 None => () 改为 raise（新消息 fingerprint is present but not a number…），并用两条断言钉住：字符串与 null 两种值；缺字段仍放行由第三条断言钉住；用例 tensor/fingerprint_field_sprint184_wbtest.mbt；删字段这条边界写入 docs/errors.md 该行已知边界

#### ISS-issuesjsonl-48a081fa [major] VERIFY（closed）

S182 删 ops 侧死守卫时未全仓搜同模式，ir/shape_infer.mbt 仍留两份同句死守卫（max/avg pooling）

- 处置: 删除 ir/shape_infer.mbt 的 MaxPool2d/AvgPool2d 两处第二道守卫（各留注释写明 k<=x[2]+stride>=1 ⇒ oh>=1 与它来自 S182 已删的 ops 侧）；infer_shapes 索引边界改为注释说明保留理由；用例 ir/shape_refusals_sprint185_wbtest.mbt 三条钉住 Conv2d/pool 存活句子与 add_node 引用拒绝；并把 conv_refusals_sprint181 文件头的「走不到不必测」规则改写为已被证伪两次

#### ISS-issuesjsonl-bd4470e5 [major] pre-release（closed）

einsum的六条拒绝中,对角形式分支与label_in命中分支零覆盖,四条无测试守着

- 处置: 新增 ir/einsum_refusals_sprint186_wbtest.mbt（3 条测试 / 7 组断言）逐行钉住六条拒绝，并用一条 spec ij,jj->i 同时到达对角分支与 label_in 的命中分支；测试还断言尺寸检查先于对角检查这一顺序。规则：凡是覆盖率清单上零覆盖的 raise，先问它是不是唯一一道——是则必须有用例守着，不再是

#### ISS-issuesjsonl-241beb95 [major] pre-release（closed）

confusion_matrix 的 classes 按批覆盖，批次间类别数变化时静默错位且无报错

- 处置: train/confusion.mbt 首批定宽，后续批次宽度不一致即 raise confusion_matrix class count changed between batches；用例覆盖双向（2→3、3→2）与同宽两批、单批；docs/errors.md 已登记该消息；顺带删除因此变为恒假的 predicted 越界检查（第二道判据），原处留注写明算术。阈值：类别数任一方向变化都必须拒，不接受只判变宽。

#### ISS-issuesjsonl-9cb87a0b [major] pre-release（closed）

core/shape.mbt 与 ops/util.mbt 各有一份走不到的 out_strides==0 分支，S181 只在 ops 侧留了注释而全仓搜因标识符改名漏了第二份

- 处置: 两处死分支一并删除并各留注写明算术（contiguous_strides 的 stride==0 蕴含某后继维为 0，进而 numel==0，外层循环不进入）；规则改写为「删守卫之后要搜的是算术不是行文」——线索形状是 contiguous_strides(...) 喂给一个 ==0 判断，标识符可自由改名，这一对里两个都改了；阈值：行为零变化，1325/1325 与 reduce_grad_to_shape 的 5 条、broadcast_index_map 的 2 条断言全部保留；同类核过的四项（ops/einsum dim==0、optim/sgd None 分支、nn/init None、ir/planner last<0）逐一写明为何保留。

#### ISS-issuesjsonl-893de110 [major] pre-release（closed）

fit_validated_accum 的 batch_size/micro_batch 三条判据零覆盖，是 batch_size 判据家族的第三份（S169、S182 各测过一份）

- 处置: 新增 train/accum_validated_batch_sprint190_wbtest.mbt（3 条测试 / 7 组断言），逐行钉住 batch_size<=0（0 与 -3）、micro_batch<=0、micro_batch>batch_size，并断言判据顺序（0/0 归咎 batch）与边界（4/2 合法、3/3 相等不切片）；规则：该族三份至此全部有用例，下次遇到 batch_size 判据先 grep 家族不再补第四份；阈值：顺序必须有断言，因为两段对调不会被功能用例发现。

#### ISS-issuesjsonl-1af9c1b9 [major] pre-release（closed）

assert_ops_check 的失败分支结构不可达——它既是表的唯一来源又是断言者，而表全过，两条 detail 分支零覆盖

- 处置: 拆出 pub fn assert_op_checks(rows) 并让 assert_ops_check 委托它，失败行可注入、调用方可断言子集；新增 gradcheck/assert_ops_check_sprint191_wbtest.mbt（4 条测试 / 8 组断言）覆盖两条 detail 分支（数值故意不同以免反写漏检）、不早退、空表；docs/errors.md 补登 gradcheck failed for \{row.name()}: \{detail}（首次按 \{name} 写被 check_errors 拦下，证明门禁要求文档插值名与源码逐字一致）；规则：既有失败路径零覆盖时可以拆开入口而不是造假的检查表；阈值：去覆盖 2→0。

#### ISS-issuesjsonl-747d439e [major] pre-release（closed）

Dropout::new 用无种子的 chacha8()，两个 Dropout 层从同一随机流起点出发，遮罩逐位相同：dropout 的独立噪声在层间消失，正则化静默退化，无报错

- 处置: Dropout::new 加 seed~ 参数并与 Linear::new 同约定：seed >= 0 复现、默认 -1 用 -1 - fresh_id() 在负半轴派生新流（显式正 seed 撞不上）；tensor.seed_bytes 提升为 pub 供 nn 构造同形密钥。用例 nn/dropout_stream_sprint193_wbtest.mbt 五条十一组：两层不共遮罩、十层两两不同、seed 复现与分离、单层前向仍推进、p=0 恒等与 NaN 仍被拒。门禁阈值：quality_gate 29/29、moon test 1338/1338、moon publish 200 OK。规则：实例内部保存流只解决 per-call，per-instance 需要每个实例有不同起点

#### ISS-issuesjsonl-88d67202 [major] src（closed）

复合层用固定常数当默认种子：两个默认注意力逐位相同、seed=211 别名、顶端回绕让三子层同流

- 处置: 派生收进 nn/seed.mbt 的 sub_layer_anchor / sub_layer_seed，MHA 与 TransformerBlock 共用；规则：默认种子必须由 fresh_id 派生而非常数（chacha8 对任何负 seed 同流，故不能用负数当「不复现」的派生值）；判据为三条用例先验能失败——锚点换回 211 第一条红、sub_layer_seed 换回 Int32 加法第二条红；阈值：四个子层两两之间必须逐位不同。

#### ISS-issuesjsonl-72780503 [major] RELEASE（closed）

LSTMCell/GRUCell 的默认种子也是固定常数 401/407（S199 同族第三、第四处）：两个默认单元逐位相同，seed=401/407 是默认值别名

- 处置: 已修：nn/lstm.mbt 与 nn/rnn.mbt 的 base 改由 nn/seed.mbt 的 sub_layer_anchor 派生（x_proj offset 0、h_proj offset 2），不再写 401/407 常数。用例 nn/seed_recurrent_sprint200_wbtest.mbt 钉住（2 条 / 14 组断言：两个默认单元不同、seed=401/407 不再等于默认、x_proj 与 h_proj 不同、顶端不回绕）；负向验证 LSTMCell 换回 407 即红。规则沉淀为门禁 scripts/check_seed_defaults.mjs（seed-defaults-gate@1）：扫 9 个源码目录抓 if seed < 0 { 整数 }，自检 4 样本要求恰好 2 命中，接入 quality_gate.ps1 与 CI

#### ISS-issuesjsonl-bc9e7119 [major] RELEASE（closed）

topk 与 row_topk 对 NaN 的判定不一致且都不可用；docs/limits.md 写的「按索引顺序退化」没有任何输入能产生

- 处置: 已修：ops/topk.mbt 的插入排序与 train/topk.mbt 的 row_topk 都改成显式判 NaN（NaN 是最大值，largest 真排最前、假排最后，多个 NaN 之间保留低索引在前），与 max/argmax 口径一致。用例 ops/topk_nan_order_sprint202_wbtest.mbt（4 条）与 train/topk_nan_row_sprint202_wbtest.mbt（3 条）钉住，含梯度落点与多 NaN 保序；规则沉淀为 docs/limits.md 第 27 行按实测重写（原「按索引顺序退化」删除并写明 0.1.358 前的两种坏法）。负向验证：ops 翻 NaN 分支 5 处红、train 换掉 best_v 判断 2 处红

#### ISS-issuesjsonl-f393987b [major] VERIFY（closed）

同一判据两张表：shape_infer 九处属性读取仍是裸 to_int()，max_pool2d kernel=2.5 装载即过、执行才拒，reshape 目标 2.5 被截成 2 后报成元素数不对

- 处置: 判据移入 ir/attr.mbt 由执行与推断共用；shape_infer 九处改走 attr_int/int_attr_value，dim_of 加 what；permute 判定次序对齐；新增用例 ir/shape_infer_attr_int_sprint205_wbtest.mbt 断言两侧同一句话（197/197、1356/1356），rules 记入 CHANGELOG 0.1.360 与 roadmap Phase 12

#### ISS-issuesjsonl-4af86bf7 [major] VERIFY（closed）

narrow 的上界 start+length 在 Int32 里回绕，两侧抄同一句因而一起放行，执行侧越界读是 panic 而非 TorchError

- 处置: 已修：ops/index.mbt 与 ir/shape_infer.mbt 都把上界算在 Int64（end = start + length），越界即拒，消息里的 {end} 是真值 2147483648。用例钉住：ir/narrow_range_overflow_sprint209_wbtest.mbt 断言两条路同一句话 + 合法对照；ops/ops_index_wbtest.mbt 新增窄口越界用例（不经 IR）。docs/errors.md 新增 narrow 行。门禁：本地 37/37、check_errors ok

#### ISS-issuesjsonl-cb3a3a65 [major] GATE（closed）

check_errors 反向核对只扫以 raise 开头的新增行，改消息字面量时 checked=0，门绿但没看（三层原因互相依赖）

- 处置: 已修：scripts/check_errors.mjs 改为按 raise 语句扫描（上下文行可开头、括号平衡先剥字符串、diff 取 --unified=3）。检查器自检新增三条探针（上下文头+新增消息/删除消息/带括号跨行）并进 allOk 与 JSON；负向验证打真文件：--since=v0.1.363 从 checked=0 变为 1，删掉 docs/errors.md 的 narrow 行即红并点名锚点与源文件。门禁 37/37、check_release_ready --verify-gates ok

#### ISS-issuesjsonl-376fef9d [major] S235（closed）

GRUCell 前向的门切片位置无判据: 2*hidden 改成 2/hidden 存活; 既有用例只问形状/动过/零状态等价/四参数有梯度, 从未读具体数值

- 处置: 已补用例 nn/gru_reference_sprint235_wbtest.mbt 两条 (手写参考实现逐元素对 + 三片切片互不相同), 破坏 :89 与 :90 各一点名 :22, 复扫 rnn 6/6

#### ISS-issuesjsonl-2cf8666b [major] RELEASE（closed）

tag 被 force 移动后 Release 工作流不幂等：GitHub Release 步骤 409 直接红，后面 publish/install 全 skip

- 处置: release.yml 的 Create release with evidence 改成幂等：gh release view 成功则 gh release upload --clobber 覆盖三份证据并 edit 标题，失败才 create；实测 2026-12-29 对同一 tag v0.1.402 重跑 release.yml（run 52464195450）四个 job 全 success（此前 409 会让 Publish / Install 被 skip）。沉淀：release.yml 该步骤的注释写明「publish 是 needs: release，create 409 会把注册表拖后一个版本」，用例侧由 Release 工作流自身每一步的 conclusion 承担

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

#### ISS-issuesjsonl-a596e5ff [minor] VERIFY（closed）

PC-3 的绝对值基线没有机器状态前置条件，连续三轮整体 1.6–2.0x 超标

- 处置: 整机负载不再影响单项判定：PC-3 新门禁先算可判项 r 的中位漂移，超 reference_drift_max_ratio 阈值 1.15 且项数达 8 时剥离漂移只看单项超 1.35 的项，无则记 machine-slow 不可判定；回归用例为 self-test 的 driftNotJudged 与三场景 A/B 实测，负载正常时输出逐字不变

#### ISS-issuesjsonl-25762f1e [minor] VERIFY（closed）

uniform 是唯一不带 device~ 的构造器（rand / randn / zeros / full 都带）

- 处置: （未写处置）

#### ISS-issuesjsonl-50b9d20a [minor] VERIFY（closed）

PC-3 单指标抖动仍可越线（本轮首次 1.47x，重测 1.03x），基线绝对值的机器状态前置未解决

- 处置: 单项抖动在整机同向漂移下不再越线判红：新门禁拿中位漂移做基线剥离，只有相对漂移仍超 1.35 阈值才判回归；回归用例 driftQuietOk 与 driftOutlierCaught 覆盖 1.12x 不报与 2.00x 仍报

#### ISS-issuesjsonl-08473b8d [minor] DISCOVER（closed）

「已由测试与文档钉住」被当成「有意设计」的口径过宽：S70 的 copy 就是被钉住的错误语义

- 处置: （未写处置）

#### ISS-issuesjsonl-d93ee317 [minor] VERIFY（closed）

性能门禁在本机已到「同一份代码一会儿红一会儿绿」的程度：五次复跑两档全绿只有一次

- 处置: （未写处置）

#### ISS-issuesjsonl-34a1bbf3 [minor] DISCOVER（closed）

同一形状的外部写入点只剩 Embedding::load_table 一处绕过 cast_value（best/sweep 的快照回写已在 0.1.227 修）

- 处置: 确认行为正确而非未修：weight.dtype 只可能是 F32（Embedding::new 用 uniform 默认 dtype，nn/embedding_table_dtype_sprint88_wbtest.mbt 断言 emb.table().dtype == @core.F32），而通过浮点检查的表只有 F32/F16/BF16，后两者是 F32 子集，F32.cast_value 对它们恒等——因此直接搬 Double 与 cast 等价，构造不出可观测差异；已在 nn/embedding.mbt 就地写明前提与「若加低精度权重必须改成 cast_value」的用例条件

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

#### ISS-issuesjsonl-42153370 [minor] VERIFY（closed）

PC-3 第一批在 39% 负载上红了两项、降负载后第二批全绿：绝对基线仍缺机器状态前置条件

- 处置: 整机负载不再影响单项判定：PC-3 新门禁先算可判项 r 的中位漂移，超 reference_drift_max_ratio 阈值 1.15 且项数达 8 时剥离漂移只看单项超 1.35 的项，无则记 machine-slow 不可判定；回归用例为 self-test 的 driftNotJudged 与三场景 A/B 实测，负载正常时输出逐字不变

#### ISS-issuesjsonl-cd692d76 [minor] GREEN（closed）

整性检查先于范围检查，两条新用例的期望句子要跟着改（-0.5 报 "is not an integer" 而非 "outside"）

- 处置: （未写处置）

#### ISS-issuesjsonl-ab55b8e4 [minor] DISCOVER（closed）

train 侧读标签仍是 to_int 直读：targets_i32 / accuracy / top_k_accuracy 与损失的口径不一致

- 处置: （未写处置）

#### ISS-issuesjsonl-b5570d01 [minor] VERIFY（closed）

check_errors 看不见以插值开头的错误消息（`"\\{what} target class …"` 的静态前缀长度为 0）

- 处置: （未写处置）

#### ISS-issuesjsonl-8350d3a9 [minor] RETRO（closed）

`.csiv` 的文本文件在 ledger 提交之后被整份改成 LF，下一次 diff 变成 577/721 行全翻转

- 处置: 台账文本已按 LF 归一（.csiv/issues.jsonl 实测 crlf=0 / lf=219，state.json 同样 crlf=0），.gitattributes 已把全仓钉成 LF，check_eol 正式跑 562 文件 problems=[]；此后不再出现整份翻转的 diff

#### ISS-issuesjsonl-484ac588 [minor] GREEN（closed）

空批把 0.0/0.0 = NaN 折进 running_mean，running_var 却一点没动（S77 count == 1 的上一格）

- 处置: （未写处置）

#### ISS-issuesjsonl-ef780339 [minor] DISCOVER（closed）

update_running 是 pub，单独调用时传 rank < 4 的张量仍会越界读 shape[3]

- 处置: （未写处置）

#### ISS-issuesjsonl-1becfbe1 [minor] DISCOVER（closed）

ops.batch_norm 对 N = 0 仍算出 NaN，只是落在空输出缓冲里没被写——空批在 ops 层没有明确口径

- 处置: 空批语义钉成回归：ops/batch_norm_empty_batch_sprint151_wbtest.mbt 三条用例（N=0 / H=0 / W=0 三形状返回同形状空张量、空批 backward 后 gamma/beta 梯度为 0 且 input 梯度为空、非空批不受影响），四目标 1222/1222 通过；ops/norm.mbt 就地注明 NaN 靠缓冲为空兜住，接 running stats 前必须先分 per_channel == 0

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

#### ISS-issuesjsonl-cccb8a50 [minor] DISCOVER（closed）

arange 的 start = NaN 与 step = +inf 仍静默返回空张量，没说要不要拒

- 处置: 同上：arange start/end/step 三条有限性断言，测试见 tensor/arange_nonfinite_sprint153_wbtest.mbt（非有限 start/end/step 各一组，旧实现在这三组上全部返回空张量），docs/errors.md 已登记

#### ISS-issuesjsonl-752c22ba [minor] GREEN（closed）

两个归一化层的 eps 完全没有值域，LayerNorm 的 normalized_shape 也没有下限

- 处置: （未写处置）

#### ISS-issuesjsonl-697f8ecb [minor] RELEASE（closed）

eps = +inf 在两个归一化层里静默返回全 0，而门禁只挡了负值与 NaN

- 处置: （未写处置）

#### ISS-issuesjsonl-b48dc08e [minor] VERIFY（closed）

PC-3 第一批单项假红（native/plan DP 1.53×），重采第二批即全绿——S80 那条 open 的又一例

- 处置: 整机负载不再影响单项判定：PC-3 新门禁先算可判项 r 的中位漂移，超 reference_drift_max_ratio 阈值 1.15 且项数达 8 时剥离漂移只看单项超 1.35 的项，无则记 machine-slow 不可判定；回归用例为 self-test 的 driftNotJudged 与三场景 A/B 实测，负载正常时输出逐字不变

#### ISS-issuesjsonl-3fb6885f [minor] DISCOVER（closed）

Embedding::load_table 只比形状不比 dtype：i32/i64/bool 表被当成向量装进 f32 权重

- 处置: S88 已修：nn/embedding_table_dtype_sprint88_wbtest.mbt 断言 i32/i64/bool 表按 dtype 装载、不被当成 f32 向量；本条属台账滞后，关闭时不改代码。关闭原因标注更正：S215 用 --match seed=0 批量关账时该关键词也命中本条 detail，属误标（后续只用显式 id）。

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

#### ISS-issuesjsonl-eb636410 [minor] VERIFY（closed）

发布门的 vcs.dirty 不区分代码与过程文件：只改 .csiv 台账也会被判决为工作区不干净，与 SKILL 要求发现问题立刻落盘 issues.jsonl 在每次发布前必然对撞，逼出两次台账提交

- 处置: inspectVcs 分出 dirtyProcess：新增 PROCESS_PREFIXES/porcelainPath/splitProcessDirty，只对 code 报问题，报告带 vcsProcessOnly；新增 6 条自检用例 processOnlyOk/bothCaught/splitCorrect/splitPath/wiredProcessOnlyReleased/wiredProcessNoSlip 钉住，并把只看要发的东西写进 docs/ci.md 的 vcs 判据

#### ISS-issuesjsonl-cbd1754f [minor] VERIFY（closed）

--auto-bump 只挂在 local <= remote 一条分支上，local > remote 时报 same-version-different-content 却不读该参数，note 还建议去加 --auto-bump patch：建议与执行断开

- 处置: bump_version 增加 apply 参数使 --dry-run 不落盘；新增 bump_then_publish 统一四处升版路径（publish 的 local>remote 与 local<=remote、auto 的两处 same==False），note 改为给出可执行动作；技能全套回归 151/151 不降

#### ISS-issuesjsonl-231b10fb [minor] VERIFY（closed）

quality_gate.ps1 把只打印的 moon version --all 包成 Invoke-Step，进了 passed steps 计数；一步什么都没验却让 24 这个数多了一

- 处置: 移出 Invoke-Step 改为 info only 打印；汇总改为 passed steps N / N；新增镜像规则 R9 nonAssertingSteps 与 3 条自检用例钉住（合成样本点名、真实文件不误报、步骤数下限）

#### ISS-issuesjsonl-05e4061b [minor] VERIFY（closed）

发布门只查 tagIsAncestor，tag 之后再有源码提交照样绿；而 release.yml 四个 job 都 ref: tag、构建的是 tag 那份，与本地 moon publish 的磁盘代码不是同一份

- 处置: readVcs 新增 commitsAfter 与 commitsAfterAny（rev-list --count 排除 .csiv），inspectVcs 对 commitsAfter>0 报两条路发出两份；报告加 commitsAfterProcessOnly；自检新增 4 条用例 behindCaught/behindQuiet/wiredBehindCaught/wiredBehindProcessOnly 钉住

#### ISS-issuesjsonl-771932c5 [minor] RETRO（closed）

S120 归档首行无任务号，归档归属不可从内容核实

- 处置: 把 S120 归档首行补成任务号，101203 变 101198 字节仅 1 行差异；由新增判据 ledgerArchiveProblems 抓出，钉住用例为 self-test 的 untitledCaught 断言，该断言要求首行缺任务号必须报错而不是静默放过

#### ISS-issuesjsonl-ba6cf7f5 [minor] RETRO（closed）

中位数判据在少于 8 项时会把单项回归读成整机漂移

- 处置: 加 DRIFT_MIN_ITEMS 下限 8，样本不足时不许走漂移分支照常逐项判；钉住用例为 self-test 的 driftNeedsSamples 断言，2 项里 1 项慢 1.5x 必须判红且 skipped 为假

#### ISS-issuesjsonl-1bef5bab [minor] RETRO（closed）

修一类缺陷时只修报出来的四门，扫全门才发现 check_bench / check_release_evidence 漏网

- 处置: 本条已沉淀为规则：修「参数被静默忽略」这类缺陷必须枚举全部 check_*.mjs 入口（本轮十三门逐一 --self-test a 复核），并在 docs/ci.md 与该门禁段落写明该口径；新增门按 rejectSelfTestMixing 模板接入

#### ISS-issuesjsonl-6d60d01f [minor] RETRO（closed）

S141 的 argv 契约只铺到门没铺到工具：TOOL_SELF_TESTS 在另一套清单里，同族缺陷无判据

- 处置: 沉淀为规则：修「入口的参数契约」时入口集合按「能不能接受命令行」枚举——scripts/check_*.mjs ∪ TOOL_SELF_TESTS，不能按文件名像不像门枚举；本轮把 bump_version 接入 argv 与混用拒绝，docs/ci.md 的 bump_version 行写明该口径与断言

#### ISS-issuesjsonl-b6bc4b82 [minor] RETRO（closed）

前两轮围着「已出过事的那一类」扫，换成「按 SPEC 枚举每门每个能力参数」才一次扫净

- 处置: 沉淀为规则：修「参数被静默忽略」类缺陷时，枚举单位是「该入口认识的每一个参数 × 该入口的每一种模式」，不是文件名/参数位置；docs/ci.md 的覆盖口径改为条件式「凡有 --self-test 又有其它能力参数的门全部接入」，并写明三类无混用面的门

#### ISS-issuesjsonl-e243d0bd [minor] VERIFY（closed）

给自检输出加非布尔字段会打红 every(v === true) 算出的 ok：check_convbench 实测

- 处置: check_convbench 的 ok 过滤名单补 mixingProbes 并加注释；规则入库：给自检输出加字段前先看 ok 怎么算，every(v === true) 会把诊断字段判成失败；用例由该门自检 itself 钉住（mixingProbes 存在且 ok:true）

#### ISS-issuesjsonl-5b350120 [minor] RETRO（closed）

当轮能看见的不一致被写进 deferred，下一轮第一件事就是回来补上一轮的洞

- 处置: 规则入库：deferred 只收「受外部条件阻挡、现在做不了」的条目；写之前先问「下一轮修需要什么现在拿不到的东西」，答不上来就同一轮对齐。本轮已把该条从 deferred 移出并当轮修完（0.1.301），用例即两条工具侧通路实测

#### ISS-issuesjsonl-26fc6927 [minor] VERIFY（closed）

新门第一版读工作区换行：core.autocrlf 下 40+ 正常文件被判红

- 处置: 扫描改读 git ls-files --eol 的 i/ 状态；--fix 复查改字节判据（索引要 git add 才变）；用例 verdictOfIndex 五种输入 + parseEolListing 解析 + fixRewrote/fixKeptCsiv

#### ISS-issuesjsonl-29a3282f [minor] VERIFY（closed）

git checkout -- . 抹掉未提交改动（本轮第二次踩）

- 处置: 规则：负向验证与还原一律用 shutil.copyfile 备份 + shutil.move 还原，禁用 git checkout -- <path>；写入 roadmap S68n 与复盘报告，作为第二次踩坑的强制纪律

#### ISS-issuesjsonl-8d58c937 [minor] RELEASE（closed）

tags.py release 重跑会插入重复行且新行落在表中间

- 处置: 规则：release 后必须立刻跑顺序修正脚本并核对 0.1.X 行唯一；复盘记录；下次把 tags.py 的插入锚点改为「上一版本行」而不是硬编码 0.1.298

#### ISS-issuesjsonl-7649b8b1 [minor] RELEASE（closed）

tags.py release 的插入锚点硬编码 0.1.298，新版本总落在表中间

- 处置: tags.py 的 release 改为按版本号排序插入，不再依赖 0.1.298 锚点；本轮 0.1.307 插入后 check_release_tags 正式跑 problems=[] 且 next 正确推进到 0.1.308

#### ISS-issuesjsonl-f193cad0 [minor] gate（closed）

check_release_ready 的自检把工具数量写死成 1：加第二个带自检的工具即 inventoryOk=false、整门 rc=1

- 处置: 改成 inv.tools?.count === TOOL_SELF_TESTS.length；三处 inspectToolCoverage 注入样本显式传 tools:[bump_version.mjs]；check_release_ready --self-test 与正式跑均 rc=0，--verify-gates 的 tools.count=2 且 mixingDeclared=17

#### ISS-issuesjsonl-5a2ea95f [minor] create（closed）

arange 的 start/end 从未要求有限：非有限值让长度为 0，成功返回空张量，与空区间不可区分

- 处置: arange 增加三条判据（start/end 用 is_nan/is_inf，step 补 is_inf），文案 arange start|end|step must be finite；tensor/arange_nonfinite_sprint153_wbtest.mbt 四条用例钉住（两种非有限 start、两种非有限 end、无穷 step、有限边界行为不变）；docs/errors.md 登记三条消息且 check_errors 反向判据转绿；四目标 1226/1226

#### ISS-issuesjsonl-4caf5eb0 [minor] process（closed）

13 条 deprecated_syntax 警告（匿名 fn 调 raising 函数未标 raise）：三条判据全绿而它一条不少，将来会一次性变成编译错误

- 处置: 用例与门禁双固化：三轮 wbtest 的匿名 fn 补 raise（接收侧类型放宽为 () -> Tensor raise）；新增 scripts/check_deprecated_syntax.mjs（deprecated-syntax-gate@1），moon check 输出不许出现 deprecated_syntax，--self-test 纯函数断言计数与定位；同步 docs/ci.md / ci.yml / quality_gate.ps1，check_local_mirror R1 覆盖；四目标 1239/1239；0.1.315 发布

#### ISS-issuesjsonl-dcd21693 [minor] release（closed）

conv2d 负 padding 被下游误诊成 kernel larger than padded input：用户去查 kernel，真错在 padding 符号

- 处置: 规则与用例固化：conv.mbt 在参数行加 padding < 0 判据抛 conv2d padding must not be negative；docs/errors.md 登记该消息；回归用例 ops/conv_padding_sign_sprint161_wbtest.mbt 两条（负 padding 三种写法同句 / 合法路径与 stride、kernel 判据不被挤掉），四目标 1244/1244；0.1.317 发布

#### ISS-issuesjsonl-62438a4e [minor] RELEASE（closed）

quality_gate -QualityOnly 必须在 bump_version 之前跑，AGENTS.md 只写了「发版前」没写位置

- 处置: 未修，登记为流程缺口：AGENTS.md 的 Tooling 段已写明「发版前跑 quality_gate.ps1」，但未写明「在 bump_version.mjs 之前」；本轮实测 bump 后跑必红两项（mbti drift 需要 .mbti 已提交、RT-5 需要 release 已登记），reset 回 bump 前 29/29 通过。沉淀：本轮起发版序列固定为 gate → bump → release 登记，并在 .csiv/evid/S170-layer-ctor-guards.md 与本条 detail 记下两次输出对照

#### ISS-issuesjsonl-e0e8d889 [minor] RELEASE（closed）

把错误消息收进 helper 会让 docs/errors.md 登记的实现位置失效（check_errors 判「文档行的第一条路径里要有消息原文」）

- 处置: docs/errors.md 把 SGD/Adam/RMSprop 三行合并成参数化行 {what} learning rate must be positive（位置改 optim/groups.mbt），并新增 finite 与 optimizer state records lr 两行；规则已写进 .csiv/evid/S173-lr-judgement.md 第六节，check_errors 每次发版都验这条

#### ISS-issuesjsonl-7445b35a [minor] RELEASE（closed）

三个 optimizer 的 steps 判据只有 steps < 0.0：1e999 被接受，inf.to_int() 饱和成 2147483647，偏差修正恒为 1

- 处置: optim/state.mbt 新增 state_steps(obj)：0 <= steps < 2^31，否则 optimizer state records {steps} steps；用例 optim/state_second_moment_sprint174_wbtest.mbt 第 3 条钉住 1e999 与 -1 分别被拒且消息不同

#### ISS-issuesjsonl-7dd62087 [minor] RELEASE（closed）

第一版的 finite 判据撞了 S64 的规格（nonfinite_state_wbtest 两条），说明判据的边界该画在符号而不是有限性上

- 处置: 判据只画在符号上（check_second_moment），不判有限性；用例 optim/state_second_moment_sprint174_wbtest.mbt 第 4 条正面钉住 v=inf 仍可读且续训后参数不动，规则写进 .csiv/evid/S174-state-values.md 第三四节

#### ISS-issuesjsonl-26432e15 [minor] RELEASE（closed）

S174 修 optim 的 steps 时没有反扫「谁还在用同一个 to_int() 转换」——train 的 step/epoch 是同形状，晚一轮才修

- 处置: 规则固化：同族对照要在修完之后再扫一遍「谁还在用同一个转换」，写进 .csiv/evid/S175-training-counters.md 第六节；本轮据此找到 train 的 step/epoch 并一次修掉，用例 training_step_bounds_sprint175_wbtest.mbt 钉住上界

#### ISS-issuesjsonl-c5922f11 [minor] RELEASE（closed）

同一个 to_int() 上界判据写了三次字面量 2147483648.0 才被抽成 core.count_fits_int32（0.1.330 / 0.1.331 / 0.1.332）

- 处置: 抽成 core 的 pub fn count_fits_int32，判据上界复用已有的 numel_limit，三处调用点全部换掉；函数注释写明 to_int() 饱和不报错与三个受害者的版本号，core/shape.mbt 成为唯一需要读的地方

#### ISS-issuesjsonl-a2462cdc [minor] RELEASE（closed）

第一版把 plateau 的负数情形也并进新消息，撞了 state_payload_sprint32_wbtest:206 钉住的 IoError 与原句（两种坏形状该分开）

- 处置: 分两层：负数保留 plateau state records a negative counter（IoError，0.1.32 起），超范围用新句 plateau state records {what}={value}（InvalidArgument）；用例 optim/plateau_counters_sprint176_wbtest.mbt 第 3 条正面钉住原句与原错误类型

#### ISS-issuesjsonl-3cc30208 [minor] S177（closed）

core.count_fits_int32 只判范围不判整数性：小数计数器被 to_int() 静默截断

- 处置: 判据补第三段 value == value.floor()，三个读取点一行未改；用例 core/count_int32_sprint177_wbtest.mbt 判据表 + optim/fractional_counter_sprint177_wbtest.mbt 端到端，1285/1285

#### ISS-issuesjsonl-98f672f2 [minor] S177（closed）

优化器 steps=1.9 被接受并读回第 1 步，写回 JSON 时小数已抹平

- 处置: 同一判据修复覆盖，state_steps 走 count_fits_int32；用例 optim/fractional_counter_sprint177_wbtest.mbt 第 1 条（小数被拒且 steps 未动、紧跟整数仍能加载）

#### ISS-issuesjsonl-e6db6326 [minor] S177（closed）

续训 step=0.5 / epoch 小数被接受并截断，学习率曲线按错位置计算

- 处置: 同一判据修复覆盖，state_steps 走 count_fits_int32；用例 optim/fractional_counter_sprint177_wbtest.mbt 第 1 条（小数被拒且 steps 未动、紧跟整数仍能加载）

#### ISS-issuesjsonl-c9a68c7a [minor] S177（closed）

plateau 四计数器 seen=2.7 被接受并读回 2，bad 与 patience 比较晚一档

- 处置: 同一判据修复覆盖，state_steps 走 count_fits_int32；用例 optim/fractional_counter_sprint177_wbtest.mbt 第 1 条（小数被拒且 steps 未动、紧跟整数仍能加载）

#### ISS-issuesjsonl-5a4a88af [minor] S178（closed）

张量文档 shape 项接受小数：2.5 截断成 2 后与 data 长度吻合，checksum 只看 data 测不到

- 处置: shape 项补整数性判据 n != n.floor()，符号与乘积仍交 numel 原句；用例 tensor/shape_integer_sprint178_wbtest.mbt 3 条（小数拒且整数版仍加载 / 多轴 / 负维度原句），1288/1288

#### ISS-issuesjsonl-616a65a0 [minor] S179（closed）

张量文档 data 项与其 dtype 矛盾：i32/i64 小数、bool 非 0/1 被 cast_value 静默改写，checksum 求和看不见

- 处置: 非浮点 dtype 下用 cast_value(n) != n 判不可表示；用例 tensor/dtype_repr_sprint179_wbtest.mbt 4 条（三 dtype / 保住和的截断 / round trip / f32 不越界），1292/1292

#### ISS-issuesjsonl-3f60a336 [minor] S180（closed）

checksum 是求和，张量文档重排与等和替换都能通过校验（[1,2] 与 [2,1] 同为 3）

- 处置: 追加位置加权 fingerprint 字段，存在才判、缺失跳过以兼容旧文档；用例 tensor/fingerprint_sprint180_wbtest.mbt 4 条（重排 / 等和替换 / 往返 / 旧文档）

#### ISS-issuesjsonl-ebbcd057 [minor] pre-release（closed）

seed_bytes 把 seed 折叠成 seed % 1e8，导致 seed=1 与 seed=100000001 共享同一 ChaCha8 流；折叠没换来定长（补点已经定长），只丢掉高位可区分性

- 处置: 删除折叠：seed_bytes 写整个 Int32，十进制单射，最宽 11 字符 + 前缀 12 = 23 <= 32；pad 从 mut 变 let，pad<0 clamp 一并删除（for 0..<pad 负上界迭代零次，从未改变结果）。用例：tensor/seed_alias_wbtest.mbt 反转断言（1/100000001、0/100000000 必须不同；Int32 上界可复现）+ 窗内分离 + 负种子固定流。门禁阈值：quality_gate 29/29、moon test 1333/1333、moon publish 200 OK。规则：被写进测试的“规格”可能只是实现的副作用——先问它换来了什么

#### ISS-issuesjsonl-07a1fe2f [minor] pre-release（closed）

fit(seed=) 只决定批序，不进模型：模型含无种子 Dropout 时两次运行权重分叉，「seed 固定即可复现」的隐含承诺不成立；S193 之前被「所有 Dropout 共享固定流」的缺陷掩盖

- 处置: 契约化而非改行为：fit 的 docstring、usage.md 训练段、limits.md 训练语义表三处写明 seed 只管批序，重放模型需给随机层带种子（Dropout::new(p, seed=) 与 Linear::new 同约定）；不加 Module::reseed（随机流重置不是模型属性、会给所有外部 impl 增加语义可疑方法）。门禁阈值：用例 train/dropout_repro_sprint194_wbtest.mbt 两条钉住两半（无种子 assert_false 分叉、带种子 assert_true 逐位重放），quality_gate 29/29、moon test 1340/1340、moon publish 200 OK

#### ISS-issuesjsonl-183f485a [minor] docs-truth（closed）

已知边界登记表两处与代码不一致（分支已删、同臂重复登记）

- 处置: 两处台账已校正：broadcast_index_map 的零 stride 分支改为「已消除」并写明 S189 的算术理由（零 stride 蕴含 numel==0），clip_grad_norm_per_param 的重复登记合并为一行、两个用例都留在证据列。规则：删除源码分支的那一轮必须同步台账，已写入复盘；门禁方面 check_limits.mjs 只保证「引用路径存在」（103 条），「被引用的分支是否还在」无自动判据，实测代码片段回搜源码误报率 20/89，故定为阈值规则——每个 S 轮至少人工核 3 条登记，核过的在复盘里留行号。

#### ISS-issuesjsonl-e33e4940 [minor] docs-truth（closed）

limits.md 三条落伍：pool/conv 输出下界 S182 已删仍写保留，Init 不可达理由误称三种取值

- 处置: 三条已校正：pool 与 conv 的输出下界改「已消除」并写明 S182 删的是哪一道、两处算术已拆开写；初始化器 None 分支的不可达理由改写为真实路径（7 个变体，进入前已吃掉 Zeros/Normal）。规则：这条规则在 S195 复盘里已写「删源码分支的同一轮必须改台账」，本轮证明规则没被执行——因为删代码的人和核账本的人在不同轮次。改为阈值规则：每个 S 轮至少人工核 3 条并写下行号，本轮核了第 52/53/55/62 行。

#### ISS-issuesjsonl-8f3a5f79 [minor] docs-truth（closed）

equal_mask 的防御 catch 消息为 "unreachable"，零信息且不在错误表里

- 处置: 文案改为 equal_mask could not materialise {n} output values: {e.to_str()}，并登记进 docs/errors.md，check_errors 的 reverse.checked=1 认到了它。规则：不可达防御分支的唯一产出就是它被触发时那句话，消息必须能就地回答「哪个函数、什么规模、原始原因」；判据为该消息的静态前缀 >= 12 字符，使反向门禁能把它锚住（阈值由 check_errors 执行）。

#### ISS-issuesjsonl-4ca51265 [minor] docs-truth（closed）

limits.md 第 111/112 行仍写「不可达」，而守卫在 0.1.345（S185）已删

- 处置: 两条已改「（已消除）」并写明版本（0.1.345 / S185），同时补了一句更重要的区别：ops 侧同一算术是 0.1.335（S182）删的，形状推断侧 0.1.345 才删，隔十个版本。沉淀为门禁：limits-gate@2 要求标「已消除」的行必须匹配 0.1.xxx，自证带三条样本（带版本 / 不带 / 非已消除），实测删掉版本号后 rc=1 并指出具体行。规则：这个标记是承诺不是听说，阈值 = 现有 10 条已消除全部带版本，零迁移成本。

#### ISS-issuesjsonl-00b020c0 [minor] src（closed）

Linear/Conv2d 的 bias 种子在 seed=Int32::max 回绕成哨兵，bias 静默退化为未播种固定流

- 处置: 新增 bias_seed_of 在 Int64 里派生（溢出落 0，无新别名），Linear 与 Conv2d 都改用它。用例 nn/seed_derive_sprint198_wbtest.mbt 2 条 / 10 组断言，含「非负输入必得非负输出」这条抽象形式；规则：派生种子一律不得在 Int32 里做算术，边界由 Int64 + 显式溢出分支处理（与 S156 conv padding 同法）；判据为该用例先验能失败——换回 seed+1 时两条都红，阈值是 bias_same 必须为 false。

#### ISS-issuesjsonl-d797926e [minor] RELEASE（closed）

新增门禁要改三处（脚本表 / ci.yml self-test / mixingProbes）散落在三条元门禁里，只在红了之后才知道缺哪一处

- 处置: 已在 docs/ci.md 第 5 节脚本表前加「新增一道门要改三处」清单（脚本表加一行 / ci.yml 显式跑 --self-test / self-test JSON 声明 mixingProbes，并给出照着抄后跑 check_release_ready.mjs --verify-gates 的验证命令）；check_local_mirror 与 check_release_ready --verify-gates 均 ok:true

#### ISS-issuesjsonl-07de3be4 [minor] RELEASE（closed）

train/probe_s188_control_wbtest.mbt 只 println 零断言，躺了十三个版本，把测试总数抬高 1（假绿）

- 处置: 已修：删除该文件（1347 → 1346，减的是那条假用例）。规则沉淀为门禁 scripts/check_probe_tests.mjs（probe-tests-gate@1）：判据「打印了且一个断言都没有」，自检 5 条样本要求恰好抓 1 条；实测删前 rc=1 定位该文件、删后 rc=0。接入 quality_gate.ps1（33 步）与 ci.yml 的 --self-test 步，并登记 docs/ci.md 脚本表

#### ISS-issuesjsonl-1962f0a0 [minor] DOC（closed）

docs/roadmap.md 的设计过程止于 0.1.309，0.1.52-0.1.147 与 0.1.310-0.1.358 共 145 版无出处

- 处置: 补全 docs/roadmap.md：新增 Phase 0.5（0.1.52-0.1.147，96 行表）+ Phase 7/8/9/10（0.1.310-0.1.358 全 49 版，按族分组），顶部版本号改 0.1.358；规则：每次发版必须在 roadmap 追加本版小节（写进 Phase 10「这一段的数字」下的教训条），并用 check_release_tags / quality_gate 33/33 复核；提交 96fbd74

#### ISS-issuesjsonl-5f3c96bb [minor] GATE（closed）

判据的单一出处只写进了文档：ir/ 下裸 to_int() 读属性没有任何检查器，修好一处无法证明只此一处

- 处置: 新增第十六道门（检查器）check_attr_int_reads.mjs：R1 禁止 ir/ 生产代码出现 attr(...).to_int()/attrs[...].to_int()（逐处点名行号与原文），R2 要求 ir/attr.mbt 三个共享函数齐备；自检 7 条样本恰好抓 3 条，负向验证改回一处裸读即红并点名 shape_infer.mbt:254，还原即绿；接入 ci.yml、docs/ci.md 与 quality_gate.ps1（门禁 37/37）

#### ISS-issuesjsonl-d2f7258c [minor] VERIFY（closed）

conv2d 的 padding/输出尺寸/词句/错误类型在装载校验与执行两条路两套判据（0.1.312/0.1.317 只修执行侧），负 padding 装载期被放行、huge padding 原因被掉包成 kernel larger

- 处置: 已修：ir/shape_infer.mbt 的 Conv2d 分支补齐 padding<0 判据、输出尺寸 Int64 逐步乘越限即停、四句文案与错误类型对齐 ops/conv.mbt。用例钉住：ir/conv2d_infer_parity_sprint207_wbtest.mbt 断言 infer 与 exec 说出同一句话（3 条），另有合法对照用例；三条既有用例按新文案更新。门禁：本地 37/37、check_errors ok、check_roadmap_versions ok

#### ISS-issuesjsonl-5da80945 [minor] VERIFY（closed）

pad 的单轴上限 numel_cap 只有执行侧在判（0.1.312 只修 ops/pad.mbt），推断侧 Int32 回绕后接受并返回负数轴长

- 处置: 已修：ir/shape_infer.mbt 的 Pad 分支把单轴和抬到 Int64、越 numel_cap 即拒，文案取 ops/pad.mbt 原句。用例钉住：ir/pad_cap_infer_parity_sprint208_wbtest.mbt 三条（溢出/负 pad/超秩）断言 infer 与 exec 同一句话，另加合法对照；docs/errors.md 的 pad result needs 行补 ir/shape_infer.mbt。门禁：本地 37/37、check_errors ok、check_attr_int_reads ok

#### ISS-issuesjsonl-fc4aacf4 [minor] GREEN（closed）

core.numel 的上限判据在边界处没有断言：变异 <= → < 存活，[2147483647, 2] 会被当成合法并返回 2147483647

- 处置: S211 新增 core/numel_cap_edge_sprint211_wbtest.mbt（3 例）：[2147483647] 与 [2147483647,1] 合法、[2147483647,2] 必须报 needs 4294967294、0 轴仍胜出。定向破坏 <= → < 后该用例红（rc=2，得到空串而非期望文案），还原后 SHA256 一致；同 seed 变异复跑 8/8 killed、MS 1.0。库代码零改动。

#### ISS-issuesjsonl-53213256 [minor] GREEN（closed）

两个日程器的 epoch<=0 早退没有断言：变异成 < 后 CosineAnnealingLR 的 lr(0) 比 base 差 1 ulp（ExponentialLR 那条是等价变异体）

- 处置: S213 新增 optim/scheduler_epoch_zero_sprint213_wbtest.mbt：两组实测 1-ulp 对（一偏大、一偏小）断言 lr(0) 逐位等于 base，负 epoch 同口径，另加两条「过了 0 必须真的衰减」；ExponentialLR 那一处是等价变异体（pow(g,0)==1.0），已在文件头写明并保留 survived。定向破坏第 132 行后红且打出 0.11990451093250681 != 0.1199045109325068，还原 SHA256 一致；复跑 MS 0.75→0.875。库代码零改动。

#### ISS-issuesjsonl-e4fc28af [minor] test（closed）

Dropout 的 seed=0 没有断言：>= 改成 > 后 191 条 nn 用例全绿

- 处置: nn/dropout_seed_zero_sprint215_wbtest.mbt 两条：seed=0 两次构造逐位复现 + 与无种子十次里至少九次不同；定向破坏 >= -> > 后 rc=2 打出「seed=0 没有复现」，还原 SHA256 一致；证据 .csiv/evidence/s215-dropout-seed-zero.md

#### ISS-issuesjsonl-42d1a6d1 [minor] test（closed）

LSTMCell 的门序（[i;f;g;o] 的 2*hidden / 3*hidden 切片）没有数值判据：改成 / 后 193 条 nn 用例仍绿

- 处置: nn/lstm_gate_layout_sprint216_wbtest.mbt 两条解析值用例：输入通路与 h_proj 通路各放 100/200 探针，用 sigmoid(200)==1、tanh(100)==1 让四个门的 (c,h) 两两可分；四处定向破坏（103/104/109/110 -> /）逐个变红，还原 SHA256 一致；MS 0.5 -> 0.75 -> 1.0；证据 .csiv/evidence/s216-lstm-gate-layout.md

#### ISS-issuesjsonl-9757ec73 [minor] test（closed）

Conv2d 的 fan_out 只在非默认初始化下出场，而用例从未传过 init~：改成整数除后全套仍绿

- 处置: nn/conv_fans_sprint217_wbtest.mbt：同种子同形状下逐位比对「Conv2d 建层权重」与「显式 fan_in=in*k*k、fan_out=out*k*k 的 xavier_uniform 张量」，再加 fan_out=0 的非零对照；fan_in / fan_out 两处定向破坏都变红，还原 SHA256 一致；MS 0.5 -> 1.0（smallSample）；证据 .csiv/evidence/s217-conv-fans.md

#### ISS-issuesjsonl-6ee81470 [minor] TEST（closed）

einsum 的合法字母区间四个端点（A/Z/a/z）没有判据：任一端改严格不等后全套仍绿，合法 spec 会被判「不是 ASCII 字母」

- 处置: 已在 0.1.372 修复：ops/einsum_label_boundary_sprint219_wbtest.mbt 两侧钉住（四角可用 + 四邻居被拒）；五处定向破坏全红、还原 SHA256 一致、复跑 33/33 killed

#### ISS-issuesjsonl-b39c2007 [minor] TEST（closed）

scatter_add 的索引进位上界只被远远越界试过：idx == last 未测，>= 改 > 后静默写进下一行首元素

- 处置: 已在 0.1.373 修复：ops/scatter_index_bounds_sprint220_wbtest.mbt 三侧钉住（idx==last 被拒并点名 [0,last)、idx==-1 被拒且输入未变、idx==last-1 合法并落在每行最后一列）；三处定向破坏全红、还原 SHA256 一致、复跑 8/8 killed MS 1.0

#### ISS-issuesjsonl-51521374 [minor] VERIFY（closed）

ir/shape_infer.mbt 四条守卫的边界输入从未被尝试：stack 轴插入、gather 非轴越界、conv2d numel 连乘、dim_of 轴上界，四处变异存活

- 处置: 新增 ir/shape_infer_gaps_sprint221_wbtest.mbt 四条钉住：stack 用非方形 [2,3] 断三个插入位置；gather 合法侧与非轴加宽拒绝侧都断（含消息）；conv2d 用 2*2*32768*32768=2^32 只让连乘可见；dim_of 的 d==rank 断 dimension 2 out of range for rank 2。四处定向破坏各点名新用例，d>=rank->d>rank 是 PanicError。MS 0.9706 -> 0.9853（:533 不可达守卫按证据记不可达，不记缺口）。证据：.csiv/evidence/s221-shape-infer-gaps.md

#### ISS-issuesjsonl-6168d7f0 [minor] VERIFY（closed）

clip_grad_norm 与 clip_grad_norm_per_param 的 eps 写在分母里，亚 eps 区间（max_norm < norm < 1e-6）没有任何判据：改减号后梯度被反向放大、norm==1e-6 时变 inf

- 处置: 新增 optim/clip_epsilon_sprint222_wbtest.mbt 三条：全局裁剪断方向（grad 5e-7, max 1e-7 结果为正且 |g|<=1e-7）与零点有限（grad 1e-6 不变 inf/NaN），逐参数裁剪断方向并断返回范数不虚报。判据写在契约层不钉算式。定向破坏 :163 红 :55/:67、:224 红 :82，还原 SHA256 一致；优化后 optim/sgd.mbt 20/20 killed MS 1.0。证据：.csiv/evidence/s222-optim-clip-epsilon.md；scheduler 的两条 <=→< 判数值等价、写明 revisit_if，未补用例

#### ISS-issuesjsonl-221e16d3 [minor] SPECIFY（closed）

conv2d 的多通道与 batch backward 从未被梯度用例覆盖：既有用例全是 [1,1,4,4] 对 [1,1,3,3]，weight 梯度串到相邻通道、样本 1 的梯度写进样本 0 都不会被发现

- 处置: ops/conv_channel_bookkeeping_sprint223_wbtest.mbt 三条（0.1.376）：c=2/o=3 的通道记账、n=2/c=2 的 batch 段、4x4+核2+stride2 的 NaN 兜底取址；修后 87/91 killed MS 0.956

#### ISS-issuesjsonl-62d01ceb [minor] SPECIFY（closed）

transpose 的越界守卫是一句四连判断，既有两条用例只覆盖 a0<0 与 a1>=rank，a0==rank 这个格子从未被访问：放宽成 > 就从 InvalidArgument 变成越界 PanicError

- 处置: tensor/view_transpose_axis_boundary_sprint224_wbtest.mbt：三个越界组合钉同一句文案 + 合法的 transpose(-2,-1)；修后 view.mbt 35/35 killed MS 1.0；判据写成『|| 链每个边界都要有一条用例单独置真』

#### ISS-issuesjsonl-8f811261 [minor] SPECIFY（closed）

log_softmax 的每一条用例都走 dim=1（inner==1），outer 与 base 里的 i 从未生效；同文件的 softmax 有 dim=0 用例，两个函数共用布局代码但只有一个被验过非末轴

- 处置: ops/activation_axis_and_gelu_sprint225_wbtest.mbt 第一条：log_softmax(dim=0) 的 [2,3] 三列取互不相同的差 3/4/8，断言每列差、每列绝对值与 sum 的梯度；破坏含一次不崩溃的 + i → + 0，红在『第 1 列的差』

#### ISS-issuesjsonl-9c53c03d [minor] SPECIFY（closed）

gelu 的 backward 奇次项符号反向只让梯度差 0.37%，而 gradcheck 的容差是 5e-2，缺陷落在比噪声大、比容差小的那一段

- 处置: 同文件第二条：gelu 的 backward 与中心差分在 x=1.0/-1.5 处对齐，h=1e-3（f32 存储下 1e-5 会被量化噪声吃掉），容差 2e-4·(1+|numeric|)；:62 破坏红在断言

#### ISS-issuesjsonl-7f27f6c4 [minor] SPECIFY（closed）

batch_norm 的 beta 在所有用例里都是 0，前向 + beta 改成 - beta 不可见；gradcheck 的 row_vjp 只差输入 x，手写的 gg/gb 参数累加器没有任何用例读过（layer_norm 走原语组合所以无此风险）

- 处置: ops/batch_norm_affine_and_param_grad_sprint226_wbtest.mbt 两条：前向 gamma=[2,-0.5]/beta=[0.5,1.25] 对手算值（:116 破坏红）；参数梯度用非均匀 cotangent 断言 gamma.grad=[0.6943651,3.3680484]、beta.grad=[-0.5,2.25]（:146 :147 破坏各自红）。规则层：手写参数累加器的算子必须有一条读 **.grad 的用例，row_vjp 只覆盖输入

#### ISS-issuesjsonl-11fee17d [minor] SPECIFY（closed）

topk 的行基址反解在前向 :65 与反向 :129 各写一遍，两份都只在 rank 2 上被验过（o<shape[0] 恒成立，rest/size 恒为 0），size==0 → size!=0 两处同时存活

- 处置: ops/topk_rank3_line_base_sprint227_wbtest.mbt 两条：[2,3,3] 六条线、argmax 互不相同，前向钉 6 个值 + largest=false 的 12 个值，反向钉槽位 1,5,6,10,12,16；:65 破坏两条同时红、:129 只红梯度那条。判据规则：重复的坐标反解需要一个能同时走到两份的形状（rank>=3）

#### ISS-issuesjsonl-c0475a60 [minor] SPECIFY（closed）

l2_distance 的 self-other 只在『一边是零向量』的用例里被验过（device_move_sprint36:98 的 a=[0,0]），- 改成 + 后 5.0 照样过；b.l2_distance(a) 是同一式子的另一方向，不是第二条判据

- 处置: tensor/l2_distance_nonzero_sprint228_wbtest.mbt：两边非零 sqrt(20)、对称、自身距离 0、单坐标差 1；:261 破坏红在该用例。判据规则：用例里的零向量/零参数/零下标要先问『这个零是不是把算符抹掉了』

#### ISS-issuesjsonl-39e2e5b6 [minor] design（closed）

Adam/AdamW 的 beta 守卫是半开区间 [0,1)，用例只压了上端（beta1=1.0/beta2=1.5 被拒），beta=0 这个合法端点从未被构造：把 beta1>=0.0 改成 >0.0 两处同时存活（S229）

- 处置: S229 新增 optim/adam_zero_beta_sprint229_wbtest.mbt（beta1=beta2=0 的接受面 + eps=0.5 的解析值行为面 + 负 beta 仍被拒），定向破坏 :36/:74 分别点名 sprint229:31 与 sprint229:52，修后 optim/adam.mbt 16/16 MS 1.0；沉淀：用例 + 判据写法「半开区间两个端点各一条」进 docs/roadmap.md Phase 34

#### ISS-issuesjsonl-b6fa39bf [minor] design（closed）

ir/graph.mbt 三条上界守卫（node/add_node 输入/set_outputs）的边界 idx==limit 从未被构造：既有用例喂的是 99、9(limit=2)、node(0)，把 >= 改成 > 三处同时存活（S230）

- 处置: S230 新增 ir/graph_boundary_sprint230_wbtest.mbt 三条，每条钉守卫两侧（limit 被拒 + limit-1 被接受），定向破坏 :51 触发越界取址 PanicError、:80/:112 断言红并各自点名，修后 ir/graph.mbt 10 个有效候选 10 killed MS 1.0；沉淀：判据写法「被拒用例要取 limit 本身而不是 99，两侧各站一条」进 docs/roadmap.md Phase 35

#### ISS-issuesjsonl-761e1477 [minor] design（closed）

train/batching.mbt:17 的 LCG 步进从未被取值断言：既有断言只问「同种子同结果」「是排列」「三后端同值」，+ 改 - 后 1402 条仍全绿，而模块文档承诺的是跨版本可复现（S231）

- 处置: S231 新增 train/shuffle_golden_sprint231_wbtest.mbt 三条钉住取值本身（三组 golden 排列按 Fisher-Yates 独立算参考值、seed=0 回退 12345、负种子取正、epoch_batches 逐批同排列），定向破坏 :17 与 :47 各 3 红并点名，修后 train/batching.mbt 10/10 MS 1.0；沉淀：判据写法「可复现类承诺必须有 golden vector，跨后端一致不等于跨版本可复现」进 docs/roadmap.md Phase 36

#### ISS-issuesjsonl-8e2cba8b [minor] design（closed）

train/confusion.mbt 三处 >=（count 行/列、目标类）与 train/validate.mbt:139 的 every <= 1 的边界从未被构造（既有用例只喂 5、-1、99 这类远越界值与负号），其中 :30 的列越界被绕过之后不崩而是读到第 1 行第 0 列（S232）

- 处置: S232 新增 train/boundary_sprint232_wbtest.mbt 三条钉住四道守卫的边界两侧（count 两轴 == classes 且先压最后一格合法值、confusion_matrix 目标类 == classes 与 3、fit_validated 的 every=1/0 给参数诊断文案），定向破坏四条全点名（两条 PanicError、两条断言红），修后 confusion 28/28、validate 7/7；沉淀：判据写法「守卫被绕过之后是崩/错值/读邻居三种，都要一条用例」与「同一句守卫有几个入口」进 docs/roadmap.md Phase 37

#### ISS-issuesjsonl-3e8bc704 [minor] S233（closed）

evaluate 的三道参数守卫(rank/numel/batch_size)文案在仓库里只出现在源码, 无任何用例比对; batch_size=0 被绕过时报的是 epoch_batches 那一层

- 处置: 已补用例 train/evaluate_guards_sprint233_wbtest.mbt 与 train/regress_split_and_seed_sprint233_wbtest.mbt, 定向破坏三条全红并点名, 复扫 evaluate 7/7、regress_validated 6/7

#### ISS-issuesjsonl-65ebe3da [minor] S233（closed）

fit_regression_validated 的 every 守卫被绕过之后 every=1 落进空 split 守卫, 参数指错层

- 处置: 已补用例 train/evaluate_guards_sprint233_wbtest.mbt 与 train/regress_split_and_seed_sprint233_wbtest.mbt, 定向破坏三条全红并点名, 复扫 evaluate 7/7、regress_validated 6/7

#### ISS-issuesjsonl-b709be85 [minor] S233（closed）

fit_regression_validated 的 split 方向 =:i % every == 0 改成 != 会把训练集与验证集整体互换, 既有用例 both 非空所以存活

- 处置: 已补用例 train/evaluate_guards_sprint233_wbtest.mbt 与 train/regress_split_and_seed_sprint233_wbtest.mbt, 定向破坏三条全红并点名, 复扫 evaluate 7/7、regress_validated 6/7

#### ISS-issuesjsonl-6fac76d0 [minor] S234（closed）

Tolerance::allows 的预算边界是闭区间承诺: diff == atol + rtol*|expected| 那一格从未构造, <= 改成 < 存活 (既有用例只覆盖无穷/NaN 与远小于预算的漂移)

- 处置: 已补用例 core/tolerance_boundary_sprint234_wbtest.mbt 三条 (预算等值点两侧+越界一格+预算按 expected 算), 定向破坏 :81 两红并点名, 复扫 9/9

#### ISS-issuesjsonl-b29afcad [minor] mutation-scan（closed）

sysinfo 整包零用例：format_bytes 的两个变异（1024.0*1024.0 -> /、mib >= 1.0 -> >）全存活，MS = 0

- 处置: 0.1.391 新增 sysinfo/format_bytes_boundary_sprint238_wbtest.mbt，复扫 2/2

#### ISS-issuesjsonl-8ea6bda5 [minor] mutation-scan（closed）

rmsprop 的 eps 符号被既有断言的量级掩掉：只有 g 约掉之后的性质被验证，eps=1e-8 的 + / - 都满足

- 处置: 0.1.391 新增 optim/rmsprop_boundary_sprint238_wbtest.mbt（eps=0.5 闭式），复扫 13/13

#### ISS-issuesjsonl-32d15df0 [minor] mutation-scan（closed）

cmd/bench/metrics.mbt 的 format_latency 整函数零调用：同包用例只测 percentile/summarize/plan_iterations，两个乘除变异（:121 :123）全活

- 处置: 0.1.392 新增 cmd/bench/metrics_format_sprint239_wbtest.mbt，复扫 16/19（三格判等价）

#### ISS-issuesjsonl-88cc6c27 [minor] mutation-scan（closed）

fit_plateau_accum:61 的 seed=base + index 无观察者：既有用例都不传 seed，seed? 分支整段未执行

- 处置: 0.1.392 新增 train/fit_plateau_seed_sprint239_wbtest.mbt（驱动 vs 手动三轮 loss 等式），复扫 2/2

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

#### ISS-issuesjsonl-f3556ed6 [nit] VERIFY（closed）

check_errors 不接受「族级省略」写法：docs/errors.md 里写 `RMSprop ... must be ...` 会被判「源码里找不到这条消息」

- 处置: 已修：根因是表格解析而非省略号写法。rows 先换占位符再切列，认转义竖线；paths 认多实现位置；checkRow 定型为首项必须逐字包含、其余进 sameJudge；unparsedRows 让解析不出的行判红。用例 escapedPipeOk / multiPathOk / checkRowOk / unparsedOk 四条 self-test 断言钉住，规则进 docs/errors.md 顶部与 docs/ci.md 门表，0.1.294 发布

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

#### ISS-issuesjsonl-698df38d [nit] RELEASE（closed）

`--record` 的清单结论只写 stderr，CI 只归档 stdout 产物时事后看不到「这次重录域变了」

- 处置: 差异先做成结构：itemsDiff 返回 first prev_count count added removed，describeItemsDiff 只负责渲染；resolveItems 三个返回点都带 diff，沿用档另带 unlisted below missing；基线新增 cross_backend_items_diff 随 record 落盘随 git 留痕；自检新增 6 条用例钉住 auto 移除 carry 三类首次固化 无变化 与 note 对齐

#### ISS-issuesjsonl-9034fc86 [nit] RELEASE（closed）

报告的 `notJudged` 只有检查项 id，没有原因：`--profile=ci` 跳过与「非参考机」跳过混在同一个数组里

- 处置: notJudged 改成 id reason detail 对象数组，reason 取 host-mismatch 或 ci-profile；新增 NOT_JUDGED_REASONS 白名单与 collectNotJudged，缺 reason 落成 unspecified 而不静默省略；schema 升 perf-commit@2；自检新增 5 条用例把两种跳过与 unspecified 分别钉住，检查器不再只报编号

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

#### ISS-issuesjsonl-4685a131 [nit] RELEASE（closed）

流程对撞：SKILL 要求发现问题立刻落盘 issues.jsonl，而 release_ready --tag 要求发布前工作区干净——两条硬规则在发布前必然冲突，只能多做一次空提交

- 处置: inspectVcs 分出 dirtyProcess：新增 PROCESS_PREFIXES/porcelainPath/splitProcessDirty，只对 code 报问题，报告带 vcsProcessOnly；新增 6 条自检用例 processOnlyOk/bothCaught/splitCorrect/splitPath/wiredProcessOnlyReleased/wiredProcessNoSlip 钉住，并把只看要发的东西写进 docs/ci.md 的 vcs 判据

#### ISS-issuesjsonl-4c88b7a7 [nit] RETRO（closed）

放宽后 detail 仍写最大单项 X ≤ 1.35x，1.40 ≤ 1.35 自相矛盾且自检不查

- 处置: 结论句按是否真有项越线分两种写法：没有越线才说 ≤ 1.35x，有被放宽的项改说越过理想阈值并给出最宽噪声；回归用例 driftNoiseRelaxed 的断言同时要求 detail 出现重复性带内，措辞与数字必须一致

#### ISS-issuesjsonl-d06516db [nit] RETRO（closed）

多项判红时用 join 空格串接，两项粘成一串，且 over 死变量与 widened.budget 字段名骗人

- 处置: 改为 join 空格分隔并删掉恒为真的三元，同时清掉 S128 遗留的 over 死变量与 widened.budget 骗人字段名；回归用例为 driftNotes 块与新断言，多项判红时 detail 可逐项读出

#### ISS-issuesjsonl-4e836dc8 [nit] RELEASE（closed）

driftCapOf 对象分支不区分键缺失与值类型不认识，多余键静默忽略

- 处置: 已修：对象内部分三档（键在值错判红并印出该值、不退回 default；键不在才退 default；default 自身写错单独说）；用例 driftCapShapesOk 以四种形态钉住该判据；规则写入 docs/perf-commitment.md §4.10；0.1.293 已发布

#### ISS-issuesjsonl-f931162d [nit] pre-release（closed）

PC-3 红消息里同一个比值印两遍 2.00x（2.00x）

- 处置: 0.1.291 改为印判它的预算，输出 1.50x（预算 1.35x）而不是 1.50x（1.50x）；门禁检查器新增 self-test 断言 pc3NoEcho：正则回引同一个数，禁止同值回声；规则记在 docs/perf-commitment.md 4.9

#### ISS-issuesjsonl-e795ce2a [nit] RELEASE（closed）

release-tags.md 是 CRLF，用 LF 旧串替换失败；且「;」串联使 git commit/tag 在断言失败后仍执行

- 处置: 沉淀为规则：(1) 写文件脚本与 git 动作不得用「;」串联，必须分次调用或用 &&；(2) 按字符串替换 docs/ 下的表格式文档前先读原文判断 EOL，统一改走 split/join 逐行替换。本条为操作层纪律，已在复盘指纹存档记录

#### ISS-issuesjsonl-b5605dbe [nit] DOCS（closed）

ci.md 说 quality_gate skip 表是三道，实际四道

- 处置: ci.md 改为四道并补「$skip 只豁免正式跑、--self-test 仍由 --verify-gates 真跑」与 BOM 要求的说明

#### ISS-issuesjsonl-177481a6 [nit] S181（closed）

conv2d / avg_pool2d 的九条拒绝语句零测试覆盖，比较改反则全套测试仍绿

- 处置: 逐条实测后写成断言，用例 ops/conv_refusals_sprint181_wbtest.mbt 三条 8 组；三处故意不可达在文件头写明

#### ISS-issuesjsonl-8c945138 [nit] VERIFY（closed）

train/accum_batch_size_sprint169_wbtest.mbt 头注释写着定稿前删，却留了十三轮跑 println 而非断言

- 处置: 已改成 5 条 assert_true（batch_size=0/-5、两者皆 0 时归咎 batch size、micro_batch 越界、合法 bs=4/mb=2 接受），测试条数不变；文件 train/accum_batch_size_sprint169_wbtest.mbt 现在改反比较会红

#### ISS-issuesjsonl-ad301e55 [nit] GREEN（closed）

变异得分的口径没随结论上报：单包 --cmd 下同一个 view.mbt:277 既报 MS 0.875（survivor 的断言在 ops 包）又报 MS 0.625（survivor 全在包内），两个数字都不属于这个文件

- 处置: S212 修在工具侧而不是项目侧：skills 1.49.0 的变异.py 自报 scope（package/consumers/restricted/hint），规则 12 新增 ⑥；--selftest 五条覆盖四分支，把 restricted 钉成 False 即退 3 并点名 -p demo/mod/beta 那条，还原后 SHA256 一致。torch 侧只补 ops/cat_grad_rows_sprint212_wbtest.mbt（行数不等的块），库代码零改动。

#### ISS-issuesjsonl-7748a836 [nit] S235（closed）

ops/conv.mbt 四个 survivor 早前只记不可达三字, 不是可复核论证; 本轮重写等价论证 (s==0 构造不出; 累加器只问 NaN 性; found==0 时赋值恒等)

- 处置: 等价论证重写进 .csiv/evidence/s235-gru-reference-and-conv-equivalence.md 第 3 节, revisit_if 记入 (累加器一旦被读数值即失效)
