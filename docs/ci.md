# CI / CD 说明

两条流水线，都在 `.github/workflows/`：

| 文件 | 触发 | 作用 |
| --- | --- | --- |
| `ci.yml` | push 到 `main`、任意 PR、手动 | 质量门 + 三 OS 测试矩阵（macOS 见下文）+ 覆盖率门 + 基准/内存探针 |
| `release.yml` | 推送 `v*` tag、手动 | 发布校验 → GitHub Release（附基准/内存证据）→ mooncakes.io |

## 1. CI 作业图

```
quality (ubuntu)            fmt --check / 四目标 check / mbti 漂移 / 发布元数据 /
                            声明范围 / 形式化证明 / 快速开始防漂移 / 边界页 / 错误速查
   ├── test          ubuntu + windows (+ macos on PR/dispatch), debug   moon test --target all
   ├── test-release  ubuntu + windows (+ macos on PR/dispatch), release moon test --target all --release
   ├── coverage      ubuntu, native    覆盖率门槛：全仓 60% + 仅库包 80%（0.1.393 实测 83.45% / 98.92%）
   ├── mtest         ubuntu, native    外部 mtest 套件：testing/ 下 moon fmt --check + node tools/mtest.mjs（28 条用例 + manifest 指纹，0.1.416 起；fmt 步 0.1.418 起）
   └── bench         ubuntu             wasm + native 基准结构门 + native 内存探针
```

`test` / `test-release` / `coverage` / `bench` / `mtest` 都 `needs: quality`：格式化、警告、API 快照、
发布元数据这类"一改就崩"的问题先失败，避免三 OS 同时红屏却看不出根因。

并发策略按事件类型区分：PR 上 `cancel-in-progress: true`，被新提交取代的旧运行直接取消，
省掉重复的 macOS 队列时间；`main` 上不取消，因为一次取消会以 `cancelled` 记进分支历史，
读起来像失败，而它其实只是一次被覆盖的推送。

macOS 只在 PR 与手动触发时进入矩阵。原因是 macOS runner 是这里最稀缺的资源：
连续 push `main` 时它们会排在彼此后面，GitHub 只保留一个待运行实例，前面那个以
`cancelled` 收尾——历史里看着像失败，实际只是被挤掉。`main` 因此跑 ubuntu + windows
两个 OS 立即出结论，三 OS 的完整证据由 PR/手动触发与发布门禁提供。

同理，`main` 上的并发组按 commit 而不是按 ref 取值：按 ref 分组时新推送会让仍在
等 runner 的旧运行被挤掉，同样记成 `cancelled`。按 commit 分组后每次推送各自独立，
慢一点但一定有结论。

工具链安装统一走本地复合 action `.github/actions/setup-moonbit`：非 Windows 直接用
`moonbit-community/setup-moonbit`；Windows 上重试官方安装脚本最多三次并清理暂存目录。
原因是 Windows 安装器偶发在替换 `%USERPROFILE%\.moon\bin` 时报 `Access is denied`
（上一进程句柄未释放），与被测代码无关，会把无关作业刷成红色。

## 2. 每个门的判据

| 门 | 命令 | 失败条件 |
| --- | --- | --- |
| 格式化 | `moon fmt --check` | 有文件需要重排 |
| 编译 | `moon check --deny-warn --target {native,wasm,wasm-gc,js}` | 任一目标有警告或错误 |
| 公开 API | `moon info && git diff --exit-code -- '*.mbti'` | `*.mbti` 快照与源码不一致；本地可用 `check_release_ready.mjs` 的 `mbtiVersion` 字段提前发现（`v0.1.140` 即在 CI 才暴露此漂移）。**首行的生成器措辞随工具链版本变**：`moon 0.1.20261218` 写 `// Generated file, DON'T EDIT IT`，更早的 `0.1.20261126` 写 ``// Generated using `moon info`, DON'T EDIT IT``——用旧版本地工具链跑 `moon info` 会把 14 个 `pkg.generated.mbti` 的首行全改掉，CI 于是判漂移（`v0.1.283` 就栽在这一行，见 CHANGELOG） |
| 发布元数据 | `node scripts/check_release_ready.mjs` | `moon.mod` 字段不符 / LICENSE 首字节非 Apache / NOTICE 缺失 / README 安装命令版本不符 / 文档缺失 / `pkg.generated.mbti` 里的 `VERSION` 与 `moon.mod` 不符（漏跑 `moon info`）/ `testing/moon.mod` 的 `walkzzz/torch@x.y.z` 依赖钉与 `moon.mod` 不一致（`facts.testingPin`，0.1.418 起；发布包没有 `testing/` 时跳过）/ `walkzzz/mtest` 三处手写钉不一致或缺失（`testing/moon.mod` 依赖钉 ↔ `tools/mtest.mjs` 的 `MTEST_PIN` ↔ `docs/mtest.md` 的「当前 mtest 钉」行，`facts.mtestPin`，0.1.426 起）/ 仓库含二进制素材 |
| 测试 | `moon test --target all [--release]` | 任一用例失败（三 OS 各跑 debug 与 release） |
| mtest 套件 | `testing/` 下 `moon fmt --check` + `node tools/mtest.mjs` | 嵌套模块 `testing/` 自身格式漂移（根目录的 `moon fmt --check` 不扫嵌套模块，0.1.418 起单列一步），或 `testing/` 独立模块（`walkzzz/torch.testing`）里 mtest 注册表 `total != 28` 或 `failed != 0`（`suite_test.mbt` 的 `assert_eq` 把 `summary.failed` 映射成红），或 runner 退出非 0；跑完仓库根不得残留 `moon.work`。mtest 只能 native 编译（模块级依赖 `hongweifei/lua`），所以不并入主模块，主模块 `moon.mod` 零改动、四目标门禁口径不变；说明见 [mtest.md](mtest.md) |
| 覆盖率 | `moon coverage report -f summary` + `scripts/check_coverage.mjs --min=60 --min-lib=80` | 低于门槛或解析不到 `Total:` |
| 基准 | `scripts/check_bench.mjs bench-*.txt` | 出现 `failed` 条目、度量数 < 15、缺关键场景（matmul / MLP 训练步 / conv2d / softmax / IR execute） |
| 内存 | `moon run --target native cmd/memcheck` | 进程非 0 退出 |
| 性能承诺 | `node scripts/check_perf_commit.mjs --profile=ci --wasm=bench-wasm.txt --native=bench-native.txt --mem=memcheck.txt` | 复杂度增长比出带（PC-1）/ wasm 相对 native 劣化 > 5×（PC-2，判定域为基线清单 `cross_backend_items` 的 15 项）/ 内存峰值 > 24 MiB（PC-4）/ 关键项缺失或 `failed`（PC-5）。reference 档另有 PC-3：每项 ≤ 基线 × max(1.35, 实测重复性)，且先算**整机中位漂移**——**按后端分别**算中位 ≥ `reference_drift_max_ratio`（默认 1.15）且该后端可判项 ≥ 8 时剥离该后端漂移只看单项，单项预算为 `max(1.35, 该项实测重复性)`（换了统计量，噪声前提一并带过来），无单项超常则 `notJudged('machine-slow')`（不判绿也不判红，指向 §4 A/B）；只报达到门槛的后端，不把两个后端的中位数混成一个「整机」数。门槛 `reference_drift_max_ratio` 可写数字，也可写 `{wasm, native, default}` 对象；写成别的类型时 PC-3 直接判红并报出类型，不静默退化成逐项判。PC-2 里因分辨率不足而不判违约的项，自 0.1.280 起也逐项报名字，不只在句子里留一个数字。域外项同样分两类：`< 0.5 ms 不进判定域`（本来就太短，0.1.281 起）与 `≥ 0.5 ms 但不在清单内`（域缺口，点名并提示 --record）。PC-5 的必检指标按精确名认（`/^softmax /`，`log_softmax` 不算），两侧条数不等判红（0.1.282）。PC-3 判红时把「超过回归预算」与「本轮没测到」分成两条说，缺测项不再计入「几项超常」——没有数据就没有比值，按「超常」去查性能是白查（0.1.286）。**PC-0** 在其余判据之前审计基线的后端键：本门能判的后端只有 `wasm` / `native`（名单 `KNOWN_TARGETS`，PC-1/PC-3/漂移全按它循环），`reference` / `noise` / `reference_drift_max_ratio` 里出现名单外（且非 `default`）的键时判红并点名——多出来的键不会进任何一条判据，基线若真的录了第三个后端，那个后端的回归会被整体静默而报告照样 `ok: true`（0.1.296）。条款见 `docs/perf-commitment.md` |

基准不断言**绝对耗时**阈值：GitHub runner 抖动可达数倍，绝对毫秒只写进 step summary 与
artifact 供人对比。可断言的是与机器无关的三类：复杂度增长比（PC-1）、跨后端比（PC-2）、
内存上限（PC-4），它们由 `check_perf_commit.mjs --profile=ci` 执行。注意：即使在
`reference` 档，PC-3 也只会在"本机指纹与基线 `env` 一致"时才判定，不符则进 `notJudged`
（`perf-commit@2` 起 `notJudged` 是 `[{id, reason, detail}]`，`reason` 取 `host-mismatch`
或 `ci-profile`——只给 id 时，「本机不是参考机」与「ci 档本来不判绝对值」在归档产物里
长得一模一样，读的人只能翻原文；新增跳过分支不写 `reason` 会落成 `unspecified`，
由 `--self-test` 报出来）；
PC-3 的回归预算
（≤ 基线 1.35×）只在参考机档 `--profile=reference` 生效，换机不与基线比。新增基准项时
必须同时更新 `docs/perf-baseline.json`（用 `--record`，禁止手抄数字），否则 PC-3 报缺测。
`--record` 默认沿用基线里的 `cross_backend_items`（判定域不因重录改变），把本次
测得够慢但不在清单/清单内本次变快或没测到的项报到 stderr，**同时写进基线本身的
`cross_backend_items_diff`**（`mode` / `prev_count` / `count` / `added` / `removed`，
沿用档另带 `unlisted` / `below` / `missing`）。要让清单按本次测量重算，显式加
`--items=auto` 并在 PR 里说明为什么改承诺范围。这条差异以前只在 stderr：基线文件
被覆盖后只剩一个新数组，`conv2d` 是什么时候、因为什么离开判定域的，谁都答不上来。

## 3. 本地等价命令

```bash
moon fmt --check
moon check --deny-warn
moon info && git diff --exit-code -- '*.mbti'
node scripts/check_release_ready.mjs --self-test && node scripts/check_release_ready.mjs
moon test --target all && moon test --target all --release

moon test --enable-coverage --target native
moon coverage report -f summary | tee coverage-summary.txt
node scripts/check_coverage.mjs coverage-summary.txt --min=60 --min-lib=80

for i in 1 2 3 4 5; do
  moon run --release cmd/bench > bench-wasm-$i.txt 2>&1
  moon run --target native --release cmd/bench > bench-native-$i.txt 2>&1
done
node scripts/check_bench.mjs bench-wasm-1.txt
moon run --target native cmd/memcheck | tee memcheck.txt
node scripts/check_perf_commit.mjs --self-test
node scripts/check_perf_commit.mjs \
  --wasm=bench-wasm-1.txt,bench-wasm-2.txt,bench-wasm-3.txt,bench-wasm-4.txt,bench-wasm-5.txt \
  --native=bench-native-1.txt,bench-native-2.txt,bench-native-3.txt,bench-native-4.txt,bench-native-5.txt \
  --mem=memcheck.txt   # 参考机档，含 PC-3；份数必须与基线 samples 相同（当前 5）
node scripts/check_perf_commit.mjs --profile=ci \
  --wasm=bench-wasm-1.txt,bench-wasm-2.txt,bench-wasm-3.txt \
  --native=bench-native-1.txt,bench-native-2.txt,bench-native-3.txt \
  --mem=memcheck.txt
```

CI 里两个 bench 目标各只采 **3** 份：公共 runner 与参考机不同机，PC-3 被 `--profile=ci`
显式跳过，PC-1/PC-2 又都取中位数（3 份足够）；参考机档要判绝对值，才需要 5 份把最小值的
左尾压下去，且必须与 `docs/perf-baseline.json` 的 `samples` 对齐——不一致时门禁拒判。

### 覆盖率报告报 `conflicting trace metadata`

改了某个源文件的行数之后，`_build` 里会同时留着新旧两份 trace，`moon coverage report`
会以 `conflicting trace metadata for file id '...'` 退出、summary 为空（此时覆盖率门读到空
文件会报「未找到 `Total:` 行」）。`moon coverage clean` **不足以**清掉它，要连构建目录一起清：

```bash
moon clean && moon coverage clean
moon test --enable-coverage --target native
```

CI 上每次都是全新检出，不会遇到；只在本地连续改文件后重跑覆盖率时出现。

## 4. 发布流程

```bash
node scripts/bump_version.mjs 0.1.2     # moon.mod + README 安装命令一起改
git commit -am "Release 0.1.2"
git tag v0.1.2 && git push origin main --tags
```

`release.yml` 随后：

1. `verify`：`fmt --check`、`check --deny-warn`、`moon info` + `.mbti` 漂移、
   `test --target all`（debug + release）、
   `check_release_ready.mjs --tag v0.1.2 --verify-gates`——tag 与 `moon.mod` 版本不一致直接失败；
   **`--tag` 还会核代码**：工作区必须干净（`git status --porcelain -uno` 为空）、tag 必须指在
   HEAD 的历史上（`git merge-base --is-ancestor`）。发布门此前核的一直是三个字符串——版本号、
   tag 名、文档里写的版本——从不核「代码」。而 `moon publish` 打的是**磁盘上的文件**，
   tag 指的是 **commit**：改了没提交就发版，注册表里的代码与 tag 里的代码不是同一份。
   `0.1.257` 那次 `--amend` 重打 tag（旧 tag 指着漏改 `docs/usage.md` 的提交）走的正是这条路，
   当时 `--tag v0.1.257` 一路绿灯。不带 `--tag` 的调用（CI、本地镜像的 `--verify-gates`）不判这两项，
   因为那种场景下工作区里有构建产物是正常的；
   **`--verify-gates` 在这里是必跑的**：`release.yml` 是唯一会 `moon publish` 的工作流，而它此前
   只跑这一道门——十二道门里另外十一道的自检，在发布链路上一次都没跑过。这条由
   `check_local_mirror.mjs` 的 R7 守着（判据按「谁发布谁跑全套自检」写，不认文件名：
   新增一个会 `moon publish` 的工作流同样被抓住）；
2. `release`：跑一遍 wasm / native 基准与 native 内存探针，作为附件挂到 GitHub Release。
   三段命令都**不带 `|| true`**，随后 `Assert evidence is real` 用 `test -s` 与「至少 5 行」
   断言这三份文件，再交给 `gh release create`。理由：`|| true` 会把「基准跑了」降级成
   「基准被调用过」——bench 编译失败时 `bench-wasm.txt` 里躺着的是一段报错文本，
   这一步照样绿，报错被当成证据挂上去。这条由 `check_local_mirror.mjs` 的 R8 守着；
3. `publish`：若仓库配置了 secret `MOONCAKES_CREDENTIALS`（内容即 `~/.moon/credentials.json`），
   写入后执行 `moon publish`；未配置时只打 notice，不阻断。`409 Conflict` 表示该版本已发布，
   按幂等处理。
4. `consumer`：发布完成后在 `$RUNNER_TEMP` 新建一个空模块，按注册表版本 `import { "walkzzz/torch@<版本>" }`，
   写一个只调用 `tensor` / `nn` 的最小程序，`moon update` + `moon run` 跑通后断言输出为 `6` 与 `1`。
   仓库内构建证明不了「别人装得上、算得对」——`moon.mod` 字段、随包文件、依赖声明缺一项都只会在外部复现。

## 5. 脚本

**新增一道门要改三处，缺一处就是红。** 这不是建议，是仓库自己的元门禁在查：

1. 下面这张表加一行（否则 `check_release_ready.mjs --verify-gates` 判表里漏门）；
2. `.github/workflows/ci.yml` 里显式跑一次 `--self-test`（否则同一条判「有门但没自检」）；
3. `--self-test` 输出的 JSON 里声明 `mixingProbes`（数组，没有就写 `[]`；否则判「自检没说它在探什么」）。

S200 首次接入 `check_seed_defaults.mjs` 时三条全中，一条不差。**它们拦得对**：缺任何一条，
门要么不在表里（没人知道它存在），要么在 CI 里只跑正式不跑自检（自检坏了没人发现）。
新增门时先照着这三处抄，再跑 `node scripts/check_release_ready.mjs --verify-gates`。

| 脚本 | 用途 |
| --- | --- |
| `scripts/lib/argv.mjs` | 门禁共用命令行解析：未知参数与缺值一律 `argv-error@1` + 退出 1；`--k=v` 与 `--k v` 两种写法都收 |
| `scripts/check_release_ready.mjs` | 发布元数据 + 仓库卫生；`--tag` 校验 tag 与版本一致**并且核代码**（工作区必须干净、tag 必须指在 HEAD 的历史上，**且 tag 之后不许有源码提交**（`release.yml` 的四个 job 全都 `ref: <tag>`，CI 构建的是 tag 那份代码；tag 之后再有源码提交，本地 `moon publish` 与 CI 发布的就不是同一份——`.csiv/` 台账提交不算，见 `vcs.commitsAfterProcessOnly`），见 `vcs` 字段；**工作区干净只针对要发的东西**——`.csiv/` 过程台账单独记在 `vcs.dirtyProcess`，不参与 `ok`，只脏台账时 `vcsProcessOnly=true`，因为 `moon publish` 的包里没有 `.csiv/`，而 SKILL 要求发现问题立刻落盘）、`--version` 校验版本、`--self-test` 自检解析器与命令行契约、`--verify-gates` 逐门真跑一次 `--self-test` 并核它有没有自证（第五、六道证据，**含清单自身**，结果见 `gates.selfChecked`），同时对 `TOOL_SELF_TESTS` 里的工具用同一套判据（结果在 `gates.tools`）；`CSIV_GATE_CHILD=1` 下跳过自身会记进 `selfSkippedRecursion` 并判红；**未知参数与缺值一律退出 1**；另核 `.csiv/复盘报告-SXX.md` 的**归档归属**：文件名里的任务号必须出现在首行（`ledgerArchives` / `facts.ledgerArchives`），归档把别人的内容放进这个格子即红——2026-12-25 真实发生过（`复盘报告-S124.md` 里装的是 S126 的复盘，而脚本照旧打印 `archived 104541 bytes`：**文件大小只能证明写成功，不能证明写对了谁**）；没有 `.csiv/` 目录时跳过；0.1.426 起另用 `mtestPinProblem()` 核 `walkzzz/mtest` 三处手写钉（`testing/moon.mod` 权威 ↔ `tools/mtest.mjs` 的 `MTEST_PIN` ↔ `docs/mtest.md` 的「当前 mtest 钉」行，任一缺失/不一致各报一句，结果在 `facts.mtestPin`；自检 good / toolsStale / docMissing 三态） |
| `scripts/check_coverage.mjs` | 覆盖率门槛，解析 `Total: covered/total`，同时给「全仓」与「仅库包」两个口径；`--min` / `--min-lib` 必须是 0..100 的数字，写错（拼错参数名、空格缺值、非数字）一律 `argv-error@1` 退出 1，且 `ok: false` 必配退出码 1 |
| `scripts/check_bench.mjs` | 基准结构门，容忍 wasm stdout 合并行；`--summary` 输出 markdown 表 |
| `scripts/check_convbench.mjs` | 模型包推理基准结构门（`convbench-gate@1`）；位置参数**恰好两个**（wasm、native）。读不到文件不是崩溃而是 `读不到（ENOENT）` 的 problem——**门崩溃不算结论** |
| `scripts/check_errors.mjs` | 错误速查双向绑定（`errors-gate@2`）：文档消息须仍在源码（正向），diff 新增的 `raise` 消息须进文档（反向）。**S139 起表格解析认两种写法**：单元格里转义的 `\|`（条件列写 `t < 0 \|\| t > 1`）不再把行切错；「实现位置」可写多个文件，**首项必须逐字包含该消息**，其余位置只要求文件存在并列进 `sameJudge`（同判据不同文案是常态）。解析不出消息或路径的行**判红**，不再静默丢弃——此前 59 行里只有 52 行进校验，藏着一处 `\{N}` 大小写写错与一处 `got …` 省略。**S140 起反向门分三档**：单锚点（≥12 字符静态片段）逐条判；短消息按「最长两段（各 ≥4 字符）都要在文档里」联合判——`op \{a} expects \{b} inputs, got \{c}` 的最长片段只有 11，但 `expects` + `inputs, got` 足够定位；其余进 `reverse.hiddenItems`，逐条带「最长片段几个字符、差几个字符」，无插值的短消息也收在这一档（以前它们既无锚点又无 `\{`，两条路都不进）。**S210 起反向按 `raise` 语句判，不按行判**：语句头常常是上下文行（`raise @core.InvalidArgument(`），消息字面量在它的下一行；旧实现只认「以 raise 开头的新增行」，改了消息字面量、没动 raise 行时 `reverse.checked = 0`——2026-12-26 实测，门是绿的但它没看这条消息。现在 diff 取 `--unified=3`，按括号平衡（**剥掉字符串后**数，消息里的 `)` 不能把语句提前截断）收集整条语句，语句里有任一新增行即核对 |
| `scripts/check_scope.mjs` | 公开 API 范围门（`--online` 联网核对 / `--self-test`） |
| `scripts/check_deprecated_syntax.mjs` | 编译警告门（`no-compile-warnings-gate@2`）：`moon check --deny-warn --target native` 的输出里不许出现任何 `Warning (<kind>)`——与 CI 的 `moon check --deny-warn --target <t>` 用同一把尺。警告的含义是「现在能编，将来不能」：`moon check` 退出码 0、`moon test` 全绿、`moon fmt --check` 干净，三条都过，而警告一条不少地留在输出里，等编译器收紧那天一次性变成编译错误。0.1.314 实测 13 条「`fn` may raise error but is not annotated with `raise`」，出在 S156/S157/S158 三轮新写的测试文件里。**0.1.322 修正**：这道门原本只数 `deprecated_syntax` 这一个类别名，而 S166 新写的测试里有 `deprecated`（`not(expr)`）与 `unused_value`（循环变量未用），门全绿、`--deny-warn` 四个目标全红——判据小于承诺就等于没有判据，现在数全部类别。`--self-test` 用纯函数 `countWarnings` / `countDeprecated` / `deprecatedSites` 对三类警告的样例输出断言计数、类别集合与定位 |
| `scripts/check_limits.mjs` | 数值边界文档门：`docs/limits.md` 记下的每条边界都能在源码与测试里找到对应证据 |
| `scripts/check_seed_defaults.mjs` | 默认种子门（`seed-defaults-gate@1`）：源码里不得出现 `if seed < 0 { <整数> }`。S199/S200 在四个复合层里抓到同一个写法（`MultiheadAttention` 211、`TransformerBlock` 307、`GRUCell` 401、`LSTMCell` 407）——它把「默认每实例一条新流」换成了「全世界同一个初始化」，并让那个常数成为默认值的隐藏别名。正当写法只有一个：`nn/seed.mbt` 的 `sub_layer_anchor` + `sub_layer_seed`（负数 → `1 + fresh_id()*13`，派生在 `Int64` 里加、对 `2^31 - 1` 取模）。自检喂两条样本（单行 211、跨行 401）+ 一条注释行 + 一条反向 `seed >= 0`，要求恰好抓两条且注释不算 |
| `scripts/check_probe_tests.mjs` | 探针门（`probe-tests-gate@1`）：测试块里不许出现「打印了、且一个断言都没有」的用例。来源是 `train/probe_s188_control_wbtest.mbt`——S188 的对照探针在仓库里躺了十三个版本，只 `println` before/after/grad0，永远绿，只把测试总数抬高 1（S201 删除，1347 → 1346）。0.1.418 起扫描范围补上嵌套模块 `testing/`（此前只扫主模块九个包，外部 mtest 套件里的探针无人看）。**判据刻意只取「打印 + 无断言」**：只判「无断言」会误伤 14 处正当写法（`check_grad` 一类把断言藏在辅助函数、`fail("…")` 挂在 `if !cond` 上、以及「构造不 raise 即通过」的冒烟用例），三者都不打印。自检喂 5 条样本（探针 / 断言后打印 / 调 `check_grad` / `fail(` / `inspect`），要求恰好抓 1 条 |
| `scripts/check_roadmap_versions.mjs` | 路线图版本门（`roadmap-versions-gate@1`）：`CHANGELOG.md` 的 307 个 `## [x.y.z]` 块，每个版本都必须在 `docs/roadmap.md` 里有出处；顶部「版本：x.y.z」必须等于最新的 CHANGELOG 块。来源是 S203：roadmap 规则里明明写着「一个 Sprint 一个版号、两条线各自 append 自己的 section」，但 S70 之后每轮只写 CHANGELOG，roadmap 停在 0.1.299，更早的 0.1.52–0.1.147（96 版）从来没写进去——补完共缺 145 版，而 `limits-gate` / `errors-gate` 各看各的文档，**roadmap 一行校验都没有**。刻意不做两件事：不要求每版单独一节（Sprint 一节覆盖多版是既成体例）、不核 roadmap 里出现的版本号都有 CHANGELOG 块（`0.1.999` 这类示例值合法）。自检验三条：缺版本抓得到、`0.1.40` 不被 `0.1.400` 满足、头部过期报得出来 |
| `scripts/check_attr_int_reads.mjs` | 整数属性读门（`attr-int-reads-gate@1`）：`ir/` 的生产代码里不许出现 `attr(...).to_int()` 或 `attrs[...].to_int()`，整数属性必须走 `attr_int` / `int_attr_value`；`ir/attr.mbt` 里三个共享函数一个都不能少。来源是 S205：0.1.324 把执行侧二十余处裸转换收进 `int_attr_value` 之后算收口了，但形状推断侧还留着九处，同一张手搭图两条路两个结论（`max_pool2d kernel=2.5` 装载即过、执行才拒；`reshape` 目标 `2.5` 被截成 `2` 后报成「元素数不对」）。**判据刻意不判「所有 `to_int()`」**：`keepdim`（`!= 0.0`）与 `topk` 的 `largest`（`> 0.5`）是布尔语义，判宽了会逼人改语义去过门。自检喂 7 条样本（三个裸读形态、`attr_int`、`keepdim`、doc 注释里复述旧写法、`largest`），要求恰好抓 3 条且共享家缺函数也报得出 |
| `scripts/check_quickstart.mjs` | 快速上手门：README / `docs/usage.md` 里的示例与当前 API 签名一致 |
| `scripts/check_formal.mjs` | 形式化文档门（`--build` 顺带编译脚本 / `--self-test`） |
| `scripts/check_perf_commit.mjs` | 性能承诺门（PC-1..PC-5），十三个取值参数全部校验类型与枚举；`--record` 重录基线；**`--record` 与 `--profile=ci` 同时出现直接退出 2（`record-not-in-ci`）**：ci 档的语义是不与参考机基线比绝对值，用它录出来的基线自相矛盾，且 `env.cpu` 会落成 `unknown`，让 PC-3 的跨机判断失效；**`--record` 的 `env.cpu` / `env.cores` 与判定侧共用同一套 `hostFingerprint`**（真去问 `os.cpus()`，空白串与 0 视为没给），拿不到型号时退出 2（`record-needs-cpu`）——基线不记「跟谁比」，判定只能按默认判 |
| `scripts/check_readme_sync.mjs` | `README.md` 必须是 `README.mbt.md` 的逐字镜像；`--fix` 修完**重读比对**，收敛才报 `fixed: true` |
| `scripts/check_release_evidence.mjs` | 发布证据形貌门（`release-evidence@1`）：E1 文件名必须对上已登记的形貌（`bench*` / `memcheck*`，没登记的类型直接红）；E2 标题行必须是该证据自己的标题；E3 必须出现计量单位（bench ≥ 8 行 `ms/iter` + ≥ 1 个 `ratio: N.NNx`，memcheck ≥ 6 个 `MiB`）；E4 不许出现失败标记（`panicked` / `Traceback` / `error[E…]` / 行首 `Error:` / `unreachable executed`）。零个文件不算通过 |
| `scripts/check_eol.mjs` | 文本字节口径门（`eol-gate@1`），六条判据：**EC-1** 索引里混合 CRLF 与裸 LF；**EC-2** 文本文件索引必须是 LF（无豁免）；**EC-3** 工作区混合（索引干净但工作区是混合＝改完还没 `git add`，脚本此刻读的就是坏内容）；**EC-4** `.gitattributes` 必须存在且钉死 `eol=lf`；**EC-5** `git ls-files` 给的记录数 ≠ 解析出的条数（判据自己的输入被截断，「0 问题」只是没看见）；**EC-6** `.ps1` 必须带 UTF-8 BOM（PS 5.1 按本地代码页解码，中文注释吃掉引号直接 parse error）。EC-1/EC-2 判 `i/`（索引）——`core.autocrlf=true` 让工作区全 CRLF 是 git 的正常行为，第一版读工作区当场把 40 多个正常文件判红；EC-3 判 `w/` 只抓**混合**，不抓全 CRLF。`--fix` 改写工作区（`git add` 由人做）并给 `.ps1` 补 BOM，复查用字节判据而非索引判据；EC-4/EC-5 不改文件，只报——那两条不是改写能解决的 |
| `scripts/check_release_tags.mjs` | 发版号申报表门（`release-tags@1`），六条判据：**RT-0** `## 当前` 四键齐全、`## 已用` 至少一行；**RT-1** 已用表按版本严格降序且无重复（插到中间会让人把「上一版」读错）；**RT-2** `next` == 已用最大版本 patch+1；**RT-3** 占号三字段成套——`claimed` 为空时 `line`/`at` 也必须为空，非空时等于 `next`；**RT-4** 每行「线」「内容」非空且内容 ≥ 8 字；**RT-5** 已用最大版本 == `moon.mod` 的 version。这张表是两条执行线之间唯一的版本号契约，而直到 0.1.303 为止没有任何门读过它——`grep -l release-tags scripts/*.mjs` 只命中 `check_eol.mjs` 的注释 |
| `scripts/check_local_mirror.mjs` | 本地镜像一致性门（`local-mirror@1`）：`scripts/quality_gate.ps1` 里的门 ∪ 显式 `$skip` 表必须等于磁盘上的 `scripts/check_*.mjs`（多一个少一个都红）；`$skip` 每项必须带非空理由；镜像必须跑 `--verify-gates`；出现 `--min` / `--min-lib` 时必须与 CI 同值；`docs/ci.md` 必须提到该脚本；**R6**：`ci.yml` 剥掉 YAML 注释后必须真的调用 `quality_gate.ps1`（注释不算调用）；**R7**：任何包含 `moon publish` 的工作流都必须跑 `--verify-gates`，违者列进 `publishLackVerifyGates`；**R8**：被 `gh release create` 归档的发布证据，生产命令不许带 `|| true`（违者进 `swallowedEvidence`），且必须被断言过（`test -s` 或 `check_release_evidence.mjs`，违者进 `unassertedEvidence`）——证据的价值在于它能不能不成立；**R10**：`$skip` 表里每道门都必须在某个工作流里**真跑**过（剥注释后有一行含 `scripts/<门>.mjs` 且不含 `--self-test`），否则进 `skippedNeverRuns`——`$skip` 的理由栏写的是「CI 里跑」，这句话此前没有任何判据守着：把一门从镜像挪进 `$skip` 就合法了，若 CI 那一步后来被删掉，它就从所有执行路径上消失，而 R1/R6/`check_release_ready` 六道证据全绿（它们核「门存在」「镜像调它」「有自检」，没有一条核「正式跑在哪」） |
| `scripts/quality_gate.ps1` | **本地 Windows 镜像门禁**，把 CI 里那几道静态门按同一份清单跑一遍：`moon fmt --check`、四目标 `moon check --deny-warn`、`moon info` + `.mbti` 漂移、各 `check_*.mjs`（各自 `--self-test` + 正式跑）、`check_release_ready --verify-gates`；`-QualityOnly` 跳过测试与覆盖率，`-SkipCoverage` 只跳覆盖率。跑不了正式版的三道（`check_bench` / `check_convbench` / `check_perf_commit`）与第四道 `check_release_evidence` 写在 `$skip` 表里并给出理由，由 `check_local_mirror.mjs` 守着这张表不许悄悄变短。**`$skip` 只豁免正式跑，四门的 `--self-test` 仍由 `--verify-gates` 逐步真跑**；该文件带 UTF-8 BOM——无 BOM 时 Windows PowerShell 5.1 按本地代码页解码，中文注释会把后面的引号吃掉，脚本直接 parse error（pwsh 7 下却正常，所以只有 5.1 用户会撞上） |
| `scripts/bump_version.mjs` | 一次搬全五处「当前版本」引用（`moon.mod` / `README.mbt.md` / `torch.mbt` 的 `pub const VERSION` / `docs/usage.md` / `testing/moon.mod` 的 `walkzzz/torch@x.y.z` 依赖钉，第五处 0.1.418 起）；`current()` 三分成 `changed` / `aligned`（已经是目标版本）/ `unmoved`（锚点找不到）；`unmoved` 非空即退出 1，`pending` 点名还需 `moon info` 刷 `pkg.generated.mbti`；`--self-test` 用纯函数 `planBump()` 验五处全改、嵌套模块的 mtest 版本钉不被碰、历史版本不动、`unmoved` 与 `aligned` 不混；**未知参数与 `--self-test` 混用一律退出 1**（0.1.298）：旧实现只取「第一个不以 `--` 开头的参数」，其余一概不看，于是 `--dryrun`（少一个连字符）不是试跑而是**真的写盘**——一个拼写错误就触发了本该被拦住的动作；`0.1.999 --self-test` 则让那个版本号一个字节都没被核、退出码 0 读起来像「这个号没问题」。现在走 `scripts/lib/argv.mjs`，位置参数恰好一个、`--dry-run` 与 `--self-test` 二选一，断言 `argvOk` 用两个子进程探针钉住（`--dryrun` 拒、`--self-test` 与版本号混用拒） |
| `scripts/claim_version.mjs` | **发版号申报工具**（`claim` / `release` 两个子命令），读写 `docs/release-tags.md`。占号这件事此前靠一份**不入库的临时脚本**（`%TEMP%\tags.py`）：它在本仓库第一次真实撞号时救过命（先 `git fetch` 读 `origin/main` 而当场拒掉 0.1.306），但换台机器、清一次临时目录，这套校验就没了——**只在某个人的 `%TEMP%` 里存在的保护等于没有保护**。`claim` 的四道远端校验：远端 `claimed` 非空且不是本次版本 → 拒；等于本次版本但线名不是本线 → 拒（撞号）；远端 `next` 不是本次版本 → 拒（号已过期）；本次版本不高于远端已用表最大版本 → 拒。本地那份表只有一个 `claimed` 槽，两条线各自看到的都是 `—`，结构上核不出撞号，**能核的只有 `origin/main` 那份**；拿不到远端必须显式 `--offline`，输出里写「本次未核远端」，不静默降级。`release` 按版本号降序插入已用行（旧版硬编码 `\| 0.1.298 \|` 当锚点，每个新版本都落在表中间，RT-1 每轮都要人再跑一把脚本重排）。`--self-test` 15 条纯函数断言（七种 claim 判据、三种插入位置、重复登记拒、四键写入）；`import` 本模块是安全的（`isMain` 守卫，不像旧 `check_release_ready` 那样 import 即跑一次发布检查） |

仓库根有一份 `.gitattributes`，只写一条 `* text=auto eol=lf`：

- **为什么需要它**：没有这条规则时，检出语义由每台机器的 `core.autocrlf` 决定。Windows 默认
  `true`，于是检出全是 CRLF；仓库里所有按 `"\n"` 拼旧串的脚本（发布脚本、台账脚本、
  `check_eol --fix` 自己）在全 CRLF 的文件上一行也匹配不到，匹配不到时还不报错。
  2026-12-26（S142）实际产出过「tag 已打、台账没改」的发版提交，就是这条链的上游。
- **一条规则、没有例外**：早期给 `.csiv/` 的 4 份历史复盘存档开过 CRLF 豁免，那是「口径依赖
  机器」留下的债；`eol=lf` 落地后一并还掉——那 4 个文件只在这一次 renormalize 里换了换行，
  正文一个字节没动（`git diff --ignore-cr-at-eol` 为空可证）。
- **规则与判据分开**：规则是「明天换一台机器还对不对」，需要人写；`check_eol` 的 EC-4 核它还在，
  门只能核「这句话还在不在」。同理 EC-6 只核 `.ps1` 有没有 BOM，BOM 本身仍要人加。

`check_errors.mjs` 的反向半程需要一个可比的基线，`quality` 作业因此 `fetch-depth: 0`（浅克隆没有
`origin/main`）。基线依次尝试 `--since`、`ERRORS_GATE_BASE`、`origin/$GITHUB_BASE_REF`、`origin/main`、
`main`、`HEAD`，全部缺失时脚本**报错退出**而不是跳过反向校验；本地只想跑正向时显式加 `--no-reverse`。
它只比对新增行里的消息，不追存量文案——`docs/errors.md` 是最常见错误的精选表。

反向半程的锚点取消息里**最长的静态片段**，而不是第一个 `\{` 之前的前缀：`einsum spec
\{spec} has two arrows` 的前缀只有 11 个字符，按前缀判会让整条消息掉出检查范围（历史上
有 193 条 `raise` 消息栽在这里，占两成）。切分后按 `\{…}` 取静态文字、取最长的一段，盲区
降到 29 条，且这 29 条会以 `reverse.hidden` 计数加 stderr 列表的形式**报出来**：全是很短的
插值拼接（`\{name}: \{format_ms(s)} ms/iter`），没有可检索的静态内容，因此只提示不阻断。

命令行解析统一走 `scripts/lib/argv.mjs` 的 `parseArgs(argv, {flags, values, positional})`：
只认各门自己声明的键，其余参数、缺值（`--tag` 后面直接跟 `--xxx` 或结束）、**以及空取值**
（`--tag=` 或 `--tag ""`，空白串同样算空）一律打印 `unknown argument …` / `… 缺少取值` /
`… 的取值为空` 并以 `argv-error@1` 退出 1。空取值单列一条，是因为它和「没传」不是一回事：
下游每个门都会把它当成「调用方明确要求的那个值」——2026-12-25 实测 `--tag=` 与 `--version=`
让发布门 rc=0 且 `tag`/`expectedVersion` 皆为 `''`，`--min=` 把覆盖率门槛归零（`"min": 0`），
`--since=` 让反向错误门一条不查还报 `ok: true`。旧的宽松实现各写一遍
`argv.includes('--self-test')`，把拼错静默吞掉——`--tags v0.1.2` 等于整段跳过 tag 校验，报告
依旧是 `"ok": true`，只有 `"tag": null` 泄了底。

已接入的六个门：`check_errors`（`--since` / `--no-reverse`）、`check_scope`（`--online`）、
`check_limits`、`check_quickstart`、`check_formal`（`--build`）、`check_release_ready`
（`--tag` / `--version`，另有 `tagChecked` / `expectedVersion` 把「这一步没做」写成布尔值）。
`check_coverage` 已接入（`--min` / `--min-lib` / `--self-test`）。
`check_perf_commit` 已接入：十三个取值参数（`--wasm` / `--native` / `--mem` / `--profile` /
`--baseline` / `--min-samples` / `--items` / `--os` / `--cpu` / `--cores` / `--moon` /
`--host-cpu` / `--host-cores`）+ `--record`，`--min-samples` 须为 ≥1 整数、`--cores` /
`--host-cores` 须为非负整数，`--items` 只接受 `auto`、`--profile` 只接受 `reference` / `ci`；
`--record=x` 报「不接受取值」，不再静默变成一次判定。
`check_readme_sync` 已接入（`--fix` / `--self-test`）：镜像本来就逐字一致时返回
`fixed: false`——**没写文件就说没写**；写入后重新读取比对，真的收敛才报 `fixed: true`。
`check_bench` 已接入（`--min-metrics` / `--summary` / `--self-test`）：位置参数**必须恰好一个**
（不再默认读 `bench-wasm.txt`——工作区里残留一份旧输出就会被当成这一次的结果）；
`--summary` 取完整字符串，路径里出现 `=` 不再被截断。
`check_convbench` 已接入（`--self-test`，位置参数**恰好两个**：wasm 输出、native 输出）：
读不到的文件不再让进程甩 Node 堆栈，而是一个 `读不到（ENOENT）` 的 problem 加一份
`convbench-gate@1` 报告——**门崩溃不算一种结论，`ok:false` 才算**。

至此八道文档门全部接入 `scripts/lib/argv.mjs`，且每道门都能用 `--self-test` 在临时目录里
自证「输入坏掉时我会红」。

**`--self-test` 与其它参数互斥**（S141）。自检跑的是合成样本：不读输入、不写文件、不比基线。
于是它和输入参数一起出现时，那些参数**一个都不会生效**，而退出码仍是 0——
`check_readme_sync --fix --self-test` 让人以为「已修」，磁盘上一个字节没动；
`check_convbench a.txt b.txt --self-test` 让人以为两份都核过，一份都没读；
`check_coverage --self-test summary.txt` 报的是默认门槛，那份 summary 没被读；
`check_errors --no-reverse --self-test` 把「关掉反向」吃掉。`check_bench` 与
`check_release_evidence` 同样如此（扫全门时才发现）。唯一能被靠住的判据是退出码：混用的痕迹
只存在于「本该被读的文件没被读」，而那句话在日志里没有位置。`scripts/lib/argv.mjs` 因此导出
`rejectSelfTestMixing(tool, args, extra)`，把旗标、取值、位置参数一并查，命中即
`argv-error@1` 退出 1，文案写明「请分两次运行」；`check_release_ready` 早在 S105 就按这条口径
拒绝 `--tag v0.1.999 --self-test`。**凡有 `--self-test` 又有其它能力参数的门全部接入**——0.1.298 又补了三门（`check_formal --build`、`check_scope --online`、`check_perf_commit --record`，后者最贵：`--record` 会重写基线文件，而自检不写盘）。只认 `--self-test` 一项的门（`check_limits` / `check_quickstart` / `check_local_mirror`）没有混用面，位置参数仍由 `parseArgs` 拒。每门各带一条子进程断言，探针一律带
`*_SELFTEST_CHILD` 护栏——混用若没被拒，子进程会进同一个 self-test 块再 spawn 一次。

**门禁清单自证（七道证据）**：`check_release_ready.mjs` 会扫描 `scripts/check_*.mjs`，逐个校验
① 接了 `scripts/lib/argv.mjs`；② 自己带 `--self-test`；③ 写进了本文件的脚本表；
④ **在本工作流里真的跑了 `--self-test`**；⑤ **那个 `--self-test` 此刻真的返回 0**；
⑥ **它返回 0 时还说得清自己测了什么**（stdout 是 JSON、带 `schema` 字符串、`ok` 不为 `false`）。
前三项缺任一项即 `gates.missing*` 命中并退出 1；第四条是 S106 补的，第五、六条要 `--verify-gates` 才做。
第四条补的是「门在磁盘上、也在文档里、CI 里却从不跑自检」——三道证据少一道，「全部已接入」就只是句承诺。
第五条补的是更隐蔽的一层：**前四条全是字符串匹配**。把某道门的 `--self-test` 改成 `process.exit(1)`，
前四项照样全空、`ok: true`——「写了自检」和「自检是绿的」是两件事，前者靠 `grep`，后者只能靠执行。
第六条补的是第五条的同类盲区：**退出码 0 有两种含义**——「断言全过了」和「一行都没跑」。在实际文件顶部插一句
`if (process.argv.includes('--self-test')) process.exit(0);`，该门立刻变成空壳，而第五条只看 rc，
照样 `ok: true`、`failingSelfTest: []`。所以第六道要 stdout：各门的自检本来就都吐 `<schema>@N` 的 JSON，
这道门只是把它从「习惯」变成「契约」。三种坏法各有各的字段：`missingSelfTest`（没写）、
`failingSelfTest`（跑了但红）、`exitOnlySelfTest`（跑了但空转）；三者是同一条链上的三层。
`--verify-gates` 逐门 `spawnSync(node scripts/<门> --self-test)`（自身除外，否则递归；
`timeout` 180s、`maxBuffer` 8 MiB，一门挂住只会被判红，不会把清单挂死），
rc≠0 收进 `gates.failingSelfTest`，rc=0 但拿不出自检 JSON 收进 `gates.exitOnlySelfTest`，任一非空即退出 1；
不开这个开关时两个字段都为 `null`，表示「没跑」，而不是「跑了没问题」。

**清单自身也在被检查之列（`selfChecked`）**：`--verify-gates` 原先有一句
`if (gate === 'check_release_ready.mjs') continue;`，理由是「跑自己就是递归」。实测这个理由不成立：
本文件的 `--self-test` 全程用注入 runner、**一个子进程都不 spawn**（耗时 1.2s）。而那条豁免的代价是——
把 `SELF_TEST()` 的返回值改成 `ok:false` 后，`--verify-gates` 仍 `ok:true`、`failingSelfTest` 与
`exitOnlySelfTest` 全空、rc=0。**唯一没人检查的对象，是检查者本人。**

现在清单自己也照跑，结果写进 `gates.selfChecked`（`true` 表示这一轮真的检查了自己）。
真出现「子进程再 `--verify-gates`」的递归场景时，靠 `CSIV_GATE_CHILD=1` 标记识别并记进
`gates.selfSkippedRecursion`——**并且照样判红**（problem 写明「本次运行不能作为发布依据」），
所以这个护栏不是后门：`CSIV_GATE_CHILD=1 node scripts/check_release_ready.mjs --verify-gates` 实测 rc=1。
护栏只对默认 runner（真 spawn）生效；注入 runner 时不跳过，否则 self-test 里「自己必须被检查」的断言会永远为假。

**本地镜像门禁也是一张清单（`check_local_mirror.mjs`）**：`scripts/quality_gate.ps1` 自称
"local Windows mirror of the CI quality gates"，`sync_s61.ps1` 还拿它当推送前的关卡。
但它镜像的是**几轮之前的 CI**：磁盘上 11 道门，它的 `$gate` 循环只列了 6 道；它从不跑
`--verify-gates`；而 `grep -rn quality_gate` 在整个仓库里是 **0 处**——没有人引用它，
所以没有人发现它停在那里。

现在由第十二道门守着它：镜像里的门 ∪ 显式 `$skip` 表必须等于磁盘上的 `scripts/check_*.mjs`；
`$skip` 每一项必须带理由（跑不了的门要写出来，不能靠沉默）；镜像必须跑 `--verify-gates`；
出现 `--min` / `--min-lib` 时必须与 CI 同值；`docs/ci.md` 必须提到它。
`check_release_ready.mjs` 里的清单长度断言由 `>= 11` 改为 `>= 12`，**这个数字故意写死**——
它挡的是「门被删掉」这种静默退化，改成动态值就等于每次跟自己比。

全部脚本零依赖（仅 Node 标准库），与参考项目 `image.mbt` 的做法一致：门槛判定逻辑放进版本库、
可本地复跑、带 `--self-test`，而不是散落在 workflow 的 shell 片段里。

**清单的边界是文件名（工具侧同一套判据）**：上面六道证据只扫 `scripts/check_*.mjs`。
`scripts/bump_version.mjs` 不以 `check_` 开头，于是**它的自检是否被 CI 执行，没有任何门在管**——
实测把 `ci.yml` 里那行 `node scripts/bump_version.mjs --self-test` 整段删掉，`grep -c bump_version` 归零，
而 `release_ready` 仍 `ok:true`、六个 gates 字段全空、rc=0。

所以 `check_release_ready.mjs` 里另有一张工具表 `TOOL_SELF_TESTS`，对工具用**完全相同**的三条静态判据
（源码带 `--self-test`、写进本文件、`ci.yml` 里真的跑了），结果放进 `gates.tools`：
`{count, missingSelfTest, missingDoc, missingCiSelfTest, failingSelfTest, exitOnlySelfTest}`。
`--verify-gates` 时工具也和门一样真跑一遍、一样要求「自报姓名」（无 JSON/schema 即空转）。

顺带修掉一处判据错位：原来查的是字符串 `'self-test'`（带引号、不带 `--`），各门因为
`SPEC.flags = ['self-test']` 恰好命中而过关，而 `bump_version.mjs` 里只写 `'--self-test'`，
被判成「没有自检」。**判据应当查参数 `--self-test`，不是查某个别处的写法恰好包含它。**


**第七道证据：门要报出自己的混用面，清单要真的照它试一次（S145 / 0.1.300）。**
前六道没有一道管「这道门到底接没接 `--self-test` 与其它参数的互斥拒绝」。S141 扫出两门漏网、
S144 又扫出三门，两次都是人工按 SPEC 逐个枚举出来的——**每加三道门就要再扫一遍人工**，这不是判据，是巡查。

判据分两半，缺一不可：

1. **门要声明**。每个门的 `--self-test` 输出里必须有 `mixingProbes`：该门要求被拒的参数组合（形如
   `[['--build']]`）。空数组是**明确声明**「我没有能力参数、也就没有混用面」（`check_limits` / `check_quickstart` / `check_local_mirror` 这三门就是空的）。字段缺失不是「没有混用面」，
   是「没说」——判红，记进 `gates.mixingUndeclared`。
2. **清单要真跑**。`--verify-gates` 把每个声明的 probe 接在 `--self-test` 后面跑一次，要求**两件事同时成立**：
   rc≠0 **且** 输出含 `--self-test 不接受`。只看退出码不够——参数拼错、文件不存在、断言挂了都会 rc≠0，
   那些不是「拒了混用」。未通过的进 `gates.mixingRejected`（形如 `check_formal.mjs --build`）。

**只看行为，不看代码长什么样。** 判据不去 grep 门里有没有写 `rejectSelfTestMixing`——那会把实现钉死成
一个模板，改名、换位置、换个写法就失效；而门自己声明「我要拒这个」、清单照着试一次，是行为层面的契约，
实现怎么变都行。代价是自报：但它和第六道（自检要自报姓名）是同一层次的自报，且**自报之后立刻被验证**。

两条通路都实测过红（2026-12-26，0.1.300 前）：

- 把 `check_limits.mjs` 的 `mixingProbes: []` 删掉 → `mixingUndeclared: ["check_limits.mjs"]`、rc=1；
- 把 `judgeMixingProbe` 改成恒 false（判据永不认）→ 九门全进 `mixingRejected`、rc=1。

**工具侧同口径（S146 补）**：凡进 `TOOL_SELF_TESTS` 的工具与门一样报、一样试。上一轮只扫
`check_*.mjs`，于是 `bump_version.mjs` 声明的 `mixingProbes: [['--dry-run']]` 没有任何人读——
**声明了却没人执行，与没有声明等价**，而 `mixingDeclared` 还会把它漏掉、看上去一切正常。
清单的边界由文件名决定是第六道的教训，第七道不能再重犯。两条工具侧通路实测：把该声明改成
`[['--nope']]` → `mixingRejected: ["bump_version.mjs --nope"]`、rc=1；把这行删掉 →
`mixingUndeclared: ["bump_version.mjs"]`、rc=1。

干净的树上：14 个对象全部声明（13 门 + `bump_version`，`mixingDeclared: 14`）、
`mixingUndeclared` 与 `mixingRejected` 都是空、rc=0。

判据本身也在自检里被测（`gateMixing.readOk` / `gateMixing.judgeOk`）：空数组要读成「声明了、没有 probe」、
字段缺失与写坏都要读成 `null`、`[[]]` 这种空参数组合要拒收；「拒了」必须同时满足 rc≠0 与文案命中。
**不测判据，判据写松了照样一路绿。**
## 6. 首次演练记录

| 流水线 | run | 结果 |
| --- | --- | --- |
| CI（commit `eb8ac03`、`fda037c`、`a1cd3c3`） | 53161735625、53163808106、53165313550 | 9/9 作业成功：quality、coverage、bench、三 OS × debug/release |
| Release（tag `v0.1.1`） | 53162993694 | `verify` / `GitHub Release` / `Publish` 三作业成功（当时未配置凭据，publish 只打 notice） |
| Release（tag `v0.1.2`） | 53165313207 | 三作业成功且**真的发布**：registry `walkzzz/torch@0.1.2`、`build_status = success` |
| CI（手动触发，run `53119402516`） | 53119402516 | 9/9 作业成功：quality、coverage、bench、三 OS × debug/release（含 `macos-latest` 两条） |

仓库 secret `MOONCAKES_CREDENTIALS` 已配置（内容即 `~/.moon/credentials.json`）。换账号或吊销 token 时
重新 `gh secret set MOONCAKES_CREDENTIALS < ~/.moon/credentials.json`，`moon login` 本身只支持交互式 OAuth，
不能在 workflow 里直接调。

演练中修掉的三个真问题（都属流水线自身缺陷，不是被测代码）：

1. `release.yml` 在 `if:` 里引用 `secrets` → GitHub 判定整个文件非法，每次 push 都多出一条以文件路径命名的失败 run；
   改为 job 级 `env` 承载 secret，`if: env.MOONCAKES_CREDENTIALS != ''`。
2. macOS release 上 2 元素图的分段耗时被粗粒度时钟舍入为 0，而 `describe_segments()` 只在总耗时为 0
   以外才输出成本列；断言改为"描述与总耗时一致"，不再要求微秒级非零。
3. Windows 安装器偶发 `Could not replace .moon\bin`（句柄未释放），且安装脚本在 CI 里不写 `GITHUB_PATH`；
   复合 action 内重试三次并自行追加 PATH。
