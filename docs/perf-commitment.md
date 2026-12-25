# 性能承诺

本页是可核验的性能承诺，不是宣传数字。每一条承诺都绑一条能在本仓库跑出来的命令和
一道会失败的 CI 门禁；跑不出来的承诺不写在这里（与 `docs/limits.md` 同一纪律）。

- 承诺协议：`scripts/check_perf_commit.mjs`（`perf-commit@1`）
- 基线数据：`docs/perf-baseline.json`（`perf-baseline@1`，`sampling: min-of-5`，含每项实测重复性 `noise`）
- 原始量级参考：`docs/benchmarks.md`
- 测量程序：`cmd/bench`（`cmd/bench/metrics.mbt::plan_iterations` 决定每轮迭代数）
- 一页纸承诺书（可单独提交给评审）：[`docs/perf-commitment-letter.md`](perf-commitment-letter.md)

## 0. 承诺的是比值，不是毫秒

同一份代码换台机器、换个 build target，毫秒数可以差 2–3 倍；**即使同构建、同机器**，
连跑三次的逐项耗时最大也能差 1.5×，亚毫秒项（`max_pool2d` 0.0718 / 0.1415 / 0.153 ms）
差到 2.1×。因此：

| 承诺类型 | 是否受机器影响 | 怎么核验 |
| --- | --- | --- |
| 复杂度增长比、跨后端比、内存上限、结构完备 | 不受 | 任何机器上 `exit 0/1` 即可判定 |
| 绝对毫秒 | 受 | 只在参考机、同 build target 内与基线做 A/B |

四条配套口径，缺一条上述承诺就不可信：

1. **轮长跟着工作量走。** `cmd/bench` 每行先做一次热身、一次标定，再按
   `plan_iterations` 把每轮迭代数定到"至少 20 ms 的工作"（下限 5 次、上限 50000 次），
   重复 5 轮，**报最快的一轮**。0.1.221 之前是"固定 5 次、报平均值"：`mlp graph: verify`
   一行只值 1 µs，5 次合计 5 µs，一次调度抖动就翻倍；而 `add` 那行 5 次已经 5 ms。
   同一个固定次数伺候不了 1 µs 和 20 ms 两端的行。
2. **绝对值取最小-of-N，且两侧 N 必须相同。** 绝对耗时取 N 份输出的最小值（参考机 5 份），
   基线也必须按同一 N 录（`--record` 拒绝少于 `--min-samples`）。最小值的左尾随 N 收缩，
   基线 5 份、判定 3 份等于拿 "best of 15" 去要求 "best of 9"，门禁会系统性偏红——所以
   采样数不一致时**拒判**（`exit 1`，提示对齐后重跑），而不是硬比。
3. **比值取中位数。** PC-1 的 big/small、PC-2 的 wasm/native 是标量估计，取最小值等于把
   噪声单向翻译成"跌破承诺带"。实测同一份代码三次 `scaling softmax, 4x elements (native)`
   是 2.98× / 3.88× / 3.35×（真值约 3.6×，承诺带 [3.0, 7.5]），取最小就是拿最坏的一次判违约。
4. **PC-3 的阈值随重复性抬高，且有天花板。** 每项的判定阈值是
   `max(1.35, 本次 N 份的 max/min, 基线记录时的 max/min)`，上限 `noise_compensation_max_ratio`
   （默认 2.0）。噪声大于预算时"1.35× 回归"与抖动在数学上不可分，把阈值抬到噪声本身并在
   输出里写明放宽了几项；噪声超过上限（整机被别人占着）则不补偿、直接判"本轮不可判定"。
   另外：超过一半的项同时超预算时判为**整机降速**（真实回归不会同时命中互不相关的内核），
   输出会指向 §4 的 A/B 复测，而不是让人去逐个内核找不存在的死代码。
5. **PC-3 只在参考机上判。** 门禁跑 `--profile=reference` 时会先拿本机指纹
   （`os.cpus()[0].model` 的型号包含匹配 + 逻辑核数相等）与基线 `env` 比对；不符时
   PC-3 标 `skipped` 并进报告顶层的 `notJudged`（`[{id, reason: 'host-mismatch', detail}]`），
   而不是给出一个"通过"或"回归"。
   理由很直接：绝对耗时换台机器就换了一套数，拿环境差异冒充代码回归（或反过来用
   慢机基线在快机上全绿）都是无效结论。容器 / CI runner 里 `os.cpus()` 常只看到限额后的
   核数，可显式 `--host-cpu= --host-cores=` 声明。基线没记 cpu 时无从比对，仍按旧行为判。

本机上 PC-3 的实际分辨率（0.1.221 录制的 `noise` 字段）：native 侧 1.27–1.86×、
wasm 侧 1.15–1.45×。比这更细的单项绝对回归在这台机器上测不出来，要靠 PC-1/PC-2
（同进程内比值，与大范围降速无关）与 §4 的双版本 A/B。

## 1. 参考机

`docs/perf-baseline.json` 的 `env` 段是这台机器的指纹：

| 项 | 值 |
| --- | --- |
| CPU | 12th Gen Intel(R) Core(TM) i5-12600KF，16 逻辑核 |
| OS | Windows 11 专业版 x86_64 |
| 工具链 | moon 0.1.20261126、node v22.23.2 |
| 采集 | 2026-12-23（0.1.228 批次；0.1.229–0.1.242 十四轮未重录，见 §2 的 PC-3 说明），每目标 5 次独立进程运行，逐指标取最小值（31 + 31 条度量）；同一份输出里每行又是"5 轮取最快轮" |

```bash
for i in 1 2 3 4 5; do
  moon run --release cmd/bench                 > bench-wasm-$i.txt 2>&1
  moon run --target native --release cmd/bench > bench-native-$i.txt 2>&1
done
moon run --target native cmd/memcheck > memcheck.txt 2>&1
node scripts/check_perf_commit.mjs \
  --wasm=bench-wasm-1.txt,bench-wasm-2.txt,bench-wasm-3.txt,bench-wasm-4.txt,bench-wasm-5.txt \
  --native=bench-native-1.txt,bench-native-2.txt,bench-native-3.txt,bench-native-4.txt,bench-native-5.txt \
  --mem=memcheck.txt
```

重录基线（`--record`）用同一条命令加 `--record --min-samples=5`，并带上机器指纹
`--os/--cpu/--cores/--moon`：基线里少了机器身份，跨机比较就没有意义。

这句话不是提醒，是门禁行为：判定前会把本机 `os.cpus()[0].model` 与基线 `env.cpu` 做包含
匹配、并要求逻辑核数相等（`scripts/check_perf_commit.mjs` 的 `describeHostMismatch`）。
不符时 PC-3 不判定——报告里出现
`"notJudged": [{"id": "PC-3", "reason": "host-mismatch", "detail": "skipped：非参考机：cpu …"}]`
和一条写明两边指纹的 `skipped` 明细，PC-1/PC-2/PC-4/PC-5 照判（这三项是与机器无关的比值与结构检查）。
`reason` 是机器可读的跳过理由（`host-mismatch` / `ci-profile`），因为同一份 `perf-commit.json`
被单独归档后，光看 `["PC-3"]` 分不清「ci 档本来不判」和「这台机器不是参考机」——两种情况的
处置截然不同（前者无事，后者要换机重跑）。

## 2. 承诺条款

| 编号 | 承诺 | 门槛 | 参考机实测（每轮 push 现跑，最小-of-5；PC-3 的基线批见 §1） | 违约判定 |
| --- | --- | --- | --- | --- |
| PC-1 | 逐元素、矩阵乘、softmax 的耗时不随规模超线性增长 | add 4× 元素 ≤ 6.5×；matmul 8× FLOPs ≤ 12.5×；softmax 4× 元素 ≤ 7.5×（两个目标都测，且不得低于下界，防止把没测到的工作算成加速；比值取 N 次的中位数） | add 4.17×(wasm)/3.99×(native)；matmul 7.26×/7.96×；softmax 5.55×/4.24× | 超出带宽即 `exit 1`，说明核退化（分块失效、缓存击穿）或度量失真 |
| PC-2 | 默认目标（wasm）相对 native 的劣化有上界 | 判定域由基线清单 `cross_backend_items` 固定（15 项），每项 wasm/native ≤ 5.0×（两侧均取中位数）；清单内某项本轮 native < 0.5 ms 记为「分辨率不足」，不判违约但逐项列出，一轮超过 3 项即判红。清单只由人在重录时改（默认沿用，`--items=auto` 才按测量重算），不由每轮测量决定 | 清单 15 项、判定 14 项（`conv2d` 分辨率不足），最差 `randn [256,1024] (setup cost)` 1.89×（计算类算子 ≤ 2.2×） | 清单内任一项超 5×、清单项本轮缺数据、分辨率不足超 3 项，三者任一即拦 |
| PC-3 | 同机同目标不出现性能回归 | 每项 ≤ 基线 × max(1.35, 该项实测重复性)，重复性封顶 2.0×；两侧同为最小-of-5 | 0.1.230–0.1.235 六轮均第一批即 62 项全部在预算内（0 项需要放宽）；0.1.236 第一批红了单项 `native/plan, DP (20 nodes, 2 backends)` 1.53×（本机负载 41%、Emulator+ToDesk 常驻），按 §4 第 2 步降负载重采第二批后 62 项全绿；0.1.237 第一批红了 `native/elementwise add [256,1024]` 1.88×（已按实测重复性放宽到 1.61×，本机负载 48%），重采第二批 62 项全绿；0.1.238 **第一批 62 项全部在预算内**（0 项需要放宽，本机负载 30%–42%）；0.1.239 同样第一批 62 项全部在预算内（负载先测到 70%–100%、等到 20%–32% 才开跑，0 项需要放宽）；0.1.240 第一批即 62 项全部在预算内（0 项需要放宽，开跑前负载 20%）；0.1.241 同样第一批 62 项全绿（0 项需要放宽，开跑前负载 11%）；上一轮（0.1.229）的 7 批全红随后由同机 A/B 判为环境漂移，见下段。同机 0.1.224 的两批曾各红一项、且不是同一项（1.38×>1.35×、1.42×>1.41×、1.54×>1.51×），当时判为采集环境噪声；0.1.225–0.1.227 三批全绿支持该判断；0.1.228 的第一批在负载 39% 时红了两项（`wasm/conv2d` 1.45× 而本项重复性 3.81× 超过 2× 补偿上限、`wasm/IR execute` 1.41×），门禁自己判「本轮不可判定，先降负载重跑」，降负载后第二批 62 项全绿；0.1.229 轮次 reference 档连跑 7 批、**没有一批全绿**，而且每批点名的项各不相同（`native/tanh`、`wasm/Linear 32x784 -> 128` 三批 1.40–1.43×、`wasm/prune`、`native/plan DP`、`wasm/elementwise add`、`wasm/max_pool2d` 1.68×、`native/max_pool2d`），比值 1.38–1.68×、本项实测重复性 1.35–1.51×；31 条度量相对基线的中位比值 1.08×（wasm）/1.11×（native）。按 §4 第 2 步在 `v0.1.228` tag 的 worktree 上同机 A/B（各 3 份、逐项最小-of-3）：31 项中位 new/old = 0.997，`wasm/Linear` 0.98×、`wasm/elementwise add` 0.72×——本轮代码没有回归，红的是基线记录（08:54）之后机器状态的变化（此后 Emulator / ToDesk 常驻，占 1.5–2.5 核，本机负载 21%–27%）。**本轮不重录基线**：§4 第 4 步只在噪声受控时用，而此刻 `add [256,1024]` 在 5 份之间仍有 1.6–2.7 ms 的跨度，重录等于把一次抖动固化成长期口径。该偏差按 G5 记为"显式接受的残余风险"。台账里那条"PC-3 的绝对值基线没有机器状态前置条件"其实是两件事，0.1.244 只关掉其中一件：**跨机不可比**已修——门禁现在先比对基线 `env` 的 cpu 与核数，不符则 PC-3 标 `skipped` 并进 `notJudged`，不再给出一个看起来有效的判定；**同机负载波动**仍 open（同一份代码在 39% / 48% 负载上各红一批、降负载即全绿），要修它得让采集时的负载参与判定，属于另一件事，按 §4 走 A/B 复测。 | 超预算即拦；半数以上同时超预算判"整机降速"→ 走 §4 的 A/B，不逐个内核追 |
| PC-4 | MLP 训练与图构建的内存峰值有上界 | `memcheck` 的 OS peak working set ≤ 24 MiB | 13.39 MiB（训练 30 步后峰值工作集；图构建 phase 8.25 MiB，+4 KiB） | 超上限即拦 |
| PC-5 | 基准必须跑全 | 关键项（matmul / 训练步 / conv2d / softmax / IR execute）齐全、无 `failed` 行、每目标 ≥ 12 条度量 | 31 wasm + 31 native | 缺项或失败即拦 |

派生吞吐（参考机 native，由基线数值换算，不构成单点保证）：`add ≈ 232 Melem/s`、
`matmul ≈ 5.1 GFLOP/s`、`Linear ≈ 2.6 GFLOP/s`、`conv2d ≈ 0.76 GFLOP/s`、
`softmax ≈ 90 Melem/s`、`log_softmax ≈ 89 Melem/s`、
`MLP 784-128-10 训练步 ≈ 141 步/秒（bs=32）`。

## 3. 承诺的边界（明确不承诺）

- 不承诺跨机器的绝对毫秒：换 CPU / OS / 工具链版本，毫秒数会变，只承诺上表的比值。
- 不承诺 GPU、昇腾 CANN、ONNX 后端的性能：这些后端尚未落地（见 `docs/roadmap.md`），
  没有可测对象就不给数字。
- 不承诺多线程加速：当前全部单线程，基准也在单线程口径下采集。
- 不承诺并发吞吐与长稳表现；也不承诺首版之后永不回归——只承诺每次变更都过 PC-1..PC-5。
- 不把 setup 成本（`randn`、`memcheck` 的进程启动）算进算力数字：它们在计时区外或单列。
- 不承诺比本机重复性更细的单项绝对回归。本机 `noise` 字段实测 1.15–1.86×，因此
  PC-3 在这台机器上的有效分辨率就是这个量级；要卡到 1.35× 以下的单项差异，只能在
  噪声受控的环境里跑，或按 §4 第 2 步对同一台机器上的两个版本做 A/B（比值不受降速影响）。
  这也是为什么 PC-1/PC-2 保留为独立的、与整机速度无关的检查：它们不改口径、不随噪声放宽。

## 4. 违约处置

门禁失败时脚本会指名哪一项、多少、门槛多少，例如：

```
 - PC-1.add.wasm scaling add, 4x elements (wasm): ratio=16.2x，承诺带 [2.8, 6.5] ← 违约
 - PC-3 回归预算 ≤ 1.35x 基线: native/tanh [256, 1024] 1.67x > 1.46x（已按实测重复性 1.46x 放宽）
 - PC-3 回归预算 ≤ 1.35x 基线: 整机降速疑似：24/62 项同时超预算（真实回归不会同时命中互不相关的内核）→ 本轮不可判定
 - PC-3 回归预算 ≤ 1.35x 基线: 采样数不一致：基线 5 份，本次 wasm 3 / native 3 份
 - PC-4 内存峰值 ≤ 24 MiB: 40 MiB，承诺 ≤ 24 MiB
```

处置顺序固定，不允许跳步：

1. **复现**：先确认不是采样噪声——按同一 N 重跑一遍（参考机 5 份）；输出里"已按实测重复性
   放宽"的那几项若仍在名单上，说明它们的慢是稳定的。
2. **定位**：按被点名的指标找到对应内核（如 `ops/matmul.mbt`），同会话 A/B 对比。
   名单是**整机降速**时不做这一步：先 `git worktree` 检出上一版 tag，在同一个门禁上跑
   A/B——两个版本在同一台机器上对打，比值不受降速影响，能分清是环境还是代码。
3. **修复**：优先改实现，不改门槛。
4. **更新基线**（仅当确认是环境/工具链漂移而非代码回归）：
   `node scripts/check_perf_commit.mjs --record --min-samples=5 --wasm=a,b,c,d,e --native=f,g,h,i,j --mem=memcheck.txt --os=… --cpu=… --cores=… --moon=… > docs/perf-baseline.json`，
   并在 PR 描述里写明原因与新数值。重录本身会写入该机器的 `noise` 字段，不是"把门槛调松"。

   **重录不改判定域**：默认沿用基线里已有的 `cross_backend_items`，只更新耗时与噪声。
   本次测得 ≥ 0.5 ms 但不在清单里的项、以及清单内本次低于 0.5 ms 或没测到的项，都逐项
   报到 stderr，并写进基线新增的 `cross_backend_items_diff` 字段（`mode` 为 `carry` 时
   另带 `unlisted` / `below` / `missing` 三组；`auto` 时带 `added` / `removed` 与前后计数）。
   **为什么要落进基线**：stderr 只有当场的人看得见，而基线是被提交、被归档、被下一个
   人（或下一轮的我）读的那份东西。域变了却只在终端留痕，等于「承诺覆盖哪些项」变成
   一次不可追的决定——基线里只剩一个 14 项的数组，没人说得清 `conv2d` 何时离开。
   该字段对判定完全无影响（判定只读 `cross_backend_items`），因此没有升
   `perf-baseline@1` 的 schema：schema 版本表达「读方必须理解的结构」，不是变更戳。要按本次测量重算清单必须显式 `--items=auto`——
   清单是承诺覆盖哪些项，不该由一次重录重新投票（0.1.242 的基线若直接用旧口径重录，
   `conv2d`（记录 0.582 ms）会掉到门限以下，15 项静默变 14）。
5. **禁止**：放宽 `regression_max_ratio`、把 `noise_compensation_max_ratio` 抬到噪声以上、
   删度量、跳过门禁、用 `--profile=ci` 规避 PC-3、用采样数不一致的输出凑通过。

## 5. 与申报/验收的对应关系

申报书《性能承诺》一节直接引用本页编号：PC-1 / PC-2 / PC-4 / PC-5 与机器无关，任何评审
环境都能复现；PC-3 需在参考机档复现。CI 的 `Bench + memory probe` 作业每次 push 都执行
同一套命令（`--profile=ci`），产物 `bench-wasm.txt` / `bench-native.txt` / `memcheck.txt` /
`perf-commit.json` 作为证据附件保留。
