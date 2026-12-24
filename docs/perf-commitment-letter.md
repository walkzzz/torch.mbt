# 性能承诺书

> 本页是**可单独提交**的一页纸承诺，供评审直接核对；所有细节、逐项数据与历史观测见
> [`docs/perf-commitment.md`](perf-commitment.md)，机器可读基线见
> [`docs/perf-baseline.json`](../docs/perf-baseline.json)。

| 项 | 内容 |
| --- | --- |
| 承诺主体 | 蒋本雄（GitHub [@walkzzz](https://github.com/walkzzz)） |
| 项目 | MoonBit 开源大赛 · 十二月黑客松《mtorch》 |
| 模块 | `walkzzz/torch`（MTorch），16 个包，Apache-2.0 |
| 仓库 | <https://github.com/walkzzz/torch.mbt> |
| 生效版本 | `0.1.241`（2026-12-24 发布于 mooncakes.io）；本承诺对**每一个发布版本**成立 |
| 核验方式 | `node scripts/check_perf_commit.mjs`（`perf-commit@1`），未过即 CI 红、不发版 |

## 1. 承诺的形态：比值与上限，不是毫秒

同一份代码换台机器、换个 build target，毫秒数可以差 2–3 倍；**即使同构建、同机器**，连跑三次的
逐项耗时最大也能差 1.5×。因此本承诺只包含两类可跨机核验的量：

1. **比值**（规模增长比、跨后端比）——同进程内两两相除，与整机快慢无关；
2. **上限**（内存峰值、结构完备性）——绝对阈值，与整机快慢无关。

绝对毫秒**不作为承诺**，只在同一台参考机、同一 build target 内做版本间 A/B（见第 5 节）。

## 2. 五条承诺

门槛即判定条件；「最近一次采集」仅供核对量级，**判定一律以门槛为准**，数值随机器与轮次变化
（逐轮观测见 `docs/perf-commitment.md` §2）。

| 编号 | 承诺 | 门槛（判定条件） | 最近一次采集<br>（0.1.241，N=5） | 与机器无关 | 门禁入口 |
| --- | --- | --- | --- | --- | --- |
| **PC-1** | 逐元素、矩阵乘、softmax 的耗时不随规模超线性增长 | `add` 4× 元素：2.8× ≤ 比值 ≤ 6.5×；`matmul` 8× FLOPs：4× ≤ 比值 ≤ 12.5×；`softmax` 4× 元素：3× ≤ 比值 ≤ 7.5×（设下界，防止把没测到的工作算成加速） | add 4.17×/3.99×、matmul 7.26×/7.96×、softmax 5.55×/4.24×（wasm/native） | 是 | `check_perf_commit.mjs` |
| **PC-2** | 默认目标（wasm）相对 native 的劣化有上界 | 判定域由基线清单固定（`cross_backend_items`，15 项），每项 wasm/native ≤ 5.0×；清单内某项本轮 native < 0.5 ms 记为「分辨率不足」，不判违约但逐项列出，一轮超过 3 项即判红 | 清单 15 项、判定 14 项（`conv2d` 分辨率不足），最差 `randn [256,1024] (setup cost)` 1.89× | 是 | 同上 |
| **PC-3** | 同机同目标不出现性能回归 | 每项 ≤ 基线 × max(1.35, 该项实测重复性)，重复性补偿封顶 2.0×；两侧同为最小-of-N 且 N 必须相同 | 62 项全部在预算内（0 项需放宽） | 否，限参考机档（见第 3 节）；门禁自行比对指纹，不符则本项不判定 | 同上（`reference` 档） |
| **PC-4** | MLP 训练与图构建的内存峰值有上界 | `cmd/memcheck` 的 OS peak working set ≤ 24 MiB | 13.39 MiB（图构建 phase 8.25 MiB） | 是 | 同上 |
| **PC-5** | 基准必须跑全 | 关键项（matmul / 训练步 / conv2d / softmax / IR execute）齐全、无 `failed` 行、每目标 ≥ 12 条度量 | 31 wasm + 31 native 条 | 是 | 同上 |

## 3. 测量与判定口径（缺一条上述承诺就不可信）

1. **轮长跟着工作量走**：每行先热身、再标定，把每轮迭代数定到「至少 20 ms 的工作」（下限 5 次、
   上限 50000 次），重复 5 轮，报**最快的一轮**。固定次数伺候不了 1 µs 与 20 ms 两端的行。
2. **绝对值取最小-of-N，两侧 N 必须相同**：基线按 5 份录（`--record --min-samples=5`），采样数不一致
   时门禁**拒判**（`exit 1`）而不是硬比——否则等于拿 "best of 15" 要求 "best of 9"，会系统性偏红。
3. **比值取中位数**：PC-1 / PC-2 是标量估计，取最小值等于把噪声单向翻译成「跌破承诺带」。
4. **PC-3 的阈值随重复性抬高且有天花板**：阈值 = `max(1.35, 本次 N 份 max/min, 基线记录的 max/min)`，
   上限 2.0×；噪声超过上限则不补偿、直接判「本轮不可判定」并给出降负载重跑指引；超过一半的项同时
   超预算时判为**整机降速**，指向第 5 节的双版本 A/B，而不是让人去逐个内核找不存在的回归。

参考机指纹（`docs/perf-baseline.json` 的 `env` 段）：Windows 11 x86_64 / 12th Gen Intel Core
i5-12600KF / 16 逻辑核 / moon 0.1.20261126 / node v22.23.2，单线程。

## 4. 复现（任何评审机，PC-1 / PC-2 / PC-4 / PC-5）

```bash
for i in 1 2 3 4 5; do
  moon run --release cmd/bench                 > bench-wasm-$i.txt 2>&1
  moon run --target native --release cmd/bench > bench-native-$i.txt 2>&1
done
moon run --target native cmd/memcheck > memcheck.txt 2>&1

# 与机器无关的四条承诺（任何机器都能复现）
node scripts/check_perf_commit.mjs --profile=ci \
  --wasm=bench-wasm-1.txt,bench-wasm-2.txt,bench-wasm-3.txt,bench-wasm-4.txt,bench-wasm-5.txt \
  --native=bench-native-1.txt,bench-native-2.txt,bench-native-3.txt,bench-native-4.txt,bench-native-5.txt \
  --mem=memcheck.txt

# PC-3 需要与基线同档的参考机（第 3 节指纹），命令同上、去掉 --profile=ci
```

退出码 `0` 即全部承诺成立，`1` 会逐条打印哪一项、多少、门槛多少。

## 5. 违约处置（固定顺序，不允许跳步）

1. **复现**：按同一 N 重跑，确认不是采样噪声（输出里「已按实测重复性放宽」的项若仍在名单上，说明慢是稳定的）。
2. **定位**：按被点名的指标找到内核；若名单是「整机降速」，先 `git worktree` 检出上一版 tag，
   在同一台机器上用同一门禁做 A/B——比值不受降速影响，能分清是环境还是代码。
3. **修复**：优先改实现，不改门槛。
4. **更新基线**：仅当确认是环境 / 工具链漂移而非代码回归，用 `--record --min-samples=5` 重录，
   并在 PR 描述与 CHANGELOG 里写明原因与新数值。
5. **禁止**：放宽 `regression_max_ratio`、把 `noise_compensation_max_ratio` 抬到噪声以上、删度量、
   跳过门禁、用 `--profile=ci` 规避 PC-3、用采样数不一致的输出凑通过。

## 6. 明确不承诺

- 跨机器的绝对毫秒，以及比本机实测重复性更细的单项绝对回归；
- GPU / 昇腾 CANN / ONNX 后端的性能（尚未落地，没有可测对象就不给数字）；
- 多线程加速（当前全部单线程，基准也在单线程口径下采集）；
- 并发吞吐与长时间稳定性；也不承诺首版之后永不回归——只承诺**每次变更都过 PC-1..PC-5**。

## 7. 修订规则

- 门槛**只允许收紧**；任何放宽都必须在 `CHANGELOG.md` 与 `docs/perf-commitment.md` 写明理由与证据，
  并在本报更新版本号。
- 本报每版随 `docs/perf-commitment.md` 同步；两者冲突时以 `docs/perf-commitment.md` 与
  `docs/perf-baseline.json` 为准（后两者被门禁直接读取）。

## 8. 证据索引

| 证据 | 位置 |
| --- | --- |
| 承诺条款全文与逐轮观测 | `docs/perf-commitment.md` |
| 机器可读基线（门槛、噪声、参考值、机器指纹） | `docs/perf-baseline.json` |
| 原始量级参考 | `docs/benchmarks.md` |
| 测量程序 | `cmd/bench`（`cmd/bench/metrics.mbt::plan_iterations` 决定每轮迭代数） |
| CI 作业 | `Bench + memory probe`（每次 push 执行第 4 节命令，`--profile=ci`） |
| CI 产物 | `bench-wasm.txt` / `bench-native.txt` / `memcheck.txt` / `perf-commit.json` |
