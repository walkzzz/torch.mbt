# 性能承诺

本页是可核验的性能承诺，不是宣传数字。每一条承诺都绑一条能在本仓库跑出来的命令和
一道会失败的 CI 门禁；跑不出来的承诺不写在这里（与 `docs/limits.md` 同一纪律）。

- 承诺协议：`scripts/check_perf_commit.mjs`（`perf-commit@1`）
- 基线数据：`docs/perf-baseline.json`（`perf-baseline@1`，`sampling: min-of-3`）
- 原始量级参考：`docs/benchmarks.md`

## 0. 承诺的是比值，不是毫秒

同一份代码换台机器、换个 build target，毫秒数可以差 2–3 倍；**即使同构建、同机器**，
连跑三次的逐项耗时最大也能差 1.5×，亚毫秒项（`max_pool2d` 0.0718 / 0.1415 / 0.153 ms）
差到 2.1×。因此：

| 承诺类型 | 是否受机器影响 | 怎么核验 |
| --- | --- | --- |
| 复杂度增长比、跨后端比、内存上限、结构完备 | 不受 | 任何机器上 `exit 0/1` 即可判定 |
| 绝对毫秒 | 受 | 只在参考机、同 build target 内与基线做 A/B |

两条配套口径，缺一条上述承诺就不可信：

1. **采样取最小-of-N。** 门禁对每个指标取 N 份运行输出的最小值（默认 3 份，`--wasm=a.txt,b.txt,c.txt`）。
   拿单次快照做回归判断，会把 1.5× 的抖动当成违约——本页第一版就是这么假红过一次
   （同一份代码单次跑出 `IR execute` 2.42× 基线，而三次采样后的最小值只有 1.0×）。
2. **基线也必须是最小-of-N。** `--record` 要求每个目标 ≥3 份输出，否则直接 `exit 2`，
   避免把某一次抖动固化成基线。

## 1. 参考机

`docs/perf-baseline.json` 的 `env` 段是这台机器的指纹：

| 项 | 值 |
| --- | --- |
| CPU | 12th Gen Intel(R) Core(TM) i5-12600KF，16 逻辑核 |
| OS | Windows 11 专业版 x86_64 |
| 工具链 | moon 0.1.20261126、node v22.23.2 |
| 采集 | 2026-12-23，每目标 3 次独立进程运行，逐指标取最小值（31 + 31 条度量） |

```bash
for i in 1 2 3; do
  moon run --release cmd/bench                 > bench-wasm-$i.txt 2>&1
  moon run --target native --release cmd/bench > bench-native-$i.txt 2>&1
done
moon run --target native cmd/memcheck > memcheck.txt 2>&1
node scripts/check_perf_commit.mjs \
  --wasm=bench-wasm-1.txt,bench-wasm-2.txt,bench-wasm-3.txt \
  --native=bench-native-1.txt,bench-native-2.txt,bench-native-3.txt \
  --mem=memcheck.txt
```

## 2. 承诺条款

| 编号 | 承诺 | 门槛 | 参考机实测（2026-12-23，最小-of-3） | 违约判定 |
| --- | --- | --- | --- | --- |
| PC-1 | 逐元素、矩阵乘、softmax 的耗时不随规模超线性增长 | add 4× 元素 ≤ 6.5×；matmul 8× FLOPs ≤ 12.5×；softmax 4× 元素 ≤ 7.5×（两个目标都测，且不得低于下界，防止把没测到的工作算成加速） | add 4.27×(wasm)/3.67×(native)；matmul 5.78×/7.53×；softmax 3.87×/3.92× | 超出带宽即 `exit 1`，说明核退化（分块失效、缓存击穿）或度量失真 |
| PC-2 | 默认目标（wasm）相对 native 的劣化有上界 | native ≥ 0.5 ms 的项，wasm/native ≤ 5.0× | 15 项参与，最差 `randn` 2.62×（计算类算子 ≤ 2.2×） | 任一项超 5× 即拦 |
| PC-3 | 同机同目标不出现性能回归 | 每项 ≤ 基线 × 1.35（两侧同为最小-of-3） | 31 + 31 项全部在预算内 | 超预算即拦，须按 §4 处理 |
| PC-4 | MLP 训练与图构建的内存峰值有上界 | `memcheck` 的 OS peak working set ≤ 24 MiB | 13.13 MiB（训练 30 步后峰值工作集；图构建 phase 7.86 MiB） | 超上限即拦 |
| PC-5 | 基准必须跑全 | 关键项（matmul / 训练步 / conv2d / softmax / IR execute）齐全、无 `failed` 行、每目标 ≥ 12 条度量 | 31 wasm + 31 native | 缺项或失败即拦 |

派生吞吐（参考机 native，由基线数值换算，不构成单点保证）：`add ≈ 257 Melem/s`、
`matmul ≈ 6.4 GFLOP/s`、`Linear ≈ 2.9 GFLOP/s`、`conv2d ≈ 0.85 GFLOP/s`、
`softmax ≈ 98 Melem/s`、`log_softmax ≈ 96 Melem/s`、
`MLP 784-128-10 训练步 ≈ 125 步/秒（bs=32）`。

## 3. 承诺的边界（明确不承诺）

- 不承诺跨机器的绝对毫秒：换 CPU / OS / 工具链版本，毫秒数会变，只承诺上表的比值。
- 不承诺 GPU、昇腾 CANN、ONNX 后端的性能：这些后端尚未落地（见 `docs/roadmap.md`），
  没有可测对象就不给数字。
- 不承诺多线程加速：当前全部单线程，基准也在单线程口径下采集。
- 不承诺并发吞吐与长稳表现；也不承诺首版之后永不回归——只承诺每次变更都过 PC-1..PC-5。
- 不把 setup 成本（`randn`、`memcheck` 的进程启动）算进算力数字：它们在计时区外或单列。

## 4. 违约处置

门禁失败时脚本会指名哪一项、多少、门槛多少，例如：

```
 - PC-1.add.wasm scaling add, 4x elements (wasm): ratio=16.2x，承诺带 [2.8, 6.5] ← 违约
 - PC-4 内存峰值 ≤ 24 MiB: 40 MiB，承诺 ≤ 24 MiB
```

处置顺序固定，不允许跳步：

1. **复现**：先确认不是采样噪声——重跑 3 次，用最小-of-3 再判一次（这一步能消掉绝大多数假红）。
2. **定位**：按被点名的指标找到对应内核（如 `ops/matmul.mbt`），同会话 A/B 对比。
3. **修复**：优先改实现，不改门槛。
4. **更新基线**（仅当确认是环境/工具链漂移而非代码回归）：
   `node scripts/check_perf_commit.mjs --record --wasm=a,b,c --native=d,e,f --mem=memcheck.txt > docs/perf-baseline.json`，
   并在 PR 描述里写明原因与新数值。
5. **禁止**：放宽 `regression_max_ratio`、删度量、跳过门禁、用 `--profile=ci` 规避 PC-3。

## 5. 与申报/验收的对应关系

申报书《性能承诺》一节直接引用本页编号：PC-1 / PC-2 / PC-4 / PC-5 与机器无关，任何评审
环境都能复现；PC-3 需在参考机档复现。CI 的 `Bench + memory probe` 作业每次 push 都执行
同一套命令（`--profile=ci`），产物 `bench-wasm.txt` / `bench-native.txt` / `memcheck.txt` /
`perf-commit.json` 作为证据附件保留。
