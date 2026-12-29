# 首期交付验收对照（V0.1 / 本期赛期范围）

本文件把「首期交付目标」的每一项落到可执行命令、可检查文件与可复现数据上，供评审与申报引用。
所有命令均在仓库根目录（`torch.mbt/`）执行，工具链 `moon 0.1.20261218` / `moonc v1.0.0-rc3+59b6157b9`（比赛要求 `moonc >= 1.0.0-rc3`）。

## 0. 比赛验收九条对照

| # | 验收条 | 证据（命令 / 文件） | 实测结果 |
| --- | --- | --- | --- |
| 1 | MoonBit 为主要语言，`moonc >= 1.0.0-rc3` | `moonc -v`；751 个受版本控制文件里 463 个 `.mbt`（其余为文档、脚本、CI） | `v1.0.0-rc3+59b6157b9`；`core/tensor/ops/nn/optim/train/ir` 全部 MoonBit |
| 2 | GitHub 仓库公开、提交记录清晰 | <https://github.com/walkzzz/torch.mbt>；`git log --oneline` | `visibility=PUBLIC`；760 个提交，`feat/fix/chore/docs/test` 前缀 + 每版一条 release 行 |
| 3 | 源代码结构清晰、能完成声明的核心功能 | `README.mbt.md`《架构分层》；`docs/architecture.md`；`scripts/check_scope.mjs` | 6 层（core / tensor / ops / nn / optim / ir），申报 11 项逐条机器核验 `ok=true` |
| 4 | README 说明目标 / 安装 / 用法 / 示例，且可复现 | `README.mbt.md`《快速开始》；`moon add walkzzz/torch@0.1.393` | 空目录深克隆后 `moon check --target wasm` 与 `moon test --target native` 均 `rc=0`（1436/1436） |
| 5 | 持续集成覆盖检查 / 构建 / 测试 | `.github/workflows/ci.yml`（quality / test / test-release / coverage / bench / consumer） | 三 OS × debug/release 矩阵；`quality` 含 `fmt --check`、四目标 `check --deny-warn`、`*.mbti` 漂移、11 条门禁 |
| 6 | 至少一个可运行示例或最小样例 | `examples/minimal.mbt`（三行前向）；`moon run cmd/main` | 演示实跑 `rc=0`，输出张量 / 解析梯度 / MLP 损失 / 规划链路；`examples/minimal_wbtest.mbt` 断言等于手算 |
| 7 | 完整测试覆盖核心功能路径 | `moon test --target all`；`moon coverage report -f summary` | 四目标各 **1436/1436**；覆盖率全仓 83.45%、库包 **98.92%** |
| 8 | 已发布到 mooncakes.io | `https://mooncakes.io/api/v0/modules/walkzzz/torch` | `latest_version=0.1.393`、`build_status=success`、注册表共 385 个版本 |
| 9 | OSI 认可的开源许可证；移植须合规 | `LICENSE`（Apache-2.0）、`NOTICE`、`moon.mod` 的 `license` | GitHub 识别 `apache-2.0`；无第三方代码收录，PyTorch 仅为 API 风格参照（见《许可证》） |

## 1. 总览

| # | 验收项 | 落地位置 | 验证方式 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | Tensor 抽象（shape / dtype / strides / device / requires_grad） | `tensor/tensor.mbt`、`core/shape.mbt`、`core/dtype.mbt`、`core/device.mbt` | 字段直读 + `is_contiguous`/`contiguous_strides` 一致性测试 | 通过 |
| 2 | 25 个 MVP 算子 | `ops/*.mbt`（97 个公开函数，含扩展算子 `take_rows`/`gather`/`scatter_add`/`einsum` 与比较族 `less`/`greater`/`less_equal`/`greater_equal`）、`nn/attention.mbt`（`MultiheadAttention`）、`ir/op.mbt`（59 个 `OpKind`） | `ir/op_coverage_wbtest.mbt` 逐个 `OpKind` 执行；`ops/loss_wbtest.mbt` 10 项（`nll_loss` 前向/梯度/三类拒绝、`cross_entropy` 的 log-sum-exp 稳定形式与三类拒绝） | 通过 |
| 3 | 反向自动微分（前向记录 / backward / 梯度累加 / no_grad） | `tensor/autograd.mbt`、`core/mode.mbt` | 有限差分对拍 + 梯度累加测试 | 通过 |
| 4 | nn 模块（Linear / Conv2d / ReLU / Softmax / BatchNorm2d / BatchNorm1d / LayerNorm / Sequential） | `nn/*.mbt` | `nn/nn_wbtest.mbt` 12 项 + `nn/batchnorm1d_wbtest.mbt` 7 项 + `nn/activation_wbtest.mbt` 14 项（含 5 项包装层委托：`ReLU`/`Sigmoid`/`Tanh` 逐位相等、`SoftmaxLayer` 的 `dim` 落到核上、`Flatten` 的 `start_dim`） | 通过 |
| 5 | 优化器 SGD / Adam / AdamW / RMSprop | `optim/sgd.mbt`、`optim/adam.mbt`、`optim/rmsprop.mbt` | `optim/*_wbtest.mbt` 35 项 | 通过 |
| 6 | CPU reference 后端 + WASM f32 推理 | `ir/backend.mbt`、`ir/exec.mbt` | 规划/执行对拍；`preferred_target="wasm"` | 通过 |
| 7 | 示例：MLP 784-128-10 收敛 | `examples/mlp.mbt::train_mlp_mnist` | 见 §3 实测曲线 | 通过 |
| 8 | 示例：小 CNN 推理 | `examples/cnn.mbt::cnn_logits` | `examples` 包测试 + `cmd/main` 演示 | 通过 |
| 9 | CPU ↔ WASM 跨后端一致性测试 | `ir/exec_plan_wbtest.mbt`、`examples/parity.mbt` | 同一张图三种规划输出逐位相同；含 `conv2d`/`max_pool2d` 的 CNN 在混排与单后端下逐位相同（§4.2） | 通过 |
| 10 | 三 OS CI + CD | `.github/workflows/ci.yml`、`.github/workflows/release.yml`、`docs/ci.md` | 5 个作业名（quality / test / test-release / coverage / bench）；`test` 与 `test-release` 是矩阵，`push` 上跑 ubuntu + Windows × debug/release 共 7 个作业，macOS 在 PR 与手动触发时加入凑齐三 OS；tag 触发发布 | 通过 |
| 11 | README 与使用文档 | `README.mbt.md`、`docs/architecture.md`、`docs/benchmarks.md` | 与本文件互相引用 | 通过 |
| 12 | 发布 mooncakes.io | `moon.mod` | `moon publish`；registry 侧 `build_status=success` | 通过 |
| 13 | 开源许可证合规 | `LICENSE`、`NOTICE`、`moon.mod`、`README.mbt.md` | 四处声明一致 + 发布包内容核对 | 通过 |

## 2. 单命令复核

```bash
moon check --deny-warn            # 零警告
moon fmt && git diff --exit-code  # 无格式漂移
moon test --target all            # 1436/1436 × native / wasm / wasm-gc / js
moon test --target all --release  # 同上
moon run --target native cmd/memcheck
moon run --release cmd/bench

# 与 CI 同一套闸门（脚本可在本地复跑）
node scripts/check_release_ready.mjs --self-test && node scripts/check_release_ready.mjs
node scripts/check_scope.mjs --self-test && node scripts/check_scope.mjs   # 申报范围逐条核验
moon test --enable-coverage --target native
moon coverage report -f summary | tee coverage-summary.txt
node scripts/check_coverage.mjs coverage-summary.txt --min=60
node scripts/check_bench.mjs bench-wasm.txt --summary=bench-wasm.md
```

## 3. MLP 784-128-10 收敛数据

模型 `Linear(784,128) → ReLU → Linear(128,10)`，交叉熵损失，SGD（`lr=0.05`，`momentum=0.9`），
数据为 10 类可分离合成集（类原型 ×0.2 + 单位噪声，样本数 64，固定种子 21）。

| 步数 | 损失 |
| --- | --- |
| 0 | 2.2899 |
| 5 | 1.13 |
| 10 | 0.1194 |
| 15 | 0.00504 |
| 30 | 2.4e-05 |

初始损失接近 `ln(10) = 2.303`（十类均匀猜测），随后单调下降，符合收敛定义。
测试侧使用 `steps=20, batch=32, lr=0.05`（约 1 s），断言 `final < initial × 0.5` 且 `final < 1.5`，
避免训练时长随 CI 目标数放大。

## 4. 跨后端一致性

`ir/exec_plan_wbtest.mbt` 的 `cpu-ref and wasm agree exactly on the same graph` 构造一张全部落在
wasm 子集内的图（`MatMul → Relu → Add → Neg → Reshape`），分别用 `[cpu-ref]`、`[wasm]`、`[wasm, cpu-ref]`
规划并执行：

- 单后端计划均只有 1 段、边界搬运为 0；
- 三种规划的输出形状一致、数据**逐位相同**（最大绝对差为 0，不是"落在容差内"）。

补充证据：`examples/graph_wbtest.mbt` 让同一 MLP 图在 3 段混排计划下执行，与 eager 结果差 < 1e-12。

### 4.1 eager 训练与图上服务的等价性

`examples/export_wbtest.mbt` 覆盖首期验收里「训练产物可交付」这一条：`Linear(4→8)→ReLU→Linear(8→2)`
用 Adam 训练 60 步后，参数按 IR 的 `[in, out]` 布局导出为 `mtorch-model/1` 文档，重新装载再
`forward`，与训练时模块自身的输出**逐位相同**（最大绝对差为 0）。

同一测试再用 5 步与 40 步两组训练各导出一次，两次都逐位一致而权重不同，用以排除
「包读的是缓存而不是当次参数」这一情形。

### 4.2 含被排除算子的混排计划

上面那张图全在 wasm 子集内，因此「切段」这一步没有被真正检验。`examples/parity.mbt`
用一张含 `conv2d`、`max_pool2d` 的小 CNN（`conv → relu → max_pool → reshape → linear → softmax`）
把两件事同时钉住：

- `plan(g, [wasm])` 必须抛 `BackendUnsupported`——排除表不是装饰；
- `[wasm, cpu-ref]` 的混排计划确实切段（实测 6 段、5 次边界搬运，DP 逐节点权衡切换代价），
  其输出与 `[cpu-ref]` 单后端运行**逐位相同**（最大绝对差 0），两个随机种子各跑一遍。

`cmd/main` 的 `cnn backend parity` 演示把它打印出来：每节点后端序列、段数、边界搬运数、
输出形状与最大绝对差。
## 5. 发布

`moon.mod` 已具备发布元数据：`name`、`version`、`readme`、`repository`、`license`、`keywords`、
`description`、`preferred_target="wasm"`。

**已发布：`walkzzz/torch@0.1.180`**（由 CI 发布，registry `latest_version` 逐版推进、
`build_status = success`、`license = Apache-2.0`；每次 `git push --tags` 都会确认一次）。

版本演进：`0.1.0` 为首版，因打包内含与项目无关的图片素材而由 `0.1.1` 取代；`0.1.2` 是首个走完
自动化发布链路的版本；此后逐版递增，`0.1.100` 起补齐回归驱动（见 `CHANGELOG.md`）。

```bash
moon add walkzzz/torch@0.1.180   # 消费者侧
```

发布流程与复核：

```bash
moon publish --dry-run         # 打包 → 在解包目录重跑 moon check → 服务端校验（202 Accepted）
moon publish                   # 正式发布（CI 里由 release.yml 的 publish 作业代劳）
```

消费者侧验证（独立空模块 `verify/consumer`，仅依赖 registry）：`moon add walkzzz/torch@0.1.2`
下载成功，解包目录含 `LICENSE`（首字节即 `Apache License` 标题）、`NOTICE`、各分层包源码，
无二进制素材；`matmul` + `sum` 求 `x^T·J + J·x`，`x=[[1,2],[3,4]]` 得到梯度 `[7, 11, 9, 13]`
（解析值一致），`@nn.Linear::new(4, 3)` 前向输出形状 `[2, 3]`。

Git tag `v0.1.2` 触发的 `release.yml` 三个作业全部成功（run 53165313207）：`verify` 校验
tag 与 `moon.mod` 版本一致并跑完整测试，`release` 产出
[v0.1.2 发布页](https://github.com/walkzzz/torch.mbt/releases/tag/v0.1.2)（附件为 wasm / native
基准与内存快照），`publish` 用仓库 secret `MOONCAKES_CREDENTIALS` 在 runner 上完成 `moon publish`。
registry 侧时间戳与服务端构建状态可复核：`curl -s https://mooncakes.io/api/v0/modules/walkzzz/torch`。

## 6. 开源许可证合规

| 检查点 | 结论 |
| --- | --- |
| `LICENSE` 完整性 | Apache License 2.0 官方全文（含 §1–§9 与 APPENDIX），未被裁剪 |
| `moon.mod` 声明 | `license = "Apache-2.0"`，与 `LICENSE`、`README.mbt.md`、`NOTICE` 一致 |
| 版权归属 | `NOTICE` 与 README「许可证」节均写明 `Copyright 2026 walkzzz` |
| 第三方代码 | 无 vendor、无拷贝代码；`sysinfo/procstat.c` 为自写 OS API 桩 |
| 依赖许可证 | 仅 MoonBit 标准库 `moonbitlang/core`（Apache-2.0），无其他模块依赖 |
| 素材与数据 | 仓库不包含第三方数据集、图片或字体 |
| 商标使用 | `PyTorch` 仅作 API 风格参照提及，不含其代码 |
| 发布包内容 | 仅源码、文档、`LICENSE`、`NOTICE`、`moon.mod`；无构建产物、无无关图片 |

## 7. CI/CD 门禁与实测结果

流水线定义见 `.github/workflows/ci.yml` 与 `.github/workflows/release.yml`，判据与本地等价命令见 `docs/ci.md`。

| 门 | 判据 | 本地实测 |
| --- | --- | --- |
| 格式化 | `moon fmt --check` | exit 0，无输出 |
| 编译 | `moon check --deny-warn --target {native,wasm,wasm-gc,js}` | 零警告 |
| 公开 API | `moon info && git diff --exit-code -- '*.mbti'` | 无漂移（0 个文件变更） |
| 发布元数据 | `node scripts/check_release_ready.mjs` | `ok=true`，`strayMedia=0` |
| 测试 | `moon test --target all [--release]` | 1436/1436 × 4 目标 × debug/release |
| 覆盖率 | `moon coverage report -f summary` + `scripts/check_coverage.mjs --min=60 --min-lib=80` | 全仓 7369/8830 = 83.45%；**仅库包 7309/7389 = 98.92%**（`cmd/` 四个可执行程序合计 1441 行不参与，见下） |

覆盖率两个口径并列，是因为分母里有一块不能记在单元测试账上：`cmd/bench`（395 行）、
`cmd/main`（860 行）、`cmd/memcheck`（93 行）、`cmd/convbench`（93 行）是四个独立可执行程序，CI 用 `moon run` 端到端
跑它们（demo 全量走一遍、native 内存探针），但 `moon run --enable-coverage` **不产出覆盖率
数据**——实测直接报 `no coverage runtime data; run moon test --enable-coverage first`，
所以这几百行在测试口径下恒为 0。把它们算进分母，等于用一个「测试不负责的代码」去拉低
「测试负责的代码」的成绩：剔除后是 7103/7254 = **97.92%**。

因此门槛也分两级：全仓 `--min=60` 防退化（谁删测试都得过这一关），仅库包 `--min-lib=80`
才是对被测代码的要求。两个数字由同一次 `check_coverage.mjs` 输出，库包口径由全仓总数减去
`cmd/` 合计得到，两者之和恒等于全仓，不会出现「加起来不等于总数」的账。
| 基准结构 | `node scripts/check_bench.mjs bench-{wasm,native}.txt` | 各 31 项度量，`failed=[]` |
| 内存探针 | `moon run --target native cmd/memcheck` | exit 0 |
| 发布一致性 | `node scripts/check_release_ready.mjs --tag v0.1.180` | `ok=true`；`--tag v0.1.1` 因标签与版本不符如期失败 |

基准不断言耗时绝对值：GitHub runner 抖动可达数倍，耗时只入 step summary 与 artifact 供人对比；
结构门只保证度量没丢、没标 `failed`、关键场景（matmul / MLP 训练步 / conv2d / softmax / IR execute）仍在。

远端实测：commit `eb8ac03` 的 CI（run 53161735625）9/9 作业成功——quality、coverage、bench，
以及 ubuntu / macOS / Windows 的 debug 与 release 矩阵全部绿色（该 run 由手动触发，故含 macOS 两条）。

`push` 到 `main` 的 run 是 7 个作业：ubuntu 与 Windows 的 debug/release 各两条，加 quality、
coverage、bench。macOS 只在 PR 与手动触发时进矩阵——`macos-latest` 是这里最稀缺的 runner，
一串 `main` 推送会把前一个 run 挤成 `cancelled` 而不是结论。所以"三 OS"的完整证据由 PR/手动
触发提供，`push` 提供的是两 OS 的快速结论。实际样本：`v0.1.141` 的 CI（run `50192919842`）
7/7 成功，`v0.1.140` 在同一批次上因 `pkg.generated.mbti` 版本漂移失败，已在 `v0.1.141` 修正
并前移到本地门禁（`check_release_ready.mjs` 的 `mbtiVersion` 字段）；最近一次是 `v0.1.153`
（CI run `50244536362`、Release run `50244557924`，注册表 `0.1.153` 构建成功）。

发布链路：`bump_version.mjs` 改版本 → 提交 → 打 `v*` tag → `release.yml` 校验 tag 与 `moon.mod` 一致、
跑完整测试、生成 GitHub Release（附 wasm/native 基准与内存快照）、按需 `moon publish`
（未配置 `MOONCAKES_CREDENTIALS` 时只打 notice；409 视为幂等成功）。

## 8. 申报范围的机器核验

申报书点名的十一项（Tensor 五项字段、25 个 MVP 算子、反向自动微分、nn 七个模块、三个优化器、
CPU reference 与 WASM 推理、MLP 784-128-10 与小 CNN 示例、跨后端一致性、三 OS CI、README 与使用
文档、mooncakes 发布）由 `scripts/check_scope.mjs` 逐条核对，不靠人工翻页：

| 核验项 | 证据来源 |
|---|---|
| Tensor 抽象 | `tensor/pkg.generated.mbti` 里 `shape` / `dtype` / `strides` / `device` / `requires_grad` 五个字段行 |
| 25 个 MVP 算子 | `ops/pkg.generated.mbti` 的导出函数集合（该包共 61 个导出函数，25 个点名者全部在内） |
| 反向自动微分 | `tensor` 快照的 `backward` / `zero_grads`、`core` 快照的 `no_grad`、`gradcheck` 的 `check` / `assert_ok` / `check_vjp` |
| nn 模块 | `nn/pkg.generated.mbti` 的类型集合 + `Softmax` |
| 优化器 | `optim/pkg.generated.mbti` 的 `SGD`、`Adam` 类型与 `adamw` 函数 |
| CPU reference 与 WASM | `ops/math_kernel.mbt`、`ir/backend.mbt`、`ir/wasm_subset_wbtest.mbt` |
| 示例 | `examples/mlp.mbt` 的 `train_mlp_mnist`（`in_features = 784`、128 隐层）、`examples/cnn.mbt` 的 `cnn_logits` |
| 跨后端一致性 | `examples/parity.mbt`、`train/regress_parity_wbtest.mbt` |
| 三 OS CI | `.github/workflows/ci.yml` 中三个 runner 标签与 debug/release 双矩阵 |
| 文档 | `README.mbt.md` 的安装命令 + `docs/usage.md`、`docs/architecture.md`、`docs/acceptance.md` |
| 发布 | `moon.mod` 的 `license` 与 `name`、`LICENSE` 首字节、`NOTICE`、`pkg.generated.mbti` 的 `VERSION`（`--online` 时联网核对注册表） |

该脚本已进 `quality` 作业，`--self-test` 先自检解析器（泛型函数名、类型行、算子表长度），再跑
实际核验；任一条件不成立即 `ok:false` 并使 CI 失败。后续开发排期见 [docs/roadmap.md](roadmap.md)。

## 9. 切片等价边界：哪些层在梯度累积下不等价

梯度累积（`train_epoch_mse_accum` 的 `micro_batch`）只有在「逐行独立」的层上与整批是同一串算术。
把一批切成若干片分别前向、再累加梯度，对以下三类层会得到不同结果，幅度如下（实测，0.1.153）：

| 层 | 切片 vs 整批 | 实测幅度 | 原因 |
|---|---|---|---|
| `Linear` / `ReLU` / 逐元素算子 | 逐位相同 | `0.0` | 每行是同一组权重上的同序点积，与批里还有什么无关 |
| `BatchNorm2d`（训练态） | 不等价 | 最大绝对差 `0.758`（本测试数据） | 归一化统计量取自「当前这片」，`[0,1]` 的均值方差与 `[0..15]` 不同；差值方向系统性偏移，非噪声 |
| `Dropout`（训练态） | 不等价 | 元素差恒为 `0` 或 `2.0`（`p=0.5`） | 掩码按元素从随机流取值，切片改变了取用顺序，掩码与整批不对齐 |
| `BatchNorm2d` / `Dropout`（推理态） | 逐位相同 | `0.0` | 推理用滑动统计量、Dropout 为恒等映射 |

因此：`Linear` 堆叠（MLP、CNN 的卷积/池化链）用累积是安全的，可把 `micro_batch` 当作显存开关；
含训练态 `BatchNorm2d` 或 `Dropout` 的模型，累积与整批给出的是**不同的优化问题采样**，不能互相替代
或作为「复现」依据。`Dropout` 的随机流是每层一条 `chacha8` 定流，因此同一切分在同一次会话内可复现，
但换切分即换掩码。

证据：`train/slice_equivalence_sprint5_wbtest.mbt`（5 条，四目标全绿）。

## 10. 调度组合的逐项核对表

学习率调度是纯函数 `epoch -> rate`，因此「曲线看起来对」不算证据，逐项数字才算。下表是
`optim/schedule_combos_sprint6_wbtest.mbt`（5 条，四目标全绿）实际断言的数（实测，0.1.154）：

| 调度 | 输入 | 断言 | 校验点 |
|---|---|---|---|
| `StepLR` | `base=0.4, step_size=10, gamma=0.5` | `0.4 / 0.2 / 0.1 / 0.05` 四段 | 边界 `lr(10) == lr(9) / 2`（精确半），段内恒定 |
| `WarmupCosineLR` | `base=0.3, warmup=5, t_max=40` | 爬升 `0.06 / 0.12 / 0.18 / 0.24 / 0.3` | 交接 `lr(5) == lr(4)`，无跳变 |
| `WarmupCosineLR` | 同上 | 半程落在 `22.5` | 22 高于 `0.15`、23 低于；epoch 20 对齐闭式 `0.3*(1+cos(3π/7))/2`（`1e-15`） |
| `WarmupCosineLR` | 同上 | `lr(40) == lr(60) == 0.0` | 峰后单调不增，`t_max` 起精确落底 |
| warmup × `StepLR` | `warmup=5` 乘在 `0.4` 上 | `0.08/0.16/0.24/0.32/0.4`，之后 `0.2/0.1/0.05` | 只缩放台阶，不动边界（`at(10) == at(9) / 2`） |
| `ReduceLROnPlateau` | `base=1.0, factor=0.5, patience=1`，40 个恒定 metric | `reductions=19`，`rates[39] = 0.5^19 = 1.9073486328125e-6` | 每次变化必为「持平或恰好一半」；metric 每轮改善时 `reductions=0` |
| warmup + plateau 组合顺序 | warmup 的 `0.36` × plateau 的 `0.5` | 乘积 `0.18` vs 替换 `0.36` | 差整 2 倍，且只在 warmup 窗口内可见 |

最后一行是这一节的结论：**组合是乘积，不是替换**。若实现让 warmup 覆盖 plateau 的衰减，短程 smoke
测试仍会通过（warmup 结束后两者重合），只有把窗口内的中间值逐项写死才能暴露它。

## 11. 模型包端到端：卷积与池化

`Linear` 的端到端已经在 `examples/export.mbt` 里钉死（导出时转置、重载后预测差 `0`）。卷积网多出两个
「能加载、能跑、形状也对，但答案是错」的位置（实测，0.1.155）：

| 位置 | 易错点 | 本项目的做法 | 证据 |
|---|---|---|---|
| 卷积核 | 以为要像 `Linear` 一样转置 | `nn.Conv2d` 存 `[out, in, k, k]`，与 `ops.conv2d` 同序，**不转置**；`Linear` 仍要转置 | `examples/conv_bundle.mbt` |
| 池化算子 | 两份文档共用一种池化，形状相同看不出来 | 每个文档自带 `OpKind`（`max_pool2d` / `avg_pool2d` 各一份），各自与 eager 对齐 | 同上 |
| 展平顺序 | `reshape` 的目标与池化输出顺序不一致 | 图里 `Reshape` 显式声明 `[1, 18]`，导出侧用同一个 `flatten_from(1)` | 同上 |

实测：`conv2d(1→2, k3, p1) → relu → max_pool2d(2) → reshape(18) → linear(18→3)`，训练 40 步后导出，
重载文档对 3 组探针输入的 logits 与 eager 模型差 `0.0`（max 与 avg 两条路径都是）。同一测试另测
两种池化在同一权重下的 logits 差异 `> 0`，因此「同时与两者相符」有实际区分力。

## 12. 模型包推理基准：同一模型、同一输入、两个目标

`cmd/convbench` 把 S7 的模型包放到计时器下：同一份卷积网、同一个 `1x1x6x6` 输入，分别测三条路径
（实测，0.1.156，Windows x86_64 单线程，每轮 20 次、取 5 轮最小值）：

| 路径 | native | wasm | wasm/native |
|---|---|---|---|
| eager 模块前向（权重带 `requires_grad`） | `0.0221` | `0.0342` | `1.55` |
| 手写同序算子链（服务端权重，无 tape） | `0.0173` | `0.0306` | `1.77` |
| bundle 前向（重载文档 + 解释执行） | `0.0120` | `0.0273` | `2.28` |

单位 ms/iter。相对的 `bundle/eager` 为 `0.54x`（native）/ `0.80x`（wasm），`bundle/plain` 为
`0.69x` / `0.89x`：**服务端路径没有比训练态调用更贵**，重载后的权重不带梯度历史，解释器也不必为
每个中间张量维护 tape。这个规模（75 个元素）下耗时的主体是分配而非算术，所以本表只用于同机 A/B；
`scripts/check_convbench.mjs` 只校验三条路径都出现、比率是有限正数，不设耗时阈值。

## 13. 快速开始的可执行性

「三行跑通一次前向」如果只写在 README 里，它会随接口变化悄悄失效——读者复制后报错，而仓库里的
测试全绿。这里的做法是让文档示例本身就是被测代码（实测，0.1.157）：

| 环节 | 做法 | 证据 |
|---|---|---|
| 示例源码 | `examples/minimal.mbt` 用 `// BEGIN/END quickstart` 标记包住三行前向 | 该文件被 `moon test` 编译 |
| 示例正确性 | 断言形状 `[1, 3]`、与手算 `matmul + bias` 差 `< 1e-6`、列值不全相等、两次调用逐位相同 | `examples/minimal_wbtest.mbt` |
| 文档一致性 | `scripts/check_quickstart.mjs` 归一化比较 README 码块与标记区间，要求有效行 ≤ 5 | CI `quality` 的 `Quickstart drift` 步骤 |

归一化只做三件事：去行尾空白、去空行、去掉 `//` 开头的注释行。任何一侧改了语句都会失败，因此
README 的示例不存在「看起来对」的中间状态。

## 14. 使用边界页的机器核对

实现里存在大量「只在特定输入下才成立」的结论：dtype 精度、空张量归约、切片等价、部署转置、
WASM 算子子集。它们此前散落在 `docs/acceptance.md`、`docs/benchmarks.md` 与十几个测试文件里，
读者要把结论和证据对上是额外工作。0.1.158 起集中为一页 `docs/limits.md`，并由
`scripts/check_limits.mjs` 机器核对（实测：15 条证据路径全部存在）：

| 核对项 | 失败条件 |
|---|---|
| 证据路径 | 页内任一 `*.mbt` / `*.mjs` / `docs/*.md` 路径不存在 |
| 文档可达 | `README.mbt.md` 未链接 `docs/limits.md` |
| 结构完整 | 页内缺少「明确不做」一节，或证据条目少于 10 条 |

脚本先跑 `--self-test` 自检提取器：如果正则写坏、一条路径都提不出来，会直接失败而不是「全部通过」。

## 15. 优化器的可变分支：七条判据

`optim/sgd.mbt` 的可选参数不是装饰：动量、Nesterov、权重衰减豁免、逐参数学习率、
逐参数梯度裁剪与按值裁剪各自改变更新结果。0.1.159 把这六条路径连同参数校验放进出错
代价最低的位置——测试里（`optim/sgd_branches_sprint11_wbtest.mbt`，7 条，全部
assert 方程而非「不 panic」）：

| 路径 | 判据（显式数值） |
|---|---|
| 三种更新 | 同一梯度下 plain `0.8` / momentum `0.62` / nesterov `0.675`，两两不等 |
| Nesterov 首步 | 首步速度为零，故与 momentum 同为 `0.85`；第二步起分离 |
| 权重衰减豁免 | `exempt_rank=1` 时 2 秩权重从 `1.0→0.95`，1 秩偏置保持 `1.0` |
| 逐参数学习率 | `lr_scale=[1.0, 0.5]` 得 `0.8/0.9`；`set_learning_rate(0.4)` 后同比例得 `0.4/0.7` |
| 逐参数范数裁剪 | 各自按自身范数裁剪到上限，小梯度不受大梯度牵连 |
| 按值裁剪 | 两端截断、中间不动（`2/-2/1`） |
| 参数校验 | 三条错误文案逐字比对：`lr>0`、`momentum∈[0,1)`、Nesterov 需动量 |

要点是「不变式用等式钉住」：`0.8` 与 `0.62` 的区别只能来自动量项，无法由容差或
偶然的初始化解释。覆盖上 `optim/sgd.mbt` 由 62/77 提升到 70/77 行。

## 16. 计划审计：让「计划与图不符」变成可打印的句子

`execute_with_plan` 用同一个解释器执行任何计划，这是它能用来比较调度的原因，也意味着
一份过期或手写的计划会**静默跑在从未声明支持它的后端上**。`ExecPlan::audit` 是唯一的
拦截点，因此它认识的每一种不一致都要有测试真的把它造出来（`ir/audit_drift_sprint12_wbtest.mbt`，
6 条，逐字比较错误文案而非 `contains`——只判「有点问题」的断言会把措辞退化放过去）：

| 不一致 | 计划的样子 | 报出的句子 |
|---|---|---|
| 条目数不符 | 2 节点图只给 1 条分配 | `plan assigns 1 nodes, graph has 2` |
| 分配无节点号 | 2 条分配只有 1 个 id | `plan has 1 node ids for 2 assignments` |
| 指向非节点 | 指到输入 0、指到 99 | `assignment #0 points at value 0, which is not a node` |
| 段内错序 | 段里写节点 2，位置 0 应为 1 | `segment node 2 does not match assignment position 0` |
| 段覆盖不足 | 两个节点只有一个段项 | `segments cover 1 nodes, assignment has 2` |
| 声称不支持的算子 | 把 `argmax` 强行派给 `wasm` | `node 1 (argmax) is assigned to "wasm", which does not support it` |

最后一条另配一个反证：同一张图交给 `plan` 自动分配时 `is_executable` 为真，因此上面的
句子说的是**这次分配**，不是「这个算子不能用」。空段列表只触发覆盖检查而不触发边界拷贝
检查，这一条也被单独钉住，避免空计划被误判为两处都错。

## 17. `topk` 的边界：并列、满 k、非连续输入与不可达守卫

`topk` 是解码循环里唯一同时涉及「顺序」与「索引」的算子，所以它的边界单独量化
（`ops/topk_edges_sprint13_wbtest.mbt`，5 条）：

| 输入 | 断言 |
|---|---|
| rank-0 张量 | 拒绝并给文案 `topk needs at least one axis` |
| 并列 `[3,1,3,2]`，k=2 | 最大 `[3,3]` 索引 `[0,2]`；最小 `[1,2]` 索引 `[1,3]`——并列时低索引在前 |
| 全等 `[2,2,2]`，k=2 | 两个方向都 `[0,1]`，值无从区分时索引仍确定 |
| k = 行长 | 整行有序返回：`[5,3,1]` 索引 `[1,2,0]`；反向 `[1,3,5]` 索引 `[0,2,1]` |
| `permute([1,0])` 后取每行最大 | 值 `[4,5,3]`、索引 `[1,0,0]`；反向传播落在原张量 `3/1/2` 三个位置 |

顺带把两条**结构性不可达**守卫写进 `docs/limits.md`：`k` 的范围检查在空行检查之前，
所以 `[2,0]` 上任何 `k` 都先被拒（`k=1 out of range for size 0`）；而前导轴为 0 时
`outer = numel / last` 恒为 0，`size == 0` 的坐标分支永远不执行。这两句解释了
`ops/topk.mbt` 剩余 5 行未覆盖的去向——不是没测，是走不到。

## 18. 归一化的两条路径：训练统计与运行统计

`BatchNorm2d` 的训练态与推理态回答不同的问题，区别正是 running buffers。0.1.162 把
两侧都钉成等式（`nn/norm_eval_sprint14_wbtest.mbt`，7 条）：

| 断言 | 数值 |
|---|---|
| 推理态只看 buffers | `rm=1`、`rv=4`、`eps=0` 时 `[3,5] → [1,2]`；同一输入走批统计（均值 4、方差 1）得 `[-1,1]` |
| 训练态折叠批统计 | `momentum=0.5`、批 `[2,6]`（均值 4、方差 4）后 `rm=2`、`rv=2.5`；再来一批 `rm=3`、`rv=3.25` |
| 推理可重复 | 同一输入两次推理逐位相同；默认 buffers 下首轮即恒等 |
| buffers 是唯一输入 | `momentum=1.0` 训练一批后推理输出变为 `(x-2)/sqrt(2/3)` |
| 零方差通道 | `rv=0` 时 `0/sqrt(eps) = 0`，不是 `NaN`——`eps` 的作用就在这里 |
| LayerNorm 散布不变 | `eps=0` 时 `[1,3]` 归一化后均值 `0`、方差 `1` |
| LayerNorm 常值行 | `[0.5,0.5]` 归零，只剩 `beta`（此处为 `0`） |
| 用户路径 | `Sequential` 的 `set_training` 能把开关传到 `BatchNorm2d`，来回切换结果随之切换 |

`nn/norm.mbt` 行覆盖随之从 46/52 升到 50/52。

## 19. 后端声明作为算术：33/40、5 条理由、三种成本

「wasm 支持 33 个算子、为 7 个写明理由」这句话此前只存在于文档里，现在由测试给出
算术证据（`ir/backend_contract_sprint15_wbtest.mbt`，5 条）：

| 断言 | 结果 |
|---|---|
| 词汇表大小 | 40 |
| wasm 声明 | 33 |
| 排除项名单 | `argmax` / `conv2d` / `max_pool2d` / `batch_norm` / `cross_entropy` / `avg_pool2d` / `einsum` |
| 理由条数 | 7 个算子 5 条理由——三个窗口算子共用一条，因为缺的是同一个 kernel |
| 理由质量 | 每条长于 20 字符，且分别提到 `SIMD`、`kernel`、`batch axis`、`contraction` |
| 成本：元数据 | `reshape` / `transpose` / `permute` 在两个后端都是 `0` |
| 成本：逐元素 | `[8,8]` 上 `relu` 为 cpu `64`、wasm `32` |
| 成本：重计算 | 同形状 `matmul` 为 cpu `256`、wasm `384`——wasm 唯一更贵的地方 |
| 参考后端 | 51 个算子全部声明支持，名字为 `cpu-ref` |
| 降级程序 | 首行 `# lowered for <backend>: 2 nodes`，随后按图序一行一节点 |

成本表里 `matmul` 的 `384 > 256` 是有意的：它解释了为什么调度器会把重计算节点留在
`cpu-ref`，而不只是「wasm 更慢」这种笼统说法。`ir/backend.mbt` 行覆盖随之从 32/42 到满覆盖。

## 20. 错误信息速查的可核对性

使用者遇到的是文案，不是栈帧：`InvalidArgument: matmul expects two rank-2 inputs` 之后，
他能做的就是拿这句话去搜。0.1.164 新增 `docs/errors.md`（15 条消息 → 条件 → 处理 → 实现
位置），并把「文档里的消息仍能在源码里逐字找到」做成门禁（`scripts/check_errors.mjs`，
`errors-gate@1`）：

| 核对项 | 失败条件 |
|---|---|
| 消息仍在源码 | 文档某行的消息在对应 `*.mbt` 里找不到（消息被改写而文档没跟） |
| 实现位置存在 | 右列路径不存在（文件被移动或改名） |
| 覆盖面 | 解析到的消息少于 12 条 |
| 文档可达 | `README.mbt.md` 未链接该页，或缺「排查顺序」一节 |

脚本先跑 `--self-test`：用一段最小样例验证行解析器能取出「消息 + 路径」，否则正则写坏会
表现为「一条都没解析到」而不是「全部通过」。CI `quality` 作业新增 `Error catalogue` 步骤。

这道门禁现在是**双向**的（`errors-gate@2`，见 `## [Unreleased]`）：正向仍是「文档里的消息必须还在源码里」，
反向是「本次改动新增的 `raise` 消息必须写进速查」。反向用 `git diff --unified=0` 取
`*.mbt` 的新增行，只认新增、不追存量——速查是「最常见文案」的精选（162 条里收 20 条），
要求全量收录会退化成抄写，反而没人维护。因此 CI 的 `quality` 作业改成 `fetch-depth: 0`：
浅克隆没有 `origin/main`，反向半程就没法比。基线依次尝试 `--since`、`ERRORS_GATE_BASE`、
`origin/$GITHUB_BASE_REF`、`origin/main`、`main`、`HEAD`，**全部不可用时直接报错**而不是
静默跳过——「跳过了」比「没做过」更难发现。短于 12 字符的前缀不参与判定（插值消息只能
比对静态前缀，太短的碎片几乎必然命中）。

| 反向核对项 | 失败条件 |
|---|---|
| 新消息进文档 | 新增行里的 `raise "…"` 消息在 `docs/errors.md` 里找不到静态前缀 |
| 内外部写法都认 | 包外 `raise @core.X(` 与 `core/` 内部的 `raise X(` 同等对待（负例曾因只认前者而漏检） |
| 删除不误判 | 只读 `+` 行；被删消息（`-` 行）不要求仍在文档里 |
| 非错误字符串免疫 | 普通字符串字面量不触发，除非紧跟在 `raise` 之后 |

## 21. 形状推断的拒绝集合：每句文案一条断言

`OpKind::infer_shape` 是能最早发现坏图的地方，也是最容易「错得很安静」的地方——放行一个
形状，kernel 就会按错误的元素数拷数据。0.1.165 把它认识的每一种拒绝都写成句子
（`ir/shape_reject_sprint17_wbtest.mbt`，7 条，逐字比较 `e.to_str()`，前缀一并断言）：

| 算子 | 拒绝 | 文案 |
|---|---|---|
| 任意 | 操作数个数不符 | `op add expects 2 inputs, got 1` |
| `matmul` | 秩不符 | `matmul expects two rank-2 inputs` |
| `matmul` | 收缩维不符 | `matmul contraction 3 != 4` |
| `linear` | 权重非 2 秩 | `linear expects [..., in] and [in, out]` |
| `linear` | 末维与权重行不符 | `linear input feature 2 != weight rows 3` |
| `reshape` | 负目标 | `reshape target must be non-negative` |
| `reshape` | 元素数变化 | `reshape target [2, 2] has 4 elements, input has 6` |
| `conv2d` | 布局 | `conv2d expects NCHW input and OIHW weight` |
| `conv2d` | 通道 | `conv2d channel mismatch: input 2, weight 1` |
| `conv2d` | 步长 | `conv2d stride must be at least 1` |
| `conv2d` | 窗口过大 | `conv2d window larger than padded input` |
| `max_pool2d` / `avg_pool2d` | 布局、窗口过大 | `max_pool2d expects an NCHW input`、`avg_pool2d window larger than input` |
| `permute` / `pad` / `topk` | 参数 | `permute dims must be unique`、`pad amounts must be non-negative`、`topk k=5 outside [1, 3]` |
| `sdpa` | 批大小 / 特征宽 / value 行 | `attention batch sizes differ`、`attention feature widths differ: query 8, key 6, value 8`、`attention value rows 5 must match key rows 4` |

两点值得记录：`Conv2d` / `Linear` / `Sdpa` 的 arity 都是 3，所以「布局错」这类用例必须把
第三个操作数补齐，否则先撞上 arity 检查——测试里把这层顺序显式写出来，避免把 arity 报错
误当成布局报错。`avg_pool2d` 用 `k > side` 提前拒绝，`max_pool2d` 用输出尺寸判断，
两条路径的文案不同，测试分别覆盖。`ir/shape_infer.mbt` 行覆盖 224/252 → 238/252。

## 22. 读取器的语法：一条畸形文档一句拒绝

保存与读回是最容易「错得很安静」的一对：读进来的图如果少了一个字段却被默认值补上，
后面的执行会把「空 attrs」当成「作者本意」。0.1.166 把读取器
（`graph_from_json`，`ir/serialize.mbt`）认识的每一种拒绝都固化成句子
（`ir/serialize_grammar_sprint18_wbtest.mbt`，6 条，逐字比较 `e.to_str()`）:

| 位置 | 畸形 | 文案 |
|---|---|---|
| 文档 | 不是对象 | `graph document must be a json object` |
| 文档 | 无 `format` | `graph document has no format tag` |
| 文档 | 版本不识别 | `graph format mtorch-graph/9 is not supported` |
| 文档 | 缺数组字段 | `graph document has no array field nodes` |
| 文档 | `inputs` 元素不是数组 | `graph inputs must be an array of shapes` |
| 文档 | `inputs` 为空 | `graph document has no inputs` |
| 节点 | 不是对象 | `graph node must be a json object` |
| 节点 | 无 `op` | `graph node has no op name` |
| 节点 | `attrs` / `text` 类型错 | `node attrs must be an array`、`node text must be a string` |
| 节点 | `shape` 缺失或类型错 | `graph node has no shape`、`node shape must be an array` |
| 节点 | `inputs` 缺失或类型错 | `graph node has no inputs`、`node inputs must be an array` |
| 节点 | 索引位出现非整数 | `node shape holds a non-integer`、`node inputs holds a non-integer` |
| 节点 | 数值位出现非数字 | `node attrs holds a non-number` |
| 文档 | 输出索引非数字 | `graph outputs holds a non-number` |
| 文本 | JSON 本身坏了 | `invalid graph json: …`（带解析器原文，只断言前缀） |

三处顺序是契约的一部分，测试按「读者最先撞到哪一句」排列：`format` 先于 `inputs`；
节点对象先于 `op`；`attrs` 先于 `text` 先于 `shape` 先于 `inputs`。空 `inputs`
与缺 `inputs` 是两句不同的话——前者是作者的模型没有输入，后者是字段没写。
`ir/serialize.mbt` 行覆盖 122/166 → 138/166。

## 23. `avg_pool2d`：分母是窗口面积，反向是累加

这个算子此前只被形状推断间接触及，前向算术与反向语义都没有直接断言。两处错了都安静：
分母若取「落在输入内的元素数」，本算子因无填充恰好与窗口面积相等，测试就看不出区别；
反向若用赋值而非累加，重叠窗口只会留下最后一个窗口的贡献。0.1.167 补上直接测试
（`ops/avg_pool_sprint19_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| 几何拒绝 | 秩、`kernel <= 0`、`stride <= 0`、窗口大于输入，四句文案逐字比较 |
| 前向、重叠 | `3x3` 输入、`kernel=2, stride=1` → `[[3, 4], [6, 7]]` |
| 前向、平铺 | 默认 `stride = kernel` → `[[3]]`；`kernel=3` 一次平均 → `5` |
| 反向、重叠 | 对 `sum` 求导，角 `0.25`、边 `0.5`、心 `1.0`（覆盖次数 × `1/4`） |
| 反向、不重叠 | `4x4`、`kernel=2` 每格 `0.25`，每个输入只有一个贡献者 |

反向的数值值得记下：均值窗口把每个出梯的 `1/(k*k)` 分给窗口内每一格，所以「核心是角上
四倍」不是估计而是覆盖次数之比。`out_h <= 0` 那一支不可达（`kernel <= h` 且 `s >= 1`），
已在 `docs/limits.md` 记为不可达守卫。`ops/pool.mbt` 行覆盖 22/26 → 25/26。

## 24. 广播索引与维度解析：逐元素算子的两块基石

每个逐元素算子都先把较短的算子映射到输出位置上，再反过来把梯度送回原槽位；这层是纯
索引算术，错了不抛错，只安静地读邻居。0.1.168 把两块基石写成等式
（`ops/broadcast_sprint20_wbtest.mbt`，5 条）：

| 用例 | 断言 |
|---|---|
| 尾部对齐 | `[2,3] ← [3]` → `[0,1,2,0,1,2]` |
| 单例轴 | `[2,3] ← [1,3]` → `[0,1,2,0,1,2]`；`[2,3] ← [2,1]` → `[0,0,0,1,1,1]` |
| 标量 | `[2,3] ← []` → 全 `0` |
| 混合 | `[2,2,2] ← [2,1,2]` → `[0,1,0,1,2,3,2,3]` |
| 逆运算 | 对 `[2,3]`、`[2,2,2]`、`[5]`、`[2,1,4]` 逐元素验证 `Σ coord*stride == flat` |
| 维度解析 | `-1 → 2`、`-3 → 0`；越界报 `dimension 3 out of range for rank 3`，负数保留原值 `-4` |
| 类型/设备 | `f32` 与 `i32` 相加 → `operands have different dtypes: f32 vs i32`；同 dtype 不同设备 → `operands live on different devices: cpu vs cuda:0` |

`[2,3] ← [2,1]` 的映射是 `[0,0,0,1,1,1]` 而不是 `[0,0,0,3,3,3]`：映射的目标是**被广播
的算子**（只有 2 个元素），不是输出张量。这一点若写反，形状仍然对、数值会错。越界文案
保留调用者写的值（`-4`），而不是规范化后的 `-1`——否则用户按报错去改代码会改错地方。
`ops/util.mbt` 行覆盖 25/28 → 27/28，剩下的零 stride 分支不可达（输出轴长为 0 时循环不
进入），已记入 `docs/limits.md`。

## 25. 广播的反向：读多次，只能记一次

前向的广播容易验：读对短算子的那个元素即可。反向才是坑——被广播的算子只存一份、却被读
了很多次，它的梯度必须是**所有读到它的位置之和**。写成赋值也不会崩：形状对、值是「最优
后一个输出的贡献」，看上去合理。0.1.169 用等式把两件事分开
（`ops/broadcast_grad_sprint21_wbtest.mbt`，5 条）：

| 用例 | 前向 | 反向 |
|---|---|---|
| `add`，`[2,1] + [1,3]` | `[[11,21,31],[12,22,32]]` | `dx = [3,3]`（列数），`dy = [2,2,2]`（行数） |
| 标量 + `[2,3]` | 形状 `[2,3]` | `ds = [6]`，`dm` 全 `1` |
| `mul`，`[2,1] × [1,3]` | `[[1,2,3],[2,4,6]]` | `dx = [6,6]`（`sum(y)`），`dy = [3,3,3]`（`sum(x)`） |
| `div`，`[2,1] ÷ [1,2]` | `[[2,1],[4,2]]` | `dx = 0.75`，`dy = [-3,-0.75]` |
| 两条路径共用叶 | `4` | `dx = 3`（同形快路径 + 广播路径都累加） |

`mul` 这条最能区分实现：若把 `dy` 写成「最后一行贡献」，`[3,3,3]` 会变成 `[2,2,2]`——
形状一样、总数一样，只有逐元素比较才看得出来。最后一条同时确认同形快路径与广播路径对
同一叶子的梯度是相加而不是覆盖。覆盖率不变（该分支已被既有测试走通），增量在断言上。

## 26. 梯度检查器自身：能说「不一致」

`gradcheck` 是其余测试据以宣称导数正确的那件工具，所以它自己的失败方式比成功更重要。
两种失败若不被测到就是静默的：报告无论数值如何都写 `ok = true`；拒绝时给错理由。
0.1.170 用五条断言把「跑过且一致」与「跑过且不一致」分开
（`gradcheck/gate_sprint22_wbtest.mbt`）：

| 用例 | 断言 |
|---|---|
| 数值导数 | `sum(x*x)` 在 `[1,2,3]` 上得 `[2,4,6]`，逐元素误差 `< 1e-3` |
| 一致 | 默认容差下 `ok = true`、`checked = 3`、`max_abs_error <= 1e-2` |
| 不一致 | 容差压到 `1e-9`（低于 f32 差分的噪声底）后 `ok = false`；`assert_ok` 抛 `gradcheck failed: max_abs=…` 且带 `over 3 entries` |
| 三种拒绝 | 空输入、`requires_grad=false`、非标量输出，三句文案逐字比较 |
| `check_vjp` | 余切形状不符报两侧形状；非对称余切 `[0.3,-1.7,2.1]` 通过 |

「把容差压到噪声底以下必须报 `false`」是这里的关键：它证明 `ok` 确实在读数值，而不是
恒真。若只测通过路径，一个把 `ok` 写死的实现会全绿。非对称余切同理——`w = ones` 只能
看到 Jacobian 的行和，交换两个输出坐标的错误反向会漏过。`gradcheck/gradcheck.mbt` 行覆盖
46/68 → 49/68。

## 27. 卷积的填充：边界窗口与其反向

无填充时每个窗口都落在输入内部，累加循环的边界分支一次也不走。有填充时首尾窗口会
探出边界：落在输入外的抽头贡献 0，反向则**不能**给那些位置梯度。0.1.171 用五个
手算用例把两侧都固定下来（`ops/conv_pad_sprint23_wbtest.mbt`）：

| 用例 | 断言 |
|---|---|
| 填充前向 | `2x2` 输入、`2x2` 全 1 核、`padding=1` → `[[1,3,2],[4,10,6],[3,7,4]]` |
| 边界语义 | 角窗只看到 1 个真实元素（`1`），中心窗看到 4 个（`10`） |
| 填充反向 | 输入梯度全 `4`（每格被 4 个窗口覆盖）、核梯度全 `10`（`1+2+3+4`）、输出总和 `40` 与 `4 × 10` 相符 |
| `stride=2` + 填充 | 四个窗口各只压住输入的一个角，输出就是输入本身 `[1,2,3,4]` |
| 填充后的下界 | `2x2` 输入上 `5x5` 核在 `padding=1` 时被拒（需要 `4x4`），`padding=3` 时通过且只有中心窗口有数据 |
| 偏置 | 逐一输出通道检查；`2` 个偏置给 `3` 通道报 `conv2d bias must have one value per output channel`，`[1,2,3]` 得到 `4/5/6` |

`stride=2` 那条值得注意：直觉会说「窗口跨过输入角」，实际每个窗口都只与一个角重叠，
于是输出恰好复现输入。这类结论只有算出来才知道，正是把它写进测试的理由。
`ops/conv.mbt` 行覆盖 66/73 → 67/73。

## 28. einsum 的 spec 是一套小语言

spec 被编码成节点属性的三组标签，读图的人与写图的人必须对同一份编码达成一致。编码与
解码不一致比拒绝更糟：图能跑，但算子与属性各说各话。0.1.172 把文法、拒绝与形状推断
固定下来（`ir/einsum_spec_sprint24_wbtest.mbt`，5 条）：

| 用例 | 断言 |
|---|---|
| 往返 | `ij,jk->ik`、`ab,bc->ac`、`ij,j->i`、`abc,cd->abd` 编码再解码逐字相同；`ij,jk->ik` 的属性长为 9（三组各带长度前缀） |
| 文本拒绝 | 两条箭头、两个逗号位置、非字母标签、缺 `->`、缺操作数，五句文案逐字比较 |
| 属性拒绝 | 组数不足、声明长度超过剩余、组内非字母、尾部多余值 |
| 形状推断 | 秩不符 `2 and 1`、共享标签不一致 `3 vs 4`、操作数内重复标签（对角形式不支持） |
| 输出标签 | 未出现过的标签、重复输出标签 |

`ij,,jk->ik` 与 `ij,jk->i,k` 都被判为逗号位置错误——前者在第二个逗号处、后者在箭头之后，
说明「逗号只能出现一次且必须在箭头前」这条规则是显式的而不是偶然。对角形式
（`ii,i->i`）给出的是「不支持」而不是形状错误，因为它在很多框架里是合法写法，报清楚比
默默算错好。`ir/einsum.mbt` 行覆盖 108/110。

## 29. 训练历史的文档文法：一条畸形一句拒绝

`history_json` 的往返已有测试，但只断言「被拒绝」，没有断言「因为哪一条被拒绝」。读取器
是截断或被手改的曲线与 `best_epoch` 之间的唯一关口：若把「epoch 缺号」当成「补 0」，
`best_epoch` 会指向一行并不是那个 epoch 的记录。0.1.173 把每种畸形固定成句子
（`train/history_json_grammar_sprint25_wbtest.mbt`，5 条）：

| 位置 | 畸形 | 文案 |
|---|---|---|
| 文档 | 非对象 | `history must be a json object` |
| 文档 | 无 `format` | `history has no format tag` |
| 文档 | 标签不符 | `history format mtorch-history/2 is not mtorch-history/1` |
| 文档 | 无 `rows` | `history has no rows array` |
| 行 | 非对象 | `history row 0 is not an object` |
| 行 | 无 `epoch` / 非数值 | `history row 0 has no numeric field epoch` |
| 行 | epoch 与位置不符 | `history row 0 claims epoch 1, expected 0` |
| 行 | 无 `loss` | `history row 0 has no numeric field loss` |
| 行 | `metric` 存在但非数值 | `history row 0 has a non-numeric metric` |
| 文本 | JSON 本身坏了 | `invalid history json: …`（带解析器原文，只断言前缀） |

「`metric` 不存在」与「`metric` 不是数值」必须是两句：前者是「这一轮没有指标」的正常情形，
后者是文档坏了。检查顺序也写死——epoch 在 loss 之前，因为 epoch 决定这一行属于曲线的哪个
位置。写侧另有一条断言：两行里只有一行有 metric 时，文档中 `"metric"` 只出现一次，说明
缺省不是写成 `null` 而是整字段省略。`train/history_json.mbt` 行覆盖 47/55 → 53/55。

## 30. 卷积层的导出路径：拿到的是存储，不是快照

部署一个训练好的层，意味着把核搬进文档；导出器只能调用 `weight()` / `bias_tensor()`，
看不到私有字段。所以这两个取值器必须交出层**正在使用**的张量，而不是副本：若导出器拿到
快照、之后又训练一步，写出的权重就是旧的，而且没有任何报错。0.1.174 把这条固定下来
（`nn/conv_export_sprint26_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| 同一存储 | `weight()` 形状 `[3,2,3,3]`；就地改 `weight().data[0]` 后同一输入的前向**随之改变** |
| 参数表 | `parameters()` 为 `[核, 偏置]`，两项的 `data` 与取值器逐元素相等 |
| 无偏置 | `bias_tensor()` 为 `None`，参数表长度 `1`；`stride()` / `padding()` 与构造参数一致 |
| 走文档 | 核与偏置各自 `serialize()` → `deserialize()` 后形状与数值不变 |

「改核让前向变化」这条是判定「返回的是存储而非副本」的唯一直接证据——形状、数值相等的
断言对副本同样成立。偏置单独走一遍文档，是为了排除只处理大张量的写出路径。
`nn/conv.mbt` 行覆盖 18/21 → 20/21。

## 31. 相等掩码：一条比较算子，两种属性都不能靠类型看见

`equal_mask` 是库里唯一的比较算子，它的用途只有一个——产出 `select` 的 `condition` 操作数，
也就是给注意力分数加因果掩码或填充掩码的标准做法。这个算子此前已导出但**没有任何测试**。
0.1.175 补齐（`ops/equal_mask_sprint27_wbtest.mbt`，5 条）：

| 用例 | 断言 |
|---|---|
| 逐元素 | `[1,2,3]` 对 `[1,2,4]` → `[1,1,0]` |
| 广播 | `[2,3]` 对 `[3]` → 形状 `[2,3]`，值 `[1,1,1,1,0,1]` |
| 常量性 | 两个操作数都 `requires_grad=true` 时掩码仍 `requires_grad=false`、`grad=None`、`dtype` 为 `f32`、`device` 为 `cpu` |
| 驱动 select | 掩码 `[1,0,1]` → 输出 `[1,-1e9,3]`，梯度 `x=[1,0,1]`、`pad=[0,1,0]` |
| 类型拒绝 | `f32` 对 `i32` → `DTypeMismatch: operands have different dtypes: f32 vs i32` |

两条属性都不是类型能表达的：掩码必须像算术算子一样广播（否则逐行掩码无法与逐元素张量比较），
且掩码必须不带梯度（比较不可微，带梯度的掩码会让 backward 去找一个不存在的导数）。
`ops/elementwise.mbt` 行覆盖 85/109 → 95/109。

## 32. 续训：行号与学习率都跟着曲线走，不跟着调用次数走

`fit_accum` 从**被追加的曲线**读学习率索引和行号，而不是自己维护计数器——
这正是「可续训」的含义：交给它两行的曲线，它就写第 2 个 epoch，并向调度器要第 3 个速率。
函数签名看不出这一点（`history?` 与 `schedule?` 都是可选），而一个把计数器重置的驱动
画出来的曲线看着正常，直到有人拿它和不切片的跑法对照。0.1.176 固定这条
（`train/accum_resume_sprint28_wbtest.mbt`，6 条）：

| 用例 | 断言 |
|---|---|
| 续训行号 | 先 1 个 epoch 再把该曲线交回跑 2 个 → 长度 3，`epoch_at` 为 `0/1/2`（不重复、不重置） |
| 调度跟随曲线 | `StepLR(0.1, step_size=1, gamma=0.5)`：跑 2 个 epoch 后优化器持 `0.05`；续训 1 个后持 `0.025`（重置计数器会给 `0.1`） |
| 报告转换 | `to_epoch_report()` 六字段逐一等于原报告；10 样本、批 4 → `batches=3`、`samples=10`、`slices=5`、`epoch` 原样回传 |
| 空 epoch | 0 样本 → `loss/accuracy/grad_norm` 全 `0.0`、`batches=0`、`slices=0`（不除零），MSE 同款有同一守卫 |
| 切片计数 | 批 10 切 4 → `slices=3`（不是 `10/4=2`）；批 10 切 5 → `2`；MSE 同样计数 |
| 负 epoch | `fit_accum epochs=-1` → `InvalidArgument: fit_accum epochs must be non-negative, got -1`；`fit_regression_accum epochs=-2` 同形 |

「切片计数」这条值得单列：朴素写法 `slices = batch_size / micro_batch` 在批 10 切 4 时给 2，
真实尾部是 3——报告的 `slices` 是「实际转发次数」，短尾也算一次真实工作。
`train/accum.mbt` 行覆盖 114/132 → 123/132。

## 33. 算子拼写表是一张表，不是两张

图文档用字符串命名算子，`OpKind::to_str` 与 `OpKind::parse` 是同一份契约的两半：写侧发出的
任何拼写，读侧都必须接受，并且还原成同一个算子。类型系统不连接这两个函数——新增一个变体、
忘了写 `parse` 分支，写侧会继续产出读侧拒收的文档，而这种错误只在文件真的落盘再读回时才暴露。
0.1.177 固定这条（`ir/op_spelling_sprint29_wbtest.mbt`，6 条）：

| 用例 | 断言 |
|---|---|
| 全表往返 | 46 个变体逐一 `to_str` → `parse` → `to_str` 相同；长度断言 51，漏加变体即失败 |
| 非 snake_case 的四条 | `DimMean→reduce_mean`、`DimSum→reduce_sum_dim`、`Sdpa→scaled_dot_product_attention`、`TopKIndex→topk_indices`，另加 `TakeRows→take_rows`、`Sum→reduce_sum`、`ArgMax→argmax` |
| 拼写唯一 | 40×40 两两比较，任两条相同即失败（重名会让文档歧义） |
| 拼写形状 | 只含 `a-z`/`0-9`/`_`，非空，首尾不下划线 |
| 未知拼写 | `warp` → `InvalidArgument: unknown op warp`；空串与 `Reduce_Sum` 同句（大小写敏感） |
| 读侧确实用这张表 | 文档里 `"op":"warp"` → `InvalidArgument: unknown op warp`（不是 `IoError`：文档本身能解析，是内容不成立）；同一文档换成 `relu` 可加载 |

最后一条区分了对错：`IoError` 表示文档文法不成立，`InvalidArgument` 表示文法成立而算子名查不到，
两者指向不同的修复动作。`ir/serialize.mbt` 行覆盖 138/166 → 166/166（该文件已满覆盖）。

## 34. 形状推断怎么拒绝一张图：两种异常，两种修法

形状推断是「这张图到底有没有意义」的判定点，而它跑在加载路径上——所以它的拒绝语句就是读者的
报错，不是内部断言。两类拒绝刻意用两种异常：`InvalidArgument` 是图本身写错了（算子拿到错秩的
操作数、`permute` 列错轴数），任何形状都救不回来；`ShapeMismatch` 是各操作数各自合法但合不到
一起（`concat` 非拼接轴不一致、池化窗口比输入还大）。0.1.178 固定这些句子
（`ir/shape_refusal_sprint30_wbtest.mbt`，6 条）：

| 用例 | 断言 |
|---|---|
| 错秩操作数 | gather 索引秩 1 对数 2 → `gather index rank 1 must equal data rank 2`（秩 3 同形）；take_rows 标量数据 → `needs at least one axis`，索引秩 2 → `expects a rank-1 index tensor, got rank 2`；topk 秩 0 → `topk needs at least one axis` |
| embedding 表 | 权重秩 3 → `embedding weight must be [num_embeddings, dim], got rank 3`；合法 `[10,4]` 对索引 `[5]` → `[5,4]` |
| permute 轴号 | 轴数不符 → `permute expects 3 dims, got 2`；越界 → `permute dim 3 out of range for rank 3`，且**原样回显 `-9`**（不回显归一后的值）；`-1` 合法 → `[2,4,3]` |
| 池化窗口 | kernel 0 → `max/avg_pool2d kernel and stride must be >= 1`；3×3 窗口对 2×2 → `ShapeMismatch: … window larger than input`；4×4 核 2 步 3 → `[1,1,1,1]`（步长大于窗口不算越界） |
| concat 轴宽 | 轴 1 不一致 → `concat axis 1 differs: 3 vs 4`（同时报两个宽度）；秩不等 → `concat requires equal ranks, got 2 and 3`；轴 1 拼接 3+4 → `[2,7]` |
| 节点越界 | `add_node(Add,[0,5],…)` → `IndexOutOfBounds: node input 5 is not yet defined` |

**本轮修掉一处真实不一致**：IR 侧 `MaxPool2d` 原先没有「窗口大于输入」的除法前检查，`(2-3)/3`
向零截断得 `0`，于是 `oh=1`，一张 3×3 窗口覆盖 2×2 输入的图**能通过形状推断**、到执行才失败；
`ops.max_pool2d` 与 IR 的 `AvgPool2d` 都在除法前拦。已在 `ir/shape_infer.mbt` 补同一句
`ShapeMismatch: max_pool2d window larger than input`，`oh<1` 之后那道守卫因此不可达，记入
`docs/limits.md`。`ir/shape_infer.mbt` 行覆盖 238/252 → 248/253。

## 35. stack 比 concat 更严：没有哪个轴能吸收差异

`stack` 沿**新**轴堆叠，因此它不仅要求形状相等，还要求形状**逐维相同**——没有任何一个轴
能吸收差值。这一条派生出四种拒绝，每一种指向不同的修法（`ops/stack_refusal_sprint31_wbtest.mbt`，6 条）：

| 用例 | 断言 |
|---|---|
| 空列表 | `InvalidArgument: stack expects at least one tensor`（不是形状问题） |
| 秩不同 | `[2,3]` 与 `[2,3,1]` → `ShapeMismatch: stack requires equal ranks`（先比秩，再看各维） |
| 维不同 | `[2,3]` 与 `[2,4]` → `stack input 1 has shape [2, 4], expected [2, 3]`；第三个操作数报 `input 2` |
| 类型不同 | f32 与 i32 → `DTypeMismatch: stack requires equal dtypes`；`concat` 同句为 `concat requires equal dtypes` |
| 轴解析 | 秩 2 的张量：`dim=0/1` → `[2,2,3]`；`dim=2`（=结果秩的前一位）与 `dim=-1` → `[2,3,2]`；`dim=3` → `dimension 3 out of range for rank 3`（报的是**结果**秩） |
| 梯度路由 | 堆叠后按行加权再求和，`a.grad=[1,2]`、`c.grad=[3,4]`——每片梯度回各自的源，不是共享标量 |

「维不同」这条的关键在于消息里带两个形状：`input 1 has shape [2, 4], expected [2, 3]` 是一次
可直接定位的差异，而 `stack failed` 等于让调用者手拆图。`ops/index.mbt` 行覆盖 113/117 → 117/117
（该文件已满覆盖）。

## 36. 优化器状态：三级拒绝，三种修法

恢复状态时读到的是**另一个进程**写的文档——可能来自旧版本，也可能被手工改过。判定「它描述的是
不是我这个对象」分三级，且刻意用不同异常（`optim/state_payload_sprint32_wbtest.mbt`，5 条）：

| 级别 | 异常 | 含义 | 本轮覆盖的句子 |
|---|---|---|---|
| 文档不成形 | `IoError` | 字段缺失或类型不对，活对象无从比对 | `optimizer state has no string field kind` / `no numeric field momentum` / `no array field velocity`；`plateau state must be a json object` / `has no format tag` / `plateau format mtorch-plateau/9 is not mtorch-plateau/1` |
| 可读但不成立 | `InvalidArgument` | 文档说得清，但描述了一个不可能的数值 | `optimizer state records -3 steps`（SGD 与 RMSprop 同一句）、`plateau rate 0.5 is outside (0, base]` |
| 计数器为负 | `IoError` | 已在读入时按**数**判定，不是截断后比 | `plateau state records a negative counter`（`-1` 与 `-0.5` 同句） |

后两条是重点：

- **步数**用 `InvalidArgument` 而不是 `IoError`——文件解析成功了，是内容不成立；
- **计数器**必须在 `to_int()` **之前**判负：`-0.5` 截断成 `0` 会被静默接受，一个「已看 0 个 epoch」
  的调度器接着训练，曲线看起来毫无异常。
- `plateau rate` 的上界是 `base`：调度器自己只会降速率，读到高于基准的速率说明文档不是它写的。

`optim/state.mbt` 行覆盖 205/210 → 210/210（满覆盖）；`optim/plateau_state.mbt` 71/72。

## 37. 续训文档：先读元数据，再动权重

续训文档把参数检查点、优化器状态与调度位置装进同一个 payload。`load` 的签名看不出两件事，
本轮把它们分开验证（`train/training_doc_sprint33_wbtest.mbt`，6 条）：

| 用例 | 断言 |
|---|---|
| 文档形态 | `[]` → `training state must be a json object`；`{}` → `has no format tag`；`mtorch-training/9` → `format … is not mtorch-training/1` |
| 字段缺失 | 无 `tensors` → `has no tensor list`；无 `step` → `has no numeric field step`（`"4"` 字符串同句）；无 `optimizer` → `has no string field optimizer` |
| 不可能的计数 | `-3` 步 → `InvalidArgument: training state records -3 steps`；`-2` 轮 → `records -2 epochs`；`lr=0` → `records lr=0`；合法文档读回 `7 / 3 / 0.02` |
| 写入侧 | `epoch=-1` → `training epoch must not be negative`（先于序列化，权重未被触碰）；`epoch=0` 是合法首存 |
| 嵌套是真的 | `peek(...).optimizer_state()` 直接喂给一个**新建**的 `SGD::load_state_json()`，`steps` 恢复为 `1`——内层就是优化器自己的 `mtorch-optimizer/1` 文档，不是再包一层 |
| 可选段 | 无线条 / 无调度段分别给 `has no history section` / `has no plateau section`（不是返回空对象）；两段同时写入后 `load_history` 读回 `0.7/0.5`、`0.4/0.8`，`load_plateau` 写进调用者持有的那个对象 |

两条设计要点：

- **`peek` 不建模型**。回答「这是第几步、当时学习率多少」不该需要 `Dropout` 种子与设备放置；
  更要紧的是，若等到 `load` 才检查负数，权重已经被覆盖，错误发生在写入之后。
- **可选段缺失是错误而非默认值**。调用者既然要求恢复调度，就是想让这个对象继续驱动后续
  epoch；悄悄跳过会让它按手里的旧速率接着跑，而日志看起来毫无异常。

`train/training_state.mbt` 行覆盖 108/121 → 118/121，剩余三行是写入侧的嵌入守卫
（`save` 的两条 `cannot embed …`、`_checkpoint_of` 的缺列表分支）。这三处已在 0.1.288
随「直接嵌入 JSON 值」的改动一起消除，不再是需要登记的不可达分支

## 38. 模块级梯度检查：失败要说清是哪个张量

算子级检查验证每个导数本身，看不到**接线**：层序颠倒、权重用错转置、某个参数根本没进损失。这三类错误
每个算子的 backward 都正确、模块的梯度却错，症状是「收敛慢」，看起来像超参数问题。`check_module`
因此扰动模块的每个参数、用模块自己的 `forward` 重算损失，再与 `backward` 累积的结果比较。
本轮验证的是它的**抛出层**和**零填充**（`gradcheck/module_assert_sprint34_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| 抛出层的返回值 | 两层 MLP（`Linear(2,3)` + `Linear(3,1)`）→ `assert_module_check` 返回 `4`（两个权重 + 两个偏置） |
| 失败定位 | 负容差下第一条失败信息以 `module gradcheck failed at param 0 [3, 2]: max_abs=` 起头，并带 `, max_rel=`；报的是**张量下标 + 形状**，不是「某处失败」 |
| 零填充 | 损失只建立在 `parameters()[0]` 上时，其余三个参数 `grad` 为 `None`，仍占一行且两边都是 `0.0`——被跳过的张量会让表格变短，「什么都没接」就藏起来了 |
| 冻结参数 | `set_requires_grad(false)` → `InvalidArgument: check_module needs parameters with requires_grad=true`，抛出层与表格层同一句，且发生在扰动之前 |

三个实现细节值得记下来：

- **负 `atol` 不足以让正确模块失败**。判定是 `max_abs <= atol + rtol` **或** `max_rel <= rtol`，第二个
  条件仍然成立，所以验证失败路径必须同时把 `rtol` 设负。这一条是首次运行时被测试自己纠出来的。
- **零向量不是「跳过」**。`backward` 对未进图的参数留 `None`；拿空向量去比会让该行悄悄消失，而
  显式零向量让「未使用」与「未检查」区分开。
- **损失完全不涉及模型时是另一条边界**：`backward()` 直接以 `backward() called on a tensor that does
  not require grad` 拒绝，走不到比较阶段；要触发零填充，损失必须仍可微，只是漏掉部分参数。

`gradcheck/module_check.mbt` 行覆盖 33/46 → **46/46（满覆盖）**。

## 39. 自检入口：固定样本，才谈得上跨目标可比

`self_check()` 是用户在**自己的构建**上调用的入口：同一个导数在 native 上正确、在 wasm/js 上
可能漂移，因此它带一组固定样本、逐项返回报告，而不是一个布尔值。本轮验证这个入口的契约
（`gradcheck/self_check_sprint35_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| 覆盖面与本机通过 | 5 份报告（`tanh` / `sigmoid` / `silu` / `x*x` / `mse`），全部 `ok`；`checked` 分别为 `5/5/5/5/3`，即样本本身的长度 |
| 可复现 | 连续两次调用，`max_abs_error`、`max_rel_error`、`checked` **逐位相等**——随机采样会让这条断言失败，这正是它存在的意义 |
| 函数忽略输入 | 输出仍 `requires_grad`（图建立在另一个标量上），`backward` 能跑，但 `x.grad` 是 `None` → `InvalidArgument: gradcheck: backward produced no gradient`，不是「零等于零，通过」 |
| 数值侧确实全零 | 同一个常函数交给 `numerical_grad`，五项全为 `0.0`——说明拒绝必须来自解析侧，数值侧看不出问题 |

这条边界值得单独记：**只比较数字的检查器会把「什么都没接」判为完美**。数值侧对常函数给出全零，
解析侧若也退化成空向量或全零，比较就退化成 `0 == 0`。所以 `check` 在 `x.grad` 缺失时抛错，
而不是补零——补零只适用于「参数未进图但模块其余部分正常」的模块级检查（见第 38 节）。

`gradcheck/gradcheck.mbt` 行覆盖 49/68 → **68/68（满覆盖）**。

## 40. 设备搬运：是搬运，也是图上的一个节点

`to(device)` 被用来表达「同一个张量，换个地方」。它有两条容易写反、且都能被外部观察到的性质
（`tensor/device_move_sprint36_wbtest.mbt`，5 条）：

| 用例 | 断言 |
|---|---|
| 搬运语义 | 值、`dtype`、`requires_grad` 全部保留；`device` 变为 `wasm`；改结果 `data[0] = 99` 后源仍是 `1.0`——**缓冲区是副本**，否则两个设备会别名同一块数组 |
| 图保持 | 结果的 `parents` 长度 1、`grad_fn` 为 `Some`；`sum(y)` 反传后 `x.grad` 三个分量都是 `1.0`——搬运不缩放梯度，原样回传 |
| `no_grad` 内 | 值与设备照旧，`requires_grad=false`、`grad_fn` 为 `None`、`parents` 为空 |
| `detach` | 断开图但**共享**缓冲：改 `bare.data[0]` 会改到源；`id` 不同、`parents` 为空 |
| `l2_distance` | `[0,0]` 对 `[3,4]` 为 `5.0`（两个方向相同）；形状不符 → `ShapeMismatch: l2_distance requires equal shapes` |

**本轮修掉一处真实不一致**：`to()` 原先无条件写 `parents`/`grad_fn`，只有 `requires_grad` 参与了
`&& is_grad_enabled()` 的判断。后果是 `no_grad` 内的搬运会得到一个「`requires_grad=false` 却挂着
`grad_fn`、且仍指向源张量」的对象——梯度不会算错（`acc_grad` 对非梯度张量直接返回），但两个字段自相
矛盾，并且副本活多久、源就被引用多久。现在只在结果确实需要梯度时才建立连接。

这也解释了 `detach` 与 `to` 的区别为什么必须写进测试：二者都「不带梯度地给出一个张量」，但一个共享
缓冲（推理视图），一个复制缓冲（跨设备搬运）。共享与复制在数值上完全一样，只有写穿才看得出来。

`tensor/tensor.mbt` 行覆盖 58/75 → 73/76。

## 41. 视图拒绝与区间构造的边界

`transpose` 与 `t` 是最容易把形状写错的两个入口，两者都在建图之前就拒绝（`tensor/create_view_sprint37_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| `transpose` 轴号 | `-3` 与 `2`（秩 2）同一句 `InvalidArgument: transpose dimension out of range`——越界在调用者侧是同一个错误：下标不存在；合法对调 `[2,2]` 后 `data[1]=3`、`data[2]=2`。负轴自 0.1.216 起从右数（`-1` 即末轴），见第 68 节 |
| `t()` | 秩 3 → `InvalidArgument: t() expects a rank-2 tensor`（不是 `transpose` 的特例：调用者要的是矩阵转置，而手里不是矩阵）；`[2,3]` → `[3,2]`，第 0 行等于源第 0 列 |
| `arange` | `[0,3)` → 3 个元素；`[0,1)` 步长 `0.25` → **4** 个（计数取 `ceil`，末值 `0.75` 而非 `1.0`）；`2→2` 与 `5→2` 都是零长度而不是报错；`step=0` → `arange step must be positive` |
| `eye` | `eye(3)` 对角线 1、其余 0；`eye(0)` 合法，形状 `[0,0]`、长度 0（循环一次不进） |

其中 `arange` 的 `ceil` 是最容易踩的一处：`[0,1)` 除以 `0.25` 恰好是 4，若用 `floor` 且端点计算有浮点误差，
末元素会少一个；用 `ceil` 则上界严格排除。空区间**不报错**也是刻意的——把「没有元素」当成参数错误会让
配置驱动的代码（从某个区间推导批大小）多一条特判。

`tensor/create.mbt` 行覆盖 60/67 → 66/67，余下 `seed_bytes` 的 `pad < 0` 分支不可达（前缀 12 字符 +
最多 8 位数字 = 20 < 32），已记入 [limits.md](limits.md)；`tensor/view.mbt` 86/89 → 88/89。

## 42. `fast_ln` 的退化输入：位级实现最容易漏掉的几支

`fast_ln` 直接读 IEEE-754 的指数域，便宜，也因此更需要把退化输入钉住：位级实现若漏掉一支，返回的
仍是「像样的数字」，不会报错（`numerics/fast_log_sprint38_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| 四个 IEEE 特例 | `NaN` 进 `NaN` 出（用 `x != x` 判定，避免编译期折叠）；`ln(0) = -inf`（不是最大有限数）；`ln(-2)` 是 `NaN` 而**不是** `-inf`（截断会掩盖符号错误）；`ln(+inf) = +inf` |
| 次正规输入 | `ln(1e-320)` 与 `@math.ln` 相对误差 < `1e-9`；若走「未缩放」路径会退化成 `ln(1.5) ≈ 0.405`，测试显式断言两者差 **> 700**，即错误的量级一眼可辨 |
| 正常区间精度 | `0.5 / 0.75 / 1.0 / 1.2 / √2 / 2 / 10 / 1e6` 与平台 `ln` 的相对误差 < `1e-11`，含 `sqrt(2)` 这个「尾数减半」的分界点 |

次正规那一支是重点：`biased == 0` 时指数域不携带信息，`ln(1e-320)` 若不做 `2^54` 缩放会得到
`ln(mantissa)` 量级的数——一个**看起来完全正常**的 `0.405`。这类错误不会让任何下游抛异常，只让
「极小概率」相关的 loss 悄悄变成常数。`numerics/fastmath.mbt` 行覆盖 24/30 → 28/30，余下两行是
`#cfg(not(target="native"))` 的 `sin_turns` / `cos_turns` 转发，native 覆盖率运行不会编译它们
（wasm/js 测试运行会覆盖），已记入 [limits.md](limits.md)。

## 43. 计算图上的四个小入口：叶子、材料化、拒绝、失活分支

`backward()` 抢走了注意力，但调用方事后能看到什么，取决于另外四个入口；它们出问题时都返回一个
「像样的值」而不是报错（`tensor/autograd_sprint39_wbtest.mbt`，6 条）：

| 入口 | 断言 |
|---|---|
| `is_leaf` | 创建出来的张量是叶子、算子输出不是；`copy()` 自 0.1.219 起与前一行不同：它挂上闭包，所以副本**不是**叶子、梯度继续传回源张量（`x.grad` 与 `copied.grad` 都是 `3.0`）——此前副本是叶子，梯度在此止步且 `x.grad` 保持 `None` |
| `grad_tensor` | `backward` 之前为 `None`（缺失，不是零张量）；之后给出的快照 `requires_grad=false`，`zero_grad` 后回到 `None` 且旧快照不被清空（材料化是拷贝） |
| 缓冲区不匹配 | `set_grad` 是逃生口，可以塞进长度不符的数组；`grad_tensor` 此时降级成 `None` 而不 panic（这正是 `from_data` 那条 `catch` 存在的理由）；长度正确时 `set_grad` 自身拷贝，改动调用方数组不回流 |
| 常量上的 `backward` | 报 `InvalidArgument: backward() called on a tensor that does not require grad`，且**在遍历图之前**拒绝，种子没有写入 |
| 失活分支 | 直通估计（值恒等、梯度为零、完全不写父张量）使父节点 `grad` 保持 `None` 而非 0——遍历必须跳过该节点；同一节点上的活分支仍正常，是局部行为 |
| `zero_grads` | 一次清空全部参数，图不因此失效，第二次 `backward` 重新填满 |

失活分支那条是新增覆盖的关键：`backward` 里 `match node.grad { None => () }` 这一臂此前从未执行。
构造方式是直接用 `tracked_output` 搭一个不调用 `acc_grad` 的闭包——这正是「梯度为零」的算子
（量化里的直通估计、分段函数未命中的分支）在实现上的样子。`tensor/autograd.mbt` 行覆盖
52/56 → **56/56 满覆盖**。

## 44. 序列化张量的 dtype / device 词表与校验和

张量的 dtype 和 device 在文件里是字符串，读回时走两张 `match` 表。这类表最容易「悄悄落后于枚举」：
给 `DType` 加了 `bf16` 而这里忘了加一支，不会让任何既有测试失败——只会让 `deserialize` 拒绝
`serialize` 自己刚写出的文件（`tensor/format_dtype_sprint40_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| 全 dtype 往返 | `f32 / f16 / bf16 / i32 / i64 / bool` 六个逐一双向走过：读回后的 `dtype.to_str()` 与写入端一致，数值一致（样本取 0/1/2，在 f16/bf16 下精确） |
| wasm 设备 | `to(WASM)` 的张量写盘后读回仍是 `wasm`，再搬回 CPU 又写又读仍是 `cpu`——设备名是格式的一部分，不只是运行时的 |
| 未知词表 | 手写 `"dtype":"f8"` → `InvalidArgument: unknown dtype 'f8'`；`"device":"tpu"` → `InvalidArgument: unknown device 'tpu'`（错误里带原字符串，便于定位是哪个文件） |
| 校验和 | 改动 `data` 后 `IoError: checksum mismatch on load: tensor is corrupted`；**缺少 `checksum` 字段被拒绝**（`missing field 'checksum'`），而字段存在但不是数字时退化为重算（`"NaN"` / `"Infinity"` / `"-Infinity"` 三个哨兵除外，0.1.213 起按 §44.1 严格比较）——守卫的是「被改过」，不是字段类型 |

第四行是实测发现的语义细节：`checksum` 走 `require_field`，所以「没有校验和」并不等于「不校验」，
而是文件不合规。`tensor/format.mbt` 行覆盖 108/114 → **114/114 满覆盖**。

## 44.1 非有限值的往返：写得出就要读得回

JSON 数字承载不了 `NaN` 与 `±inf`，`stringify` 把它们写成字符串 `"NaN"` / `"Infinity"` /
`"-Infinity"`。写端一直如此，读端却只认 `Number`——于是**跑飞的张量恰恰存不下来**，报错还是
关于文档形状的 `data entries must be numbers`（0.1.213 修复，`tensor/nonfinite_roundtrip_wbtest.mbt`，5 条）：

| 用例 | 断言 |
|---|---|
| 跑飞的张量往返 | `[NaN, inf, -inf, 2.5]` 的 `serialize`→`deserialize` 后 `describe()` 一致，`data[0]` 仍是 `NaN`、`data[1..2]` 仍是 `±inf` |
| 三种浮点 dtype | `f16` / `f32` / `bf16` 各存 `[inf, -inf]` 后读回 `dtype.to_str()` 不变、两个值都还是 `±inf`（0.1.213 之前 `f16`/`bf16` 在 `cast_value` 这一步就变成 `NaN`） |
| `checksum` 的 NaN 不可互换 | 有限张量的文档把 `"checksum":3` 改成 `"NaN"` → `IoError: checksum mismatch on load: tensor is corrupted`；`NaN` 张量的文档把 `"checksum":"NaN"` 改成 `1` → 同样拒绝。判据是「同为 NaN 才算匹配」，不是「NaN 一律放过」 |
| 未知字符串仍拒 | 手写 `"data":["inf"]` → `IoError: data entries must be numbers`：哨兵只有三个拼写，别的一律不是数 |

`NaN` 之和仍是 `NaN`，所以含 `NaN` 的张量**无法靠 `checksum` 检出篡改**（改掉其中一个有限元素，
和依然是 `NaN`）。这条边界写在 `docs/limits.md`：要逐元素校验请自己算指纹。

优化器状态走同一套编码：`Adam` 的 `m` / `v`、`SGD` 的 `velocity` 在跑飞后可以
`state_json` → `load_state_json` 原样恢复（`optim/nonfinite_state_wbtest.mbt`，3 条，含「非数字缓冲仍拒」）。

## 45. 算子表里「一行失败」不拖垮整张表

`ops_check` 是一张表，表的价值就在于一行坏了不会遮住其余行。因此 `row` / `row_vjp` 把 `check` /
`check_vjp` 包在 `catch` 里，把抛出的错误变成该行的 `note` 加一份清零的报告。这个分支在健康构建里
永远不触发——正因如此才要专门让它触发：诊断工具的失败路径，恰恰是「导数已经错了」之前没人走过的
路径，而一个在它本该报告的情形下崩掉的诊断工具，比没有更糟
（`gradcheck/op_row_sprint41_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| 抛错的行 | `ok()=false`、`note()="InvalidArgument: probe exploded"`、`report().checked=0`、`max_abs_error=0.0`、`report().ok=false`——清零报告保证聚合时不会把这一行算成「比较过」 |
| 协向量形状不符 | `ok()=false`、`note` 含 `check_vjp cotangent has shape`、`checked=0` |
| 同表里的健康行 | 坏行之后紧邻的健康行仍 `ok()=true`、`note=""`、`checked=5`——失败是行内局部的 |

`gradcheck/ops_check.mbt` 行覆盖 123/136 → 131/136，余下 3 行是 `assert_ops_check` 的「行失败」
分支（第 285/286/288 行）：当前 21 个算子全部通过，无回归的前提下构造不出失败行，已记入
[limits.md](limits.md)。

## 46. 两个切片驱动的守卫与日程：负 epoch 与「历史长度即 epoch 序」

`fit_early_accum` / `fit_plateau_accum` 是 `train_epoch_accum` 的薄壳，行为大多属于 epoch runner。
属于它们自己的只有三件事（`train/fit_accum_guard_sprint42_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| 负 epoch 守卫 | `epochs=-1` → `InvalidArgument: fit_early_accum epochs must be non-negative, got -1`；`epochs=-2` → `InvalidArgument: fit_plateau_accum … got -2`。**守卫在第一个 epoch 之前**：报错后学习率未变、参数与孪生模型逐位相等（`accum_param_gap == 0.0`） |
| 日程按 epoch 推进 | `ExponentialLR(0.5, gamma=0.9)` + `min_delta=1e9`（任何改进都算「没改进」）使 `patience=2` 在第三个 epoch 停下；留下的学习率是**最后一个跑过的** epoch 对应的值 |
| 续训历史 | 传入已含 1 条的 `History` 后：曲线长度 4（1 + 3），首条原样保留 |

第三行揭示了一个语义细节：epoch 序号取自 `curve.length()`，而不是循环变量。所以**续训一段历史会
同时续上日程**——带着 1 条记录进来，三个新 epoch 的索引是 1/2/3，留下的学习率是 `rate_at(3)` 而非
`rate_at(2)`。这是「历史即上下文」的一致做法（与 checkpoint 恢复学习率同源），也解释了为什么日程
测试必须显式断言索引而不是「跑了几轮」。

`train/fit_early_accum.mbt` 行覆盖 28/33 → **33/33**、`train/fit_plateau_accum.mbt` 21/23 →
**23/23**。

## 47. 回归循环的拒绝面与「零样本」两端

回归驱动有三个可能互相矛盾的输入：输入的秩、目标的行数、模型输出的形状。三者都在这里被显式拒绝，
理由是**广播会放过它们**——`[N, 1]` 的预测对 `[N, 3]` 的目标会顺利广播并在没有任何报错的情况下
把三个输出都对着同一个数打分，于是一次「loss 看起来正常、实际什么也没学到」的训练被当成成功
（`train/regress_guards_sprint43_wbtest.mbt`，7 条）：

| 用例 | 断言 |
|---|---|
| 报告访问器 | 3 行、`batch_size=1` → `samples=3`/`elements=3`/`batches=3`；`RegressionEpoch` 的 `samples`/`batches`/`epoch`/`grad_norm` 一并取到 |
| 秩 / 批量 / 行数 | 秩 1 → `InvalidArgument: evaluate_regression expects an [N, ...] input, got rank 1`；`batch_size=0` → `… must be positive, got 0`；目标 2 行 vs 输入 3 行 → `ShapeMismatch: … needs one target row per input: 2 vs 3` |
| 元素数相同但秩不同 | `[3,1,1]` 对模型输出 `[3,1]`：元素数一致，**秩不同就必须拒绝** — `same_shape` 先比秩，正是为避免「靠 numel 通过」 |
| 训练侧同款拒绝 | `train_epoch_mse` 的秩守卫、行数守卫、输出形状守卫，三条消息逐字断言 |
| 空 epoch | `drop_last=true` 且批大于数据：`batches=0`、`samples=0`、`loss=0.0`、`grad_norm=0.0`——没有除法，也没有 NaN |
| 零行数据集 | 评估侧 `InvalidArgument: evaluate_regression visited no samples`（没有分数就说没有分数，沉默会被读成「满分」）；训练侧合法返回零，且 `clip_norm` 路径在空 epoch 与真批次上都跑过 |
| `fit_regression` | 负 epoch 拒绝；携带 1 条历史后两个 epoch 的索引是 1/2，留下 `rate_at(2)`，首条历史原样保留 |

`train/regress.mbt` 行覆盖 78/94 → 93/94；余 1 行是 `for batch in batches` 内的 `count == 0 → continue`
——`epoch_batches` 不会生成空批（空数据集给空列表，短尾批至少有 1 个样本），已记入
[limits.md](limits.md)。

## 48. 混淆矩阵的退化格子与拒绝面

混淆矩阵是报告，报告会在两个方向出错：分数侧在空表或缺失类上除零、伪造满分；输入侧在形状、批量、logits 秩、空访问与越界标签上没有先拒绝就索引格子。本轮把这两端钉住（`train/confusion_guard_sprint44_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| 空表与零类 | `{classes:2, cells:[0,0,0,0]}`：`accuracy()=0`、越界的 `recall`/`precision` 给 `0`、`f1(0)=0`、`macro_f1()=0`；`{classes:0, cells:[]}` 的 `to_csv()` 只有表头 `truth\predicted` |
| 形状 / 批量 / logits 秩 | 秩 1 输入 → `InvalidArgument: confusion_matrix expects an [N, ...] input, got rank 1`；3 个目标对 4 行 → `ShapeMismatch: ... needs one target per row: 3 vs 4`；`batch_size=0` / `-2` 两条 `InvalidArgument: ... must be positive, got ...`；`Flatten(start_dim=0)` 模型输出 rank 1 → `ShapeMismatch: ... needs [N, classes] logits, got rank 1` |
| 空访问与越界标签 | 4 行配 `batch_size=8, drop_last=true` → `InvalidArgument: confusion_matrix visited no samples`；目标含 `5` 或 `-1` → `IndexOutOfBounds: target class 5 outside [0, 2)` / `-1`，消息保留调用者的原值 |

`train/confusion.mbt` 行覆盖 58/70 → 69/70；余 1 行是 `predicted < 0` 或 `predicted >= classes` 的守卫：`row_argmax` 只会返回 `[0, shape[1])` 内的下标，而 `classes` 就是 `shape[1]`，结构上不可达，已记入 [limits.md](limits.md)。

## 49. 切片验证驱动的守卫与可选分支

`fit_validated_accum` 是 `fit_validated` 的切片薄壳，共享保留集、早停与最佳权重逻辑；属于它自己的只有五条前置守卫与三个可选分支（`train/accum_validated_guard_sprint45_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| 三条调用前守卫 | 秩 1 输入 → `InvalidArgument: fit_validated_accum expects an [N, ...] input, got rank 1`；`every=1` → `InvalidArgument: ... needs every > 1 to leave a training split, got 1`；`epochs=-1` → `InvalidArgument: ... epochs must be non-negative, got -1`；报错后学习率未变、与孪生模型参数逐位相等（`accum_param_gap == 0.0`） |
| 目标与划分 | 3 个目标对 20 行 → `ShapeMismatch: ... needs one target per row: 3 vs 20`；1 行配 `every=2` 全部落入验证集 → `InvalidArgument: ... split left 0 training and 1 validation rows` |
| 日程与无 seed | `ExponentialLR(0.5, gamma=0.9)` + 不传 `seed` 跑 2 个 epoch：`epochs_run=2`、曲线与 `val_losses` 长度 2，留下的速率是 `rate_at(1)` |
| `restore_best=false` | `patience=2, min_delta=1e9` 在第 3 个 epoch 停止，报告 `restored=false`，且 `best_epoch < epochs_run`（存在最佳快照但未回填） |

`train/accum_validated.mbt` 行覆盖 50/60 → **60/60（满覆盖）**。

## 50. 超参扫描的拒绝面与空扫描两端

`ParameterAnchor` 的任务是把同一组起始权重放回每次 trial 之前；它最容易出错的不是拷贝，而是**放错对象**：张量个数不同，或者个数相同但每个张量的元素数不同。空 `RateSweep` 则回答「没有 trial 时怎么问赢家」。本轮把两端钉住（`train/sweep_guard_sprint46_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| 锚点拒绝 | `matches` 对 0 个张量、对同数不同形状（`[2,2]` vs `[3,2]`）都返回 `false`；`restore` 分别给 `InvalidArgument: anchor covers 2 tensors but the model has 0` 与 `InvalidArgument: anchor tensor 0 covers 4 values but the model has 6` |
| 空扫描 | `length()=0`、CSV 只有表头、`best()`/`best_rate()` 为 `None`、`best_index()` 给 `InvalidArgument: best_index called on an empty sweep`、`trial_at(0)` 给 `InvalidArgument: trial 0 is out of range for 0 trials` |
| 单速率越界 | 合法单速率扫描的 `trial_at(-1)` / `trial_at(1)` 分别给 `trial -1 is out of range for 1 trials` / `trial 1 is out of range for 1 trials` |
| 同分取先 | 两个 `val_loss=0.25` 的 trial 并列最小，`best_index()=0`、`best_rate()=Some(0.1)`：赢家是调用者先列出的速率 |

本轮修掉一处真实的文案缺陷：`ParameterAnchor::restore` 原先只检查 `matches` 后抛出「covers N tensors but the model has M」——当张量数相同而形状不同时，这句话是「covers 2 tensors but the model has 2」，没有点出任何不一致。现在分别检查张量数与每个张量的元素数，后者点名到 `anchor tensor i` 与两侧元素数；`matches` 仍是公开的形状检查入口。

`train/sweep.mbt` 行覆盖 66/73 → **77/77（满覆盖）**。

## 51. History 的空曲线与非有限指标

`History` 把「记下每个 epoch 的数字」做成 append-only 记录；它有两类容易静默出错的边界：空曲线上取「最后 / 最好 / 改善次数」，以及可选 metric 分支上的非有限值（loss 已有测试，metric 没有）。本轮把这两端钉住（`train/history_edges_sprint47_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| 空曲线端点 | `is_empty()=true`；`last_loss()` / `last_metric()` / `best_index()` / `best_epoch()` / `best_loss()` 全为 `None`；`improvements()=0`；`window_mean_loss(3)` 为 `None` |
| 非有限 metric | `metric=NaN` → `InvalidArgument: history metric must be finite, got NaN`；`metric=Infinity` → `... got Infinity`；两次拒绝后长度仍为 1，首行 `metric_at(0)=0.5`、`last_metric()` 未被污染 |
| 末行无 metric | 先写 `metric=0.25` 再写一行不带 metric：`metric_at(0)=Some(0.25)`、`metric_at(1)=None`、`last_metric()=None`、`last_loss()=0.75` |

`train/history.mbt` 行覆盖 70/76 → **76/76（满覆盖）**。

## 52. 激活包装层的模块面

激活包装层没有状态，但它们的 `Module` 接口仍是调用方唯一能看到的契约：`set_training` 是否改变输出、`parameters()` 是否为空。`GELU`/`SiLU`/`LeakyReLU` 已有这组断言，老的三个包装层只测了前向委托，本轮把模块面补齐（`nn/activation_module_sprint48_wbtest.mbt`，2 条）：

| 用例 | 断言 |
|---|---|
| 训练标志 no-op | `Sigmoid`/`Tanh`/`SoftmaxLayer` 在 `set_training(false)` 与 `set_training(true)` 前后对同一 `[2,3]` 输入逐元素相等；三者的 `parameters().length()` 都为 0 |
| SiLU 参数表 | `SiLU::new()` 的 `parameters()` 长度为 0、`name()=="SiLU"`，前向输出形状 `[2,3]` |

`nn/activation.mbt` 行覆盖 48/55 → **55/55（满覆盖）**。

## 53. SGD 对无梯度参数的跳过

梯度裁剪与范数统计按参数遍历；未进图的参数 `grad` 是 `None`，不是 `Some([0])`。本轮把「缺失梯度被跳过、健康梯度仍被裁剪」写成等式，并把一处结构上不可达的守卫登记（`optim/sgd_none_grad_sprint49_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| `quadratic_loss` | `[1,2,3]` 输入输出 `[1,4,9]`，反传梯度 `[2,4,6]`（容差 `1e-5`） |
| 全局裁剪与范数 | `grad_norms([a, none])` 为 `[5.0, 0.0]`；`clip_grad_norm([a, none], 1.0)` 返回 5.0，`a.grad` 缩放为 `[0.6, 0.8]`（`1e-5`），`none.grad` 仍为 `None` 且数据不变；`clip_grad_value([5,-5,1] 与 none, 2.0)` 夹成 `[2,-2,1]`，`none.grad` 仍为 `None` |
| 逐参数裁剪 | `clip_grad_norm_per_param([big, none], 1.0)` 报告 `1.0`，`big.grad` 缩放为 `[0.6,0.8]`，`none` 保持无梯度、数据不变 |

余下第 196 行是 `clip_grad_norm_per_param` 的 `if norm > max_norm` 内的 `None => ()`：`grad_norms` 对无梯度参数返回 `0.0`，而入口已拒绝非正 `max_norm`，所以 `0.0 > max_norm` 恒假。该臂保留为防御并已记入 [limits.md](limits.md)。

`optim/sgd.mbt` 行覆盖 71/77 → **76/77**。

## 54. 计划执行的拒绝面与无输出图

`execute_with_plan` 在跑第一个节点前检查输入个数与段是否按创建顺序完整覆盖整张图；运行期还有几个只在特殊计划/图上才走到的分支（空段、同一来源被后续段读两次、图没有显式 `set_outputs`）。本轮把它们逐条钉住（`ir/exec_plan_refusal_sprint50_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| 摘要与输入数 | `run.describe()` 为 `PlannedRun(outputs=1, transfers=1, tensors_copied=1, copied_elements=2)`；0 个 / 2 个输入对 1 输入图分别给 `InvalidArgument: graph expects 1 inputs, got 0` / `got 2` |
| 覆盖不足与空段 | 只覆盖节点 1 的手工计划 → `InvalidArgument: plan segments cover 1 nodes, graph has 2`；带一个空节点的两段计划 → `transfers()=1`、记录段数 1，输出与 eager 逐位相同 `[-1.5, 4.0]` |
| 边界来源去重 | `add(relu(x), relu(x))` 被切成两段，同一 relu 结果作为两个操作数只搬一次：`tensors_copied()=1`、`copied_elements()=2` |
| 隐式输出 | 图未调用 `set_outputs` 时仍输出一个值，与 `execute` 逐位一致且为 `[-1.5, 4.0]` |

`ir/exec_plan.mbt` 行覆盖 99/108 → **108/108（满覆盖）**。

## 55. pow 内核的折叠指数与一般幂

`pow_kernel` 对常数指数走折叠快路径，一般指数按目标分派，负底数交给 `@math.pow`。折叠错误不会抛异常，只会返回一个像样的数，所以每个指数都逐值断言；一般幂在正/负底数两条路径各测一次，并从 `p=0.5` 反传验证导数用到同一内核。本轮新增（`ops/pow_kernel_sprint51_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| 折叠指数 | `[-2,0,4]`：`p=1 → [-2,0,4]`、`p=0 → [1,1,1]`、`p=2 → [4,0,16]`、`p=3 → [-8,0,64]`；`[4,9,0.25]` 的 `p=0.5 → [2,3,0.5]` |
| 一般幂与符号 | `[4,9]` 的 `p=1.5 → [8,27]`（非负底数走 `pow_kernel_nonneg`）；`[-2,-4]` 的 `p=-1 → [-0.5,-0.25]`（负底数走 `@math.pow`） |
| 反传 | `[4,9]` 上 `p=0.5` 的梯度为 `[0.25, 1/6]`（容差 `1e-5`） |

`ops/math_kernel.mbt` 行覆盖 5/18 → **16/18**；余下两行是 `#cfg(not(target="native"))` 的 `fast_tanh` / `fast_pow` 转发（目标条件，native 覆盖率运行看不到），同构的 `ops/exp_kernel.mbt` 转发一行也一并记入 [limits.md](limits.md)。

## 56. 逐元素与卷积的剩余守卫

`div_scalar(0)` 之前会直接算出无穷；`pow` / `log` / `sqrt` / `abs` 的反向各有一个退化输入分支；`conv2d` / `max_pool2d` 原先不校验 stride（`max_pool2d` 也不校验 kernel），负 stride 会进入输出尺寸减法、零 stride 会除零。本轮把元素级梯度分支和卷积/池化几何拒绝补齐（`ops/elementwise_guard_sprint52_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| 元素级拒绝与零梯度 | `div_scalar(ones, 0.0)` → `InvalidArgument: division by zero scalar`；`pow_scalar([0,2], 2)` 反传梯度 `[0,4]`；`log([0,2])` 反传 `[0,0.5]`；`sqrt([0,4])` 前向 `[0,2]`、反传 `[0,0.25]` |
| `abs` | `abs([-2,0,3])` 前向 `[2,0,3]`，反传梯度 `[-1,1,1]` |
| 卷积 / 池化几何 | `conv2d` rank3 输入或权重 → `InvalidArgument: conv2d expects 4-D input and weight`；通道 1 vs 2 → `ShapeMismatch: conv2d channel mismatch: 1 vs 2`；`stride=0/-1` → `InvalidArgument: conv2d stride must be positive`；`max_pool2d` rank3 → `InvalidArgument: max_pool2d expects a 4-D tensor`；`kernel=0` → `InvalidArgument: max_pool2d kernel must be positive`；`stride=-1` → `InvalidArgument: max_pool2d stride must be positive` |

`ops/elementwise.mbt` 行覆盖 95/109 → **107/109**，`ops/conv.mbt` 67/73 → **73/76**；余下 `equal_mask` 的不可达 `catch`、`conv2d` 的形状乘积守卫以及 `conv2d` / `max_pool2d` 除法后的输出下界守卫均记入 [limits.md](limits.md)。

## 57. einsum 与归一化的退化输入与拒绝文案

`einsum` 的 spec 在算术之前解析，而「spec 写错了」至少有五种完全不同的错法：操作元个数、标签不是字母、两个操作元 dtype 不同、输出标签谁都不带、连 `->` 都没写。合成一句「坏 spec」等于让调用方自己猜——spec 常常是拼出来的，猜不出。两个归一化的错法更隐蔽：`layer_norm` / `batch_norm` 的 affine 参数长度是契约，长度不对会被广播成「只缩放前几个通道」，训练照样跑、损失照样降，只是模型少了一半参数。

本轮补齐这两块的拒绝面（`ops/einsum_norm_guard_sprint53_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| `einsum` 操作元计数 | `"ij->ji"` → `InvalidArgument: einsum accepts exactly two operands, got one`；`"ij,jk,kl->il"` → `... got more`；无箭头 `"ij,jk"` → `InvalidArgument: einsum needs an explicit "->", got ij,jk`（先于计数判定） |
| 标签 / dtype / 输出标签 | `"i1,jk->ik"` → `InvalidArgument: einsum label '1' is not an ASCII letter`；f32 × i32 → `DTypeMismatch: einsum requires equal dtypes`（不隐式提升，f32 的累加顺序才是可复现的部分）；`"ij,jk->iz"` → `InvalidArgument: einsum output label 'z' is not in any operand` |
| `layer_norm` | rank-0 输入 → `InvalidArgument: layer_norm expects at least a rank-1 tensor`；`[2,3]` 输入配长度 2 的 gamma → `ShapeMismatch: layer_norm affine parameters must match the last dim`；同形状配长度 3 的 `gamma=1` / `beta=0` 正常通过，首行为 `[-1/√(2/3), 0, +1/√(2/3)]` |
| `batch_norm` | `[2,2]` 输入 → `InvalidArgument: batch_norm expects a 4-D tensor`；`[1,2,2,1]` 配长度 1 的 gamma → `ShapeMismatch: batch_norm affine parameters must match channels`；长度 2 时两通道各被中心化为 `∓1`（把 `-0.99999875` 与 `-1` 的差留给 `eps`） |

`ops/einsum.mbt` 行覆盖 105/111 → **110/111**，`ops/norm.mbt` 51/55 → **55/55**。余下 1 行是 `einsum_decompose` 里「某一维为 0 时坐标取 0」的分支：任一无量纲为 0 都会让收缩或输出的连乘结果为 0，调用前的循环根本不进入，属结构不可达，记入 [limits.md](limits.md)。

## 58. 空 epoch、裁剪与无梯度参数：三个只差一个角落的行为

`train_epoch` 与 `train_epoch_mse_accum` 的主体是「遍历批次、平均、报告」，三处行为只在角落上与常规路径不同，而三处都容易写错：

| 用例 | 断言 |
|---|---|
| 零批次的 epoch | `@tensor.zeros([0, 2])` 输入配 `[0]` 标签：`train_epoch` 报 `samples=0 / batches=0 / loss=0 / accuracy=0 / grad_norm=0`；`train_epoch_mse_accum` 同样报 `samples=0 / slices=0 / loss=0 / grad_norm=0`——不是 NaN，也不需要调用方特殊判断 |
| `clip_norm` 的度量点 | 同一批前向跑两遍（种子固定、`batch_size=10`，只有一个逻辑批），第二遍 `clip_norm=0.001`（远低于实际范数）：两次 `loss` 与 `grad_norm` 逐位相等，而 `accum_param_gap` 证明参数已分叉 |
| 无梯度参数 | 只冻结第一层权重（`set_requires_grad(false)`），损失仍可微：`frozen.grad is None`、报告 `grad_norm > 0`（来自其余参数）、冻结权重数值不变 |
| 续训回归曲线 | 先不带 `seed` 跑 1 epoch（覆盖不播种分支），再携 `history` + `ExponentialLR` 跑 1 epoch：曲线长度 2、首条不动、`learning_rate() == rate_at(1)`（索引是曲线长度，不是 0） |

`clip_norm` 那条是本轮的重点：梯度范数必须在裁剪**之前**取。裁剪后取会得到一个永远钉在阈值上的数，于是「范数逐 epoch 上升」这一发散信号被裁剪本身掩掉——步长可以受限，观测不能。

`train/accum.mbt` 行覆盖 123/132 → **130/132**，`train/epoch_run.mbt` 46/51 → **50/51**。余下 3 行（`accum.mbt:176`、`accum.mbt:425`、`epoch_run.mbt:111`）是「批次为空则跳过」的守卫：批次由 `epoch_batches` 产出，它只在 `start < stop` 时压入批次，空批次不可能出现，三者属结构不可达，记入 [limits.md](limits.md)。

## 59. 三个驱动的共用开场与 CSV 的空列

`fit_early`、`fit_plateau`、`fit_validated`、`fit_regression_validated` 的开场是同一个形状：先拒绝不可训练的输入（负 epoch、rank-1 输入、切分后一侧为空），再继承调用方给的曲线。形状共用不等于可以共用测试——守卫必须落在第一步**之前**：放在循环之后的守卫照样会报错，但模型已经动过一次，调用方改正参数重试时会从一个不同的起点开始训练。

本轮把四个驱动的拒绝面与三个隐性分支补齐（`train/validated_guards_sprint55_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| `fit_early` | `epochs=-1` → `InvalidArgument: fit_early epochs must be non-negative, got -1`，且 `learning_rate()` 未变；携一条历史跑 1 epoch → 曲线长度 2、`loss_at(0)=1.25`、`metric_at(0)=0.5` 均未被改写 |
| `fit_plateau` | 带 `seed` 跑 2 epoch → `rate_at(0)=0.2`、`epochs_run=2`；`rate_at(2)` → `InvalidArgument: rate row 2 is out of range for 2 epochs`；曲线无 metric 时 `to_csv` 为 `epoch,loss,accuracy,rate` / `0,0.5,,0.1` |
| `fit_validated` | rank-1 输入 → `fit_validated expects an [N, ...] input, got rank 1`；`epochs=-1` → `fit_validated epochs must be non-negative, got -1`；零行数据集 → `fit_validated split left 0 training and 0 validation rows`；无 metric 时 CSV 末列为空 |
| `fit_regression_validated` | 同三条拒绝逐字固定；`restore_best=false` + `ExponentialLR` 跑通 1 epoch → `restored()==false`、`rate_at(0)` 生效 |

CSV 的两个空列是同一件事：`History` 可以只带 loss（回归驱动就是如此），此时分类驱动的 `to_csv` 必须留空而不是写 `0.0`——「没有准确率」和「准确率为零」是两个不同的事实，混在一起就再也读不出来。

`train/fit_early.mbt` 37/39 → **39/39**、`train/fit_plateau.mbt` 40/43 → **43/43**、`train/validate.mbt` 77/81 → **81/81**、`train/regress_validated.mbt` 71/78 → **78/78**，四个文件收口到满覆盖。

## 60. 历史 JSON 里的「写不出来但能得到」的数

JSON 没有 `Infinity` 与 `NaN` 字面量，所以直觉上曲线里不会出现非有限值。这条直觉是错的：`1e999` 是合法的数字字面量，解析后溢出成 `Infinity`。手写或手改过的历史文档因此可以携带一个非有限值，而它**不是**语法错误——报成「invalid history json」会把调用方送去查一个并不存在的括号。

本轮把这道检查逐列钉住（`train/history_finite_sprint56_wbtest.mbt`，2 条）：

| 用例 | 断言 |
|---|---|
| 溢出数按列名拒绝 | `{"loss":1e999}` → `IoError: history row 0 has a non-finite loss`；`{"metric":1e999}` → `... has a non-finite metric`；`{"epoch":1e999}` → `... has a non-finite epoch`（三列走同一个 helper，报错带自己的列名） |
| 溢出与字面量的区别 | `{"loss":inf}` → `IoError: invalid history json:`（字面量不是数字，属语法错误，两种错误必须可分辨） |
| 写入端的第一道防线 | `append(loss=1/0)` → `InvalidArgument: history loss must be finite, got Infinity`；`append(loss=1, metric=1/0)` → `history metric must be finite, got Infinity`；有限曲线（含只有 loss 的行）仍能往返 |

第二条断言的意义在于责任划分：写入端拒绝非有限值，读者这一层是给**不是这个写入端产出的**文档准备的。少了任何一层，要么会写出无法读回的文档，要么会把一个溢出的损失报成格式错误。

`train/history_json.mbt` 53/55 → **55/55**。`train/training_state.mbt` 当时剩 3 行（`save` 里两处嵌入 `try` 的 `catch`、`_checkpoint_of` 的缺 `tensors` 分支），分析为不可达并记入 [limits.md](limits.md)。这 3 行在 **0.1.288** 被消掉而不是留着：`save` 改为直接嵌入 `History::to_json()` / `ReduceLROnPlateau::state_json_value()` 的值（不再写出去再读回来），`_checkpoint_of` 改为接收已取到的 tensor 列表，缺列表只剩 `document_tensors` 一个拒绝点、由 `peek` 的既有用例覆盖。`train/training_state.mbt` 因此满覆盖。

## 61. 空输入、形状对与无 bias 的线性层

两种二元交叉熵都按元素求和再除以 `n`，`n=0` 就是除零：结果的 NaN 不会停在损失上，它会穿过反向传播进梯度、进参数，把一个空批次变成一次模型污染。`matmul` 的两个拒绝同理属于「必须点名」的一类：广播会让 rank-3 操作元看起来能用，而内维不等是最常见的形状 bug，报错只说「形状不对」等于让调用方自己二分。

本轮把这两块补齐（`ops/bce_matmul_guard_sprint57_wbtest.mbt`，4 条）：

| 用例 | 断言 |
|---|---|
| 空输入 | `bce_loss([0], [0])` → `InvalidArgument: bce_loss needs at least one element`；`bce_with_logits_loss([0], [0])` → `... needs at least one element` |
| `[1]` 的对照 | `bce_loss(0.5, 1) = ln2`（误差 <1e-4）；`bce_with_logits_loss(0, 0.5) = softplus(0) = ln2`（误差 <1e-6）——守卫拒的是空，不是 `[1]` |
| 目标数不符 | `bce_loss([2], [3])` → `ShapeMismatch: bce_loss expects one target per prediction, got 2 and 3`；logits 形式同句但写 `per logit` |
| `matmul` 形状 | `matmul([2,2,2], [2,2])` → `InvalidArgument: matmul expects rank-2 tensors, got [2, 2, 2] and [2, 2]`；`matmul([2,3], [2,2])` → `ShapeMismatch: matmul inner dimensions differ: 3 vs 2`；`[2,3]x[3,4]` 正常给出 `[2,4]` 全零 |
| `linear` | `bias=None` 时与 `matmul` 逐元素相等；`bias=[10,20]` 时四元素为 `11/22/13/24` |

最后一条不是形状守卫，而是「可选参数不该改变语义」：无 bias 的 `linear` 必须与直接 `matmul` 完全一致，否则 `nn.Linear` 与手写乘法会在同一模型里给出两种结果。

`ops/bce.mbt` 40/43 → **43/43**、`ops/matmul.mbt` 37/40 → **40/40**，两文件收口到满覆盖。

## 62. 未命名的轴与空的批

`pad` 的 `pads` 从最后一轴往前数，没被点名的轴保持自身 stride。此前的测试全都把每一轴点名，于是「未命名轴」的那一支从未执行——而它正是 CNN 里单轴 padding 的常态：写错时只有未命名轴错位，被点名的轴看起来完全正确，肉眼与损失都不会报警。

本轮补上这三处退化面（`ops/scatter_pad_bmm_guard_sprint58_wbtest.mbt`，3 条）：

| 用例 | 断言 |
|---|---|
| `scatter_add` | rank-0 目标 → `InvalidArgument: scatter_add needs at least one axis`；f32 目标配 i32 源 → `DTypeMismatch: scatter_add requires equal dtypes`；正常路径 `[1,1]` 下标把两个源都落到第 1 位 → `[1, 32]`（累加而非覆盖） |
| `pad` 单轴 | `[2,2]` 配 `pads=[1,1]`（只点名最后一轴）→ `[2,4]`，八个元素逐值为 `9,1,2,9 / 9,3,4,9`；反向后梯度全一 |
| `bmm` 空批 | `[0,2,3] x [0,3,4]` → `InvalidArgument: bmm needs at least one batch entry`；单批时结果为该批乘积 |

`pad` 的反向那一支同样重要：裁剪时未命名轴若被错当成填充轴，梯度会丢在「看起来该有梯度」的位置上，前向却完全正确。`bmm` 的空批则是同一类教训的另一种表现——批维为 0 时没有乘法可做，返回空张量会让调用方以为算过。

`ops/scatter.mbt` 16/18 → **18/18**、`ops/pad.mbt` 36/38 → **38/38**、`ops/bmm.mbt` 14/15 → **15/15**，三文件满覆盖。

## 63. 表的秩与死掉的分支

两个查表算子的开场都是**秩**，不是取值：`embedding_gather` 要求权重是 `[num_embeddings, dim]`，`gather` 要求数据至少一轴。秩错是最不可恢复的一类——rank-1 的表没有列 stride 可乘，rank-0 的数据没有轴可读，任何「尽力而为」的实现都只能猜。

`ops/embed_gather_guard_sprint59_wbtest.mbt`（2 条）把它们与健康路径钉在一起：

| 用例 | 断言 |
|---|---|
| `embedding_gather` | rank-1 权重 → `InvalidArgument: embedding weight must be rank 2 [num_embeddings, dim], got rank 1`；健康路径上 `[1,2]` 下标 → `[1,2,2]` 输出，两行都指向同一行权重，反向后该行梯度为 2、另一行为 0 |
| `gather` | rank-0 数据 → `InvalidArgument: gather needs at least one axis`；健康路径上传 `dim=-1`，输出逐值为 `2,1,3,4`（负轴从右数，结果的形状取下标） |

同一轮里删掉了 `select` 的第二道 dtype 检查。`check_compatible(condition, a)`、`(condition, b)`、`(a, b)` 三句已经覆盖了 `a` 与 `b` 的 dtype 与 device 一致，第四句 `if a.dtype != b.dtype` 永远排不到——它是一条**从未执行过的错误文案**。覆盖率把它标红时，正确的处理不是补一个测试去够它，而是承认它不可能发生：删掉之后 `ops/select.mbt` 从 42/43 变成 42/42。

`ops/embed.mbt` 19/20 → **20/20**、`ops/gather.mbt` 26/27 → **27/27**、`ops/select.mbt` → **42/42**。`ops/util.mbt` 的零 stride 分支与 `ops/pool.mbt` 的除法前窗口自证保持原样，两者都已在 `docs/limits.md` 登记为结构不可达。

## 64. 注意力的三种形状错

`scaled_dot_product_attention` 把批轴剥掉、逐批做 2-D 矩阵乘再拼回去，所以它读的三个维度各查一次：批、特征宽、`value` 的行数。三者是三种不同的 bug——批错是把样本配给了别人的头，宽错是让矩阵乘上长度不合的特征，行数错是把值挂到了错的位置。

`ops/attention_guard_sprint60_wbtest.mbt`（3 条）逐条钉住文案，并给出最小的合法算例：

| 用例 | 断言 |
|---|---|
| 批不等 | `q=[2,2,2]`、`k=[3,2,2]` → `attention batch sizes differ`；`value` 少一个样本报同一句（是哪个操作元丢了样本并不改变要修什么） |
| 特征宽不等 | `q` 宽 4、`k` 宽 3 → `attention feature widths differ: query 4, key 3, value 4` |
| `value` 行数 | `k=[1,5,2]`、`v=[1,4,2]` → `attention value rows 4 must match key rows 5`；`B=2, T=1` 时单点 softmax 为 1，输出逐批等于 `value`（`3, 7`） |

第二条在本轮改过文案。原来的格式只打印 `d` 与 `key.shape[2]`，于是当 `value` 的宽度才是错的那一个时，报出来是「differ: 4 vs 4」——一句话里自相矛盾，调用方只能猜。现在三个宽度都点名。这是本轮唯一的行为改动，`docs/acceptance.md` 第 12 节的错误目录同步更新。

`ops/attention.mbt` 24/26 → **26/26**。

## 65. 只能从 `&Module` 调到的那些方法

库里的每一层都有一个具体的 `apply`，训练代码调它；同时还有一套 `Module` 实现，用户手里拿着 `&Module` 时调到的是它。后者此前没有任何一条测试直接经过——`forward`、`set_training`、`name` 这三条在 `nn/` 里是最后几个没被执行过的行。

这不是覆盖率洁癖：`Sequential` 里的 `LayerNorm` 走的是 `forward` 而**不是** `apply`，套娃的 `Sequential` 由 `name` 命名。分派之后的路没跑过，就等于没人确认它能跑。

`nn/trait_surface_sprint61_wbtest.mbt`（4 条）：

| 用例 | 断言 |
|---|---|
| `LayerNorm` | 经 `&Module` 的 `forward` 与自身 `apply` 逐元素差 `< 1e-7`；`[1,2]` / `[3,4]` 两行归一化后各自求和为 0 |
| `Sequential` | `name()` 恒为 `"Sequential"`，不展开子模块（否则深栈的名字会随层数增长），`length()` 仍为 2 |
| `MultiheadAttention` | `set_training(false)` 前后同一输入的前向逐位相同（注意力没有 dropout 与 running stats），`name()` 为 `MultiheadAttention(h=2, d_head=2)` |
| `load_parameters` | 带正确 `format` 标签但缺 `tensors` 的载荷 → `checkpoint has no tensor list` |

`nn/norm.mbt`、`nn/sequential.mbt`、`nn/attention.mbt`、`nn/checkpoint.mbt` 随之全部收口。

## 66. 两个看似相等的值和一个并不相等的值

`allclose` 是库里被判得最多的函数：`same_parameters` 靠它确认 checkpoint，`gradcheck` 靠它判梯度，
用户自己的一致性测试也靠它。它的判据是一行公式——`|a - b| <= atol + rtol * |b|`——这行公式在
有限值上一直是对的，在两处非有限值上**同时反着答**：

| 输入 | 0.1.213 的回答 | 应该的回答 |
|---|---|---|
| `allclose([inf], [inf])` | `false` | `true` |
| `allclose([-inf], [inf])` | `true` | `false` |
| `max_abs_diff([NaN], [1.0])` | `0.0` | `Infinity` |
| `allows(inf, inf)` | `false` | `true` |
| `allows(-inf, inf)` | `true` | `false` |

两个方向各有各的来路，而且都在这一行公式里：

- **`b` 是无穷时右侧预算也是无穷**，任何值都落在带内，于是 `-inf` 对 `+inf` 判「近」。
- **两个相等的无穷相减是 `NaN`**，`NaN` 与任何数比较都为假，于是真相等的无穷判「不近」。
- **`max_abs_diff` 只保留最大值**，`NaN > worst` 恒假，于是全 `NaN` 的缓冲报 `0`——唯一的、
  读起来像「完全一致」的错答案。

这不是三条独立的瑕疵，而是「把非有限值交给一个为有限值设计的判据」的三种后果。修法也只有一种：
在容差带之外先裁决非有限性，相等（含 `±inf`、`±0`）即通过，其余凡涉及 `NaN` 或不等无穷一律不通过。

它为什么现在才被看见：0.1.213 刚让跑飞的权重可存可读，而读回来的第一件事就是用 `same_parameters`
确认「这是我存的那个模型」。那时一个把权重翻成另一个无穷的 checkpoint 会被判为「没变」，而一次
诚实的 round-trip 反倒判失败。前一轮修的是「写得出读得回」，这一轮修的是「读回来要认得」。

`tensor/compare_nonfinite_wbtest.mbt`（5 条）与 `core/tolerance_nonfinite_wbtest.mbt`（4 条）钉住
上面每一行，并确认有限值路径一个字节没动：默认容差 `1e-5` 的带宽、`I32` 的零容差、`0.1 + 0.2`
的既有判定都保持原样。`nn/compare_nonfinite_wbtest.mbt`（2 条）从用户那一端复验：含 `±inf` 的
于 `save_parameters` → `load_parameters` 之后 `same_parameters` 为 `true`；把权重翻成 `-inf` 则必须为 `false`。

`tensor/compare.mbt` 的两处循环与 `core/tolerance.mbt` 的两个函数改完后，`tensor` 包 70/70、
`core` 包 32/32、`nn` 包 146/146，全量 1136/1136 通过（当轮口径）。

## 67. 空批次不是致命错误

`scaled_dot_product_attention` 把批轴剥掉，一批一批地做 2-D 矩阵乘，再把结果拼回去。拼接从
`heads[0]` 开始——于是 `B = 0` 时它去读一个空数组的第 0 个元素，进程以 `PanicError` 结束。

这不是「返回错值」，是**没有返回**：`PanicError` 不是一个 `TorchError`，调用方 catch 不到，
一段 eval 循环里混进一个空批次就足以让整个进程消失。库里其它算子在同一个输入上都是空张量：

| 算子 | `N`/`B` = 0 时的回答 |
|---|---|
| `conv2d` / `max_pool2d` / `avg_pool2d` | `[0, C, H', W']` |
| `matmul` / `softmax` / `concat` / `stack` | 同形空张量 |
| `batch_norm` / `layer_norm` | `[0, C, H, W]` / `[0, D]` |
| `GRUCell` / `LSTMCell` | `[0, H]` |
| `MultiheadAttention` / `TransformerBlock` / `Embedding` / `mse_loss` | 带形状文案的 `TorchError`（各自的既定边界） |
| **`scaled_dot_product_attention`** | **`PanicError`，进程退出** |

空批次是合法输入：dataloader 被抽干的那一批、过滤后为空的评测集、`drop_last=false` 的最后一个
epoch。所以修法不是加一句「请勿传空批次」，而是让它和别的算子一样回答空张量。

第二层是 IR：图里的 `Sdpa` 节点由 eager 核执行，同一个形状在图上同样可达。图文档是调用方
交付的形态，「eager 能跑、解释器崩」是两条路径之间最坏的一种分叉，所以两条都钉住。

`ops/attention_empty_batch_sprint66_wbtest.mbt`（2 条）与
`ir/attention_empty_batch_sprint66_wbtest.mbt`（2 条）：

| 用例 | 断言 |
|---|---|
| 空批注意力 | `[0,2,3] × [0,4,3] × [0,4,3]` → `[0,2,3]`，`numel = 0` |
| dtype 跟随 | 输入 `F16` → 输出仍是 `F16`（否则空输出会静默降成默认精度） |
| 图上的空批 | `Sdpa` 节点声明 `[0,2,3]`，`cpu-ref` 计划执行后输出 `[0,2,3]` |
| 文档往返 | 空形状经 `to_json_string` → `graph_from_json_string` 仍为 `[0,2,3]` |

`S = 0`（没有键）在改动之前就是好的，这轮把它一并钉住：`softmax` 在零宽轴上返回同形空张量，
所以 `[B,T,D]` 照旧。

## 68. 采样区间的边界与负轴的两种口径

两件都属于「调用方写得出、库却接不住」的那类：

**`uniform` 的区间。** 采样器 `@random.Rand::double` 的前提是 `min < max`，而 `uniform` 直接把
`low`/`high` 递了下去。于是三种输入都以 `PanicError` 结束进程（`0xc0000409`），而不是抛一个能
catch 的 `TorchError`：

| 输入 | 改动前 | 改动后 |
|---|---|---|
| `uniform([2], 3.0, 1.0)` | `Rand::double: min must be less than max` → 进程退出 | `InvalidArgument: uniform expects low <= high, got low=3, high=1` |
| `uniform([2], NaN, 1.0)` | 同上（`NaN` 让顺序比较两边都假） | `InvalidArgument: uniform expects finite bounds, got low=NaN, high=1` |
| `uniform([2], 2.5, 2.5)` | 同上（单点区间也被生成器拒绝） | 合法：返回常量 `2.5`，不消耗随机流（PyTorch 的 `uniform_(c, c)` 同样） |

判定顺序是**有限性先于大小顺序**：`[Infinity, Infinity]` 通过 `low <= high`，只能靠有限性拦下。
`low == high` 走常量分支，`dtype` / `device` / `requires_grad` 与采样路径一致；`uniform` 此前是唯一
不带 `device~` 的构造器（`rand` / `randn` / `zeros` / `full` 都带），这轮补齐，签名位移已记入
`tensor/pkg.generated.mbti`。

**负轴的两种口径。** `narrow`、`softmax`、`mean_dim`、`sum_dim`、`concat`、`stack`、`gather` 一直
把 `-1` 读成末轴；IR 的 `dim_of`（`ir/shape_infer.mbt`）也先把负轴加上秩再查范围。但
`Tensor::transpose` / `unsqueeze` / `flatten_from` 直接拒绝 `dim < 0`。于是同一份图**声明得通、执行
不通**：`Transpose(d0=-1)` 推断出 `[3,2]`，执行时把裸 `-1` 递给 eager 核，抛
`InvalidArgument: transpose dimension out of range`。这轮统一为「负轴从右数」，越界文案不变。

`tensor/uniform_bounds_sprint67_wbtest.mbt`（5 条）、`tensor/view_negative_axis_sprint67_wbtest.mbt`
（3 条）、`ops/transpose_negative_axis_grad_sprint67_wbtest.mbt`（1 条）与
`ir/transpose_negative_axis_sprint67_wbtest.mbt`（2 条）：

| 用例 | 断言 |
|---|---|
| 反向区间 | 报错带两侧取值；对空形状同样先校验（参数错与有没有人听无关） |
| 非有限边界 | `NaN` / `±Infinity` 一律 `finite bounds`；`[Infinity, Infinity]` 也被拦下 |
| 单点区间 | `[3]` 全为 `2.5`；`F16` 常量保持 `f16`；空形状仍是空张量 |
| 合法区间 | `uniform(0,1,seed=7)` 与 `rand(seed=7)` 逐位相同；`uniform(2,4)` 落在 `[2,4)` 且同种子可复现 |
| `device` 补位 | `uniform(..., device=WASM)` 的张量落在 `wasm` 上 |
| `transpose` 负轴 | `(-1,0)` 与 `(1,0)` 逐位相同；`(-2,-1)` 与 `(0,1)` 相同；`-3`（秩 2）仍报原句 |
| 负轴梯度 | `sum(transpose(-1,0)(x) * w)` 对 `x` 的梯度是 `w^T`，形状回到 `[2,3]` |
| `unsqueeze` / `flatten_from` | 合法窗口扩到 `[-rank-1, rank]` / `[-rank, rank-1]`；越界一句不变 |
| 图上的负轴 | 声明 `[2,3]` 的 `[-1,0]` 转置在回读时被 `ShapeMismatch` 拒绝（证明推断真的解析了负轴） |
| 图上执行与往返 | 声明 `[3,2]` 的图执行结果等于 eager；`[-2,-1]` 经文档往返后仍能执行 |

## 69. 装不下的形状

`numel` 把各轴在 `Int32` 里连乘。乘积回绕时不报错，`[65536, 65536]`（正是 `2^32`）回绕成 **0**，于是：

```
zeros([65536, 65536])          -> shape=[65536, 65536]  numel=0  data=0
zeros([65536, 65537])          -> shape=[65536, 65537]  numel=65536  data=65536
from_data(Array::make(65536), [65536, 65537])  -> 通过（长度校验用的是同一个回绕值）
```

这不是「少分配一点」，是**同一个对象里形状与缓冲区不一致**：按形状算的字节数是 17 GB，实际缓冲为空。
读端要么越界、要么静默读到空；而 `from_data` 的长度校验拿回绕后的数比，两处错误正好抵消，所以查不出来。

同一条路径还能被两个都合法的张量踩到：`zeros([65536, 1])` 与 `zeros([1, 65536])` 各 65536 个元素，
广播结果是 `[65536, 65536]`——`broadcast_shape` 只合并轴、从不乘，越限在逐元素核里才发生，
`Array::make` 拿到的就是回绕值。

修法只有一句：**乘积必须落在 `Int32` 内**（`data` 用 `Int32` 寻址，超过就没有合法下标）。检查放在
`numel` 里，因为所有构造路径（`zeros` / `full` / `from_data` / `from_buffer` / `reshape`）都要经过它：

| 位置 | 行为 |
|---|---|
| `numel` | `Int64` 累乘；越限抛 `InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit`。累乘在越限后停止增长，避免荒唐秩下 `Int64` 自己溢出；`0` 轴短路为 `0`，`[65536, 65536, 0]` 仍是合法空张量；负轴仍是第一句拒绝 |
| `broadcast_shape` | 返回前调一次 `numel`，同一句文案（广播结果才是装不下的那个形状）；不兼容仍是 `ShapeMismatch`，两种错不混 |
| `Graph::add_node` | 声明处就拒（`ignore(@core.numel(shape))`）——文档是要被存下来和交付的，没有一个节点能存在的文档不该能加载 |

`core/numel_limit_sprint68_wbtest.mbt`（6 条）、`tensor/numel_limit_sprint68_wbtest.mbt`（4 条）、
`ops/broadcast_limit_sprint68_wbtest.mbt`（2 条）、`ir/numel_limit_sprint68_wbtest.mbt`（3 条）：

| 用例 | 断言 |
|---|---|
| 回绕乘积 | `[65536, 65536]` → 报错且带真实乘积 `4294967296`；`[46341, 46341]` 越限一分也不放过 |
| 上限之下 | `[46340, 46340]` = `2147395600` 照常返回（不分配，只算数）；`[]` = 1 |
| 0 轴优先 | `[65536, 65536, 0]` 与 `[0, 65536, 65536]` 都是 0，且空张量仍可 `reshape([0])` |
| 构造器 | `zeros([65536,65537])` 报 `4295032832`（回绕成 65536 的那个 nasty 例）；`from_data` 先报形状、真长度不符仍报长度 |
| `reshape` | `zeros([0]).reshape([65536, 65536])` 被拒：本地元素数校验过了，拒绝来自下面的缓冲区构造 |
| 广播 | `add` / `mul` 在 `[65536,1]`×`[1,65536]` 上报同一句；合法的 `[65536,1]`×`[1,2]` 照旧得 `[65536,2]` |
| 图 | `add_node` 拒绝；手写文档带 `[65536, 65536]` 节点时 `graph_from_json_string` 拒绝；合法图照旧执行 |

## 70. 拼接的三个静默

`cat` 是库里唯一沿轴 0 的拼接口，也是唯一一个「只给值、不给语义」的：同族的 `concat` 与
`stack` 都校验 dtype、都跟踪梯度，只有它三件事一起漏。

**其一，首块为空时偏量塌成 0。** 块偏量按 `chunk * 前序轴 0 之和` 递推，`chunk` 取
`first.numel() / first.shape[0]`，唯一保护是「`shape[0] == 0` 时除以 1」：

```
cat([zeros([0, 3]), ones([1, 3]), twos([1, 3])])
  -> shape=[2, 3]  data=2,2,2,0,0,0     （应为 1,1,1,2,2,2）
cat([zeros([0, 2]), 7, 8, 9])
  -> data=9,9,0,0,0,0                   （应为 7,7,8,8,9,9）
```

形状永远正确，值悄悄错——这是最难在事后发现的一类：长度一致、dtype 一致、`numel` 一致。

**其二，rank-0 输入读越界。** `first.shape[0]` 在空形状数组上取值，`PanicError` 结束进程
（`0xc0000409`），调用方 `catch` 不到。

**其三，不校验 dtype/device，也不上梯度带。** 结果 dtype 取第一个块，`i32` 拼 `f32` 把 3.7
截成 3；跨设备输入直接当「已经在那儿」；最重的是它走 `Tensor::from_data` 而不是
`tracked_output`——`requires_grad` 恒为 false，用 `cat` 拼批次的模型被无声切断：

```
x = from_data([1,2,3], [3], requires_grad=true)
cat([x, x]).requires_grad                    -> false
sum(cat([x, x])).backward()                  -> InvalidArgument: backward() called on a tensor
                                                that does not require grad
concat(x, x)                                 -> rg=true，grad=2,2,2
```

修法：尾部乘积改由形状直接算（与轴 0 大小无关，`[0, 3]` 的尾部乘积是 3 而不是 0）；秩、dtype、
device 三处前置拒绝；结果经 `tracked_output` 建，反向按前向写数据的同一组偏量切片累加。

| 用例 | 断言 |
|---|---|
| 空首块 | 两块与四块两种布局逐元素落位；`[0, 3]` 首块的尾部乘积是 3 |
| rank-0 | `InvalidArgument: cat needs at least one axis`，不再是 `PanicError` |
| dtype | `DTypeMismatch: cat requires equal dtypes`（`i32` 块 + `f32` 块） |
| device | `InvalidArgument: cat requires equal devices`（CPU 块 + WASM 块） |
| 梯度标记 | `cat([x, x]).requires_grad` 为真 |
| 梯度值 | `sum(cat([x, x]))` 对 `x` 的梯度是 `2,2,2`（与 `concat` 一致） |
| 梯度分片 | 两块各带不同权重时，梯度按块切分回填（`10,20` 与 `30,40`） |

`tensor/cat_chunks_sprint69_wbtest.mbt`（4 条）、`tensor/cat_scalar_sprint69_wbtest.mbt`（1 条，独立
成文件——`PanicError` 会终止整个测试可执行文件，同文件里的其它断言会被一起吃掉）、
`ops/cat_grad_sprint69_wbtest.mbt`（2 条）。

## 71. 副本与索引：两个「类型对、链路错」

**其一，`Tensor::copy` 声称要梯度却不接链路。** 四个存储/链路入口里，`detach`（共享缓冲、断链）
与 `contiguous`（独立缓冲、断链）都明确断链，`to`（独立缓冲、同设备也能用、接链路）明确接链，
只有 `copy` 取了两头最坏的组合——保留 `requires_grad=true`，却不挂闭包：

```
x = from_data([1,2,3], [3], requires_grad=true)
x.copy()           -> requires_grad=true, graph_size=1（叶子）
sum(x.copy()).backward()  -> 副本的 grad 是 some，x.grad 是 none
x.to(CPU)          -> graph_size=2，x.grad=[1,1,1]
x.reshape([3,1])   -> graph_size=2，x.grad=[1,1,1]
```

`backward()` 不报错（副本确实 `requires_grad`），副本自己收下梯度，然后谁也拿不到——训练「跑起来了」，
参数不动。这不是文档化的直通估计：同文件的 `straight_through` 才是那种写法，它用 `tracked_output`
显式给出零梯度闭包。0.1.219 起 `copy` 与 `to` 一致：独立缓冲 + 接链路，`no_grad` 下不记录。

**其二，`argmax` 把下标存进输入的 dtype。** 下标是整数，用浮点存会在两处说谎：

```
argmax(bool[0, 0, 1])          -> dtype=bool  idx=1     （最大值在 2；bool 把非零折成 1）
argmax(f16[4100 个], 最大在 4099) -> dtype=f16   idx=4100  （f16 超过 2048 只能存偶数，4099 进位成 4100，
                                                            比最后一个合法下标 4099 还大）
```

`topk` 的下标一直是 `i32`，`row_argmax` 返回 `Array[Int32]`，`argmax` 是唯一的例外。0.1.219 起
`argmax` 返回 `i32` 的 rank-0 张量：`.data[0]` 仍是下标本身，只是不再随输入 dtype 一起漂移。

| 用例 | 断言 |
|---|---|
| `copy` 接链路 | 副本 `requires_grad=true` 且 `graph_size=2`、源仍是叶子 |
| `copy` 的梯度 | `sum(x.copy()).backward()` 使 `x.grad=[1,1,1]`；`sum(mul(x.copy(), w))` 回填 `[10,20]` |
| `no_grad` 下 | 副本 `requires_grad=false`、`graph_size=1`（与 `to` 同口径） |
| 独立缓冲 | 改副本不回流源（`copy` 不是 `detach` 的别名） |
| `argmax` 的 dtype | `bool` / `f16` / `i32` / `f32` 输入一律回 `i32` |
| `argmax` 的值 | `bool[0,0,1]` 回 2（不再是 1）；f16 4100 元素、最大在 4099 回 4099（不再是 4100） |

`tensor/copy_tape_sprint70_wbtest.mbt`（3 条）、`ops/copy_grad_sprint70_wbtest.mbt`（2 条）、
`ops/argmax_index_sprint70_wbtest.mbt`（1 条）；`tensor/autograd_sprint39_wbtest.mbt` 的
`copy()` 断言随之改写（它此前钉住的是旧语义）。

## 72. 形状对，值域错：checkpoint 把 f32 的值装进 f16 参数

`load_parameters` 的校验清单一直是「张量个数 → 每个形状 → 格式标签」，写回时却把载荷里的
`Double` 直接赋给活参数的 `data`。形状只是数字要满足的一个条件，不是全部：一个 `dtype=f16`
的参数只能装 `f16` 表示得出的值，库里其它每一条写入路径（`from_data` / `from_owned` /
`set_at` / 优化器步进 / 运行统计）都过 `DType::cast_value`，只有检查点装载不过。

```
src   = 参数 [0.1, 0.2] 的 f32 模型        -> save_parameters
dst   = 参数 dtype=f16 的模块              -> load_parameters(dst, payload)
dst.p.dtype                                -> f16
dst.p.data                                 -> [0.1, 0.2]          （0.1 在 f16 里是 0.0999755859375）
save_parameters(dst)                       -> "data":[0.1, 0.2]   （f16 标签下的 f32 值）
再装进一个 f16 模块                         -> "data":[0.0999755859375, 0.199951171875]
```

不报错，而且损伤要晚一步才看得见：`f16` 标签下的 `0.1` 存出去、再装回来就被舍入，
于是「存 → 装 → 再存」不是不动点——同一份检查点每过一轮就变一次。0.1.220 起装载走
`target.dtype.cast_value`：载荷的 dtype 不必等于参数 dtype（`f32` 训练、`f16` 部署是常规用法，
对应 PyTorch 的 `copy_` 语义），但落进 `data` 的值一定是参数 dtype 表示得出的那个。

| 用例 | 断言 |
|---|---|
| 值落在参数 dtype 的值域内 | f32 的 0.1/0.2 装进 f16 参数后是 0.0999755859375 / 0.199951171875 |
| 存 → 装 → 再存是不动点 | 装载后的模块再存出的文档，与把它装进另一个同 dtype 模块再存出的文档逐字节相同 |

`nn/checkpoint_dtype_sprint71_wbtest.mbt`（2 条，用文件内自定义的 `F16Holder` 模块提供
非 `f32` 参数，因为库内置的层都只造 `f32` 参数）。

## 73. 性能门禁的稳定性本身是待修项：把"测不准"变成可判定的量

0.1.220 收尾时同一个 HEAD 连跑五次性能门禁只绿一次。失败全落在 native 侧的微秒级指标
（`ir execute (20 nodes)` 那轮实测在 0.0135–0.0257 ms 之间摆动，约 1.9 倍，而 PC-3 的
预算是 1.35 倍），同一份代码在旧 tag 的 worktree 上也复现——说明问题不在算子，在**测量**。

三处根因，逐条修：

| 根因 | 现象 | 改法 |
| --- | --- | --- |
| `cmd/bench` 的 `measure` 固定 5 次迭代、报**平均值** | 1 µs 的行只测 5 µs 总时长，一次调度抖动就翻倍；20 ms 的行 5 次已 100 ms，同一个固定次数伺候不了两端 | `plan_iterations` 按"一轮至少 20 ms"定迭代数（5–50000 次），重复 5 轮、**报最快一轮**；标定与热身都在计时区外 |
| 门禁对**比值**也取最小-of-N | 比值有下界，取最小等于把噪声单向翻译成"跌破承诺带"：`scaling softmax (native)` 三次 2.98×/3.88×/3.35×（真值 ~3.6×，承诺带 [3.0,7.5]），取最小必红 | PC-1/PC-2 的比值改**中位数**；绝对耗时仍取最小（"最快能跑多快"），但两侧 N 必须相同 |
| PC-3 用固定 1.35× 判 1.8× 噪声的行 | 噪声大于预算时，回归与抖动在数学上不可分 | 逐项阈值 = `max(1.35, 本次 max/min, 基线记录时的 max/min)`，天花板 2.0×；超天花板、"半数以上同时超预算"（整机降速）、"采样数与基线不一致"三种情况都判**不可判定**并指名原因 |

复跑的实测结论（同一份 HEAD，每轮 5 份 wasm + 5 份 native + memcheck）：

| 轮次 | PC-1 | PC-2 | PC-3 | 退出码 |
|---|---|---|---|---|
| ① | add 4.23/3.76×、matmul 5.71…7.54×、softmax 3.97/4.03× | 15 项，最差 2.16× | 62 项全在预算内 | 0 |
| ② | add 4.74/4.09×、softmax 4.46/4.43× | 15 项，最差 2.83× | 62 项，2 项按实测重复性放宽（最宽 1.54×） | 0 |
| ③ | add 3.99/4.64×、softmax 4.30/3.64× | 15 项，最差 2.42× | 62 项全在预算内 | 0 |

对照：采样 3 份、比值取最小、PC-3 固定 1.35× 的旧口径下，同样三轮里有两轮红
（PC-1.softmax.native 2.98×、PC-3 七项 1.39–1.86×）。改口径不放松承诺：`--record` 重录的
`docs/perf-baseline.json` 里，每一项的实测重复性写进 `noise` 字段，判定时**不会**比它更宽。

| 用例 | 断言 |
|---|---|
| 轮长跟着工作量走 | `plan_iterations(25 µs, 20 ms, 5, 50000) == 800`；`(4500 µs) == 5`（低于下限，取下限）；`(1 µs, 上限 20000) == 20000`（触上限） |
| 标定值不可用 | `0` / 负 / `NaN` 一律回落到上限（宁可把轮次拉长，也不缩短） |
| 噪声放宽但不淹没 | 11/13/16×（重复性 1.45×）→ 通过；20/21/22×（重复性 1.1×）→ 仍判违约；11/14/26×（重复性 2.36×）→ 超天花板，判不可判定 |
| 基线记录噪声被尊重 | 基线记 1.45×、本次三份贴得很近（1.04×）→ 阈值不收缩回 1.35× |
| 比值取中位数 | add 比值 2.10/4.10/4.30（带下界 2.5）→ 中位数通过；1.90/2.00/2.10 → 仍判违约 |
| 整机降速 | 12 个互不相关的内核同时 2× 慢 → 判"整机降速疑似"，走 §4 的 A/B，而不是逐个内核追 |
| 采样数不一致 | 基线 5 份、判定 1 份 → 拒判（最小-of-N 的左尾随 N 收缩，硬比会系统性偏红） |

`cmd/bench/metrics_wbtest.mbt`（2 条，`plan_iterations` 的四条分支与不可用标定的回落）、
`scripts/check_perf_commit.mjs --self-test`（14 例，含上表后六行）。

## 74. 裁剪在它唯一该起作用的地方失灵：`inf` 梯度被 `max_norm / (inf + 1e-6)` 变成 `NaN`

裁剪存在的理由是"把爆炸的一步救回来"。反向溢出时梯度里会出现 `inf`，于是全局范数是 `inf`，
`max_norm / (inf + 1e-6)` 是 `0`，而 `inf * 0 = NaN`：

```
w.grad = [inf, 1.0]，max_norm = 1.0
clip_grad_norm            -> 返回 norm = inf，梯度变成 [NaN, 0]
clip_grad_norm_per_param  -> 返回 norm = 1   （谎报：实际是 NaN）
```

三件事同时错：范数没被压进 `max_norm`（文档说的是"at most `max_norm`"）、同一张量里**有限的
那个元素被一起抹成 0**（`1.0 * 0 = 0`）、`per_param` 变体把这一项按 `max_norm` 记账，
返回值声称"已经裁到 1"。`NaN` 梯度倒是原样穿过（`NaN > max_norm` 为假），说明这套代码
本来就打算"非有限值不参与裁剪"，只是 `inf` 走了一条没被想到的路。

0.1.223 起两者都按同一条规则办：**非有限范数不缩放，如实返回 `inf`**，由调用方决定丢步、
清零还是终止。范数是 `inf` 这件事本身就是信号，不该被一个假的 `1` 盖住。

| 用例 | 断言 |
|---|---|
| 全局裁剪不毁掉邻居 | `[inf, 1.0]` 裁到 1.0：返回 `inf`，梯度仍是 `[inf, 1.0]`——`inf` 留着，`1.0` 不许变 0 |
| `per_param` 不谎报 | 同批 `[inf, 1.0]` 与 `[6, 8]`（范数 10）：合计报 `inf`（谎报会得 `sqrt(2)`），`[6,8]` 照旧裁成 `[0.6, 0.8]` |
| `NaN` 梯度原样穿过 | 返回 `NaN`，梯度仍是 `[NaN, 1.0]`（刻画既有行为，与上一条形成对照） |
| 有限梯度照旧裁 | `[6, 8]` 裁到 1.0 后 L2 ≤ 1 + 1e-6，且不是全零 |

`optim/clip_nonfinite_sprint73_wbtest.mbt`（4 条，其中 2 条在修之前失败：`[NaN, 0]` 与谎报的 `1`）。

**已知限制**：不缩放意味着，若调用方忽略返回值，下一步会写出 `±inf` 权重（此前是 `NaN`）。
两者都是毒，这一版选择了"不毁掉同一张量里还好的元素、不谎报成功"，并把判断交回调用方——
写进 `docs/limits.md` 的 §3 表格。

## 75. 驱动层把裁剪的返回值扔了：`ignore(clip_grad_norm(...))` 之后，爆炸批照样落地

0.1.222 修了裁剪**算出什么**，这一轮修裁剪**算出的数有没有人看**。四个训练驱动的每个批都是：

```moonbit
let norm = total_grad_norm(params)
if clip_norm > 0.0 {
  ignore(@optim.clip_grad_norm(params, clip_norm))   // 返回的范数被丢掉
}
optimizer.step()
```

`norm` 就是优化器即将应用的梯度大小。非有限时 `w - lr * inf` 是 `-inf`，此后每一步都在 `inf`
上走，训练再也回不来；`fit` 系列更远一层：`History::append` 拒绝非有限 loss，于是运行在**报账**
那一步死掉，离造成它的梯度隔着好几帧。

修法是把"接下来怎么办"变成显式入参，而不是驱动自己猜：

| `on_nonfinite` | 是否 step | 权重 | 该批是否进报告 |
|---|---|---|---|
| `Step`（默认） | 是 | 被污染 | 是 |
| `SkipBatch` | 否 | 逐位不动 | 否（`skipped` 计数） |
| `ZeroGrads` | 是 | 梯度按 0 处理 | 是 |

默认值保持 0.1.222 的行为，所以现有调用不会静默改变语义；要保护就得显式要。四个 epoch 驱动
（`train_epoch` / `train_epoch_accum` / `train_epoch_mse` / `train_epoch_mse_accum`）连同 11 个
`fit*` 包装都接受这个入参并原样透传，四个报告结构各自新增 `skipped`（区别于 `batches`：后者是
真正走过的步数，0.1.223 起不再等于批数）。

| 用例 | 断言 |
|---|---|
| 溢出批被丢弃 | `1e39` 输入（存储饱和成 `inf` → 梯度 `inf`）→ `batches=0`、`skipped=1`、`samples=0`、`loss=0`、权重仍 `1.0` |
| 默认仍照走 | 同一批不传入参 → `batches=1`、`skipped=0`、权重 `-inf`（这是"为什么要有这个入参"的记录） |
| 清零 | 同一批 `ZeroGrads` → `batches=1`、`samples=4`、`loss=inf`、权重仍 `1.0`（无动量时零梯度不动权重） |
| `NaN` 同样拦 | 交叉熵驱动、`inf` logits → `softmax` 得 `NaN` 梯度 → 同上被丢弃 |
| 累加按逻辑批整体丢 | `micro_batch=2` 时 `batches=0`、`skipped=1`、`slices=2`（前向发生过，步没走） |
| `fit` 不再死在报账处 | 同一模型直接 `fit` 抛错；`SkipBatch` 后 `length=1`、`loss_at(0)=0`、权重不动 |

`train/nonfinite_policy_sprint74_wbtest.mbt`（6 条）。反向对照：把 `norm_is_finite` 改成恒真，
6 条里 5 条立刻失败（剩下那条断言的是旧行为，本来该过）。

**代价**：`SkipBatch` 会跳过整整一批数据，`loss` 曲线因此出现"平的一段"；`ZeroGrads` 保留批次
统计但优化器状态（动量/二阶矩）照常衰减。两条都由调用方选，不由库默认。

> 上面这半句在 0.1.223 里**不成立**，见下一节：那一版的 `ZeroGrads` 走的是 `zero_grads`，梯度被
> 置空而不是归零，优化器整段跳过该参数，动量根本没有衰减。

## 76. 清零那一支调用的是"清空"（0.1.224）

`NonfiniteGrad::ZeroGrads` 的文档从 0.1.223 起就写着"零梯度走一步：无动量时权重不动，动量/二阶矩
照常衰减，与 PyTorch 先 `zero_grad` 再 `step` 一致"。但那一支的实现是：

```moonbit
// train/epoch_run.mbt:148、train/accum.mbt:241/506、train/regress.mbt:301（0.1.223）
ZeroGrads => @tensor.zero_grads(params)
```

`@tensor.zero_grads` 不是"把梯度填成 0"，它是**每批开头的复位**，做的是 `p.grad = None`
（`tensor/autograd.mbt:81`）。而所有优化器都把 `None` 读成"这个参数没参与这一批"，整段跳过：

```moonbit
match p.grad {
  None => ()          // 动量不衰减、weight decay 不应用、Adam 一阶/二阶矩不动
  Some(g) => { ... }
}
```

于是"零梯度走一步"实际变成"什么也没走"，而且比"没走"更糟——`SGD::step` 与 `Adam::step` 的第一行
都是 `self.steps = self.steps + 1`，`Adam` 还用 `t = steps` 算偏差修正：

| 优化器 | 0.1.223 的真实行为 | 文档说的 |
|---|---|---|
| `SGD(momentum=0.9)` | 权重逐位不动（`v` 冻结） | 动量为 `0.9v`，权重移动 `lr*0.9*v` |
| `SGD(weight_decay=0.1)` | 权重不动（L2 未应用） | 零梯度 + L2 仍是 `0 + wd*w`，权重要被拉向 0 |
| `Adam` | 权重不动、矩冻结，但 `t` **前进了一步** | 矩按 `beta1/beta2` 衰减后仍移动权重 |

第三行是真正难查的那种：一步"没发生"的步吃掉了偏差修正的下标，于是**下一次真实步**被一个不存在的
步修正过。

修法是把梯度**元素**清零，并让 `grad` 保持存在：`tensor/autograd.mbt` 新增
`Tensor::zero_grad_values`（原地填 0，`None` 仍保持 `None`），`train/nonfinite.mbt` 新增私有
`fill_zero_grads(params)` 在四处替换掉 `@tensor.zero_grads`。

| 用例（`train/zerograds_momentum_sprint75_wbtest.mbt`，4 条） | 断言 |
|---|---|
| 动量真的推动权重 | 真批（梯度 `0.5`）后 `w=0.5`；溢出批按 `ZeroGrads` → `w = 0.5 - 1*0.9*0.5 = 0.05`，且 `batches=1`、`skipped=0`（统计照记） |
| `SkipBatch` 对照 | 同一序列改 `SkipBatch` → `w` 仍是 `0.5`、`batches=0`、`skipped=1`（两个选项的差别在这里） |
| weight decay 仍生效 | `wd=0.1`、`lr=1`：`w: 1 → 0.4 → 0.36`（第二步是 `0 + 0.1*0.4`） |
| Adam 矩衰减且权重仍动 | 零梯度这一步 `w` 继续变小（`lr*m_hat/denom` 非零），`state_json` 变化 |

RED 记录：这 4 条先写、先在 0.1.223 上跑 → `Total tests: 210, passed: 207, failed: 3`（动量、weight
decay、Adam 三条红，`SkipBatch` 那条本就断言现状）。反向对照：把 `fill_zero_grads`
的函数体从 `p.zero_grad_values()` 改回 `p.zero_grad()` → 同样是这 3 条红
（`passed: 207, failed: 3`），改回即绿。

**边界**：`ZeroGrads` 与 PyTorch 仍有一处差别——PyTorch 的 `zero_grad` 是把梯度张量填 0，所以
`step` 一定走；这里 `zero_grad`（每批复位）是把梯度丢掉，只有本策略会填 0。想在别处复现这个语义，
用 `Tensor::zero_grad_values`，不要用 `zero_grads`。

## 77. 精度那一行没人量过（0.1.225）

`numerics` 里两条 docstring 各自写着一个精度数字，旁边的测试却只检查 `1.0e-6`、网格步长 `0.23`——
比声明的宽两个数量级，而且粗到能跨过最差点：

| 函数 | 原 docstring | 实测（`1e-3` 网格） | 最差点 | 真实倍数 |
|---|---|---|---|---|
| `approx_exp` | 相对误差 `~1.2e-7`，"f32 存储的分辨率" | `1.61e-7` | `x = -2.43` | 1.34× 声明的值；1.4× f32 的 `1.19e-7` |
| `fast_tanh` | 绝对误差 `~5e-8` | `6.20e-8` | `x = 0.52` | 1.24× |
| `fast_tanh`（引用 `fast_exp`） | "指数自身的 `~1e-13`" | `fast_exp` 实为 `9.4e-12` | `x = -595.76` | 差两个数量级 |
| `fast_exp` | `~1e-11` | `9.4e-12` | `x = -595.76` | 声明成立 |

三条声明里两条偏乐观、一条把同伴说好了两个数量级。数字本身不影响 `1e-4` 容差带（`docs/limits.md`
里的比较口径照样过），但**文档是别人校准的依据**：把 `approx_exp` 的误差说小 34%，等于让别人按一个
不存在的精度做设计。

修法不是改算法（多项式阶数、`0.25` 接缝都还是原样），而是把"愿望"换成"量出来的界"：

- `approx_exp`：`1.7e-7` 上限，注明实测 `1.61e-7 @ x=-2.43`；
- `fast_tanh`：`6.5e-8` 上限，注明实测 `6.20e-8 @ x=0.52`，并写清接缝以下只有 `5.2e-11`（所以是
  指数分支在定界）；
- `fast_tanh` 引用的那句改成 `fast_exp` 自己的 `1e-11`（实测 `9.4e-12`）；
- `fast_exp` 的 `~1e-11` 换成 `1e-11` 上限 + 实测值 + 由哪条测试托住。

新的 `numerics/precision_bounds_sprint76_wbtest.mbt`（4 项）把这三条界都钉住，断言值等于 docstring
里的数，所以文档不能再自己漂走：

| 用例 | 断言 |
|---|---|
| `approx_exp` | `[-80, 0]` 与 `[0, 20]` 上 `1e-3` 网格的最大相对误差 ≤ `1.7e-7` |
| `fast_tanh` | `[0, 0.25]`（步长 `1e-5`）与 `[0.25, 20]`（步长 `1e-3`）的最大绝对误差 ≤ `6.5e-8` |
| `fast_exp` | `[-700, 700]` 上 `1e-2` 网格的最大相对误差 ≤ `1e-11` |
| 接缝 | `0.25 ± 1e-12` 两侧互差与各自对参考值的差都 < `6.5e-8` |

RED：这 4 条先按**原 docstring 的数**写 → `Total tests: 16, passed: 14, failed: 2`（两条精度断言红，
接缝与 `fast_exp` 绿——这正是"三条里两条错"的实测）。

顺带关掉一个 nit：`numerics/tanh.mbt` 首段 docstring 里有个字面 `\n` 文本残留（0.1.214 就记下了），
本轮随这段重写一起清掉。

## 78. 两个方差只算了一个（0.1.226）

`BatchNorm2d` 每一步要算两个方差，它们看起来是同一个数，其实不是：

- **归一化**用的方差除以 `count`（有偏）：被归一化的这一批就是这一步的总体，除以 `count - 1` 会让
  输出取决于这批里恰好有几个样本；
- **滑动估计** `running_var` 要的是总体方差的无偏估计，除以 `count - 1`——参考实现
  `torch.nn.BatchNorm2d` 的文档原话是 "the running estimates are computed using the unbiased
  variance estimate"。

`nn/norm.mbt::update_running` 只算了一个数（`accs / count`），两处共用。后果不是四舍五入级别：
`eval` 态按 `sqrt(running_var + eps)` 归一化，所以每个 eval 激活相对训练态被放大
`sqrt(count / (count - 1))`——`count = 2` 时 41%，`count = 16` 时 3.3%，`count = 256` 时 0.2%。
评估批次小的时候，模型等于被另一个统计量归一化了，而 API 里没有一点提示。

第二半是 `count == 1`：`count - 1` 为 0，无偏估计不存在（`0 / 0`）。原来把有偏的 `0` 折进去，等于
用一个样本断言"这个通道没有散布"，并且把 `running_var` 往 0 拖——正是让 eval 激活爆掉的方向。
参考实现在这种情况下直接拒收整批；这里保留前向，但只折均值、不动方差。

| 用例 | 断言 |
|---|---|
| 无偏口径 | `[3, 5]`（`count=2`，有偏 1.0）→ `running_mean = 4`、`running_var = 2.0` |
| eval 分母 | 同一批之后 `train(false)`：`(3-4)/sqrt(2)`、`(5-4)/sqrt(2)`，即 `∓0.7071` |
| momentum 混 | 旧值 1.0、`momentum=0.5`、无偏 2.0 → `1.5`（有偏会得 1.0） |
| `count == 1` | 输入 `[7]`、`momentum=1.0`：均值折成 7，`running_var` 保持 1.0（原来会被写成 0） |
| 两个读数确实不同 | `[1,2,3,4]`：无偏 `5/3`，与有偏 `1.25` 差 > 0.1 |

RED 记录：这 5 条先写、先在 0.1.225 上跑 → `Total tests: 142, passed: 137, failed: 5`，每条都报出
的是**具体的错数**（`[1] != [2]`、`[0] != [1]`、`[1] != [1.5]`）。改完实现后有 4 条既有用例跟着红，
它们把旧语义分别钉在 `nn/nn_wbtest.mbt`（`5.25`）、`nn/norm_eval_sprint14_wbtest.mbt`（`2.5`/`3.25`、
`(2/3)^0.5` 的分母）、`nn/batchnorm1d_wbtest.mbt`（`channel_stats` 只给有偏读数）——按新口径逐条改到
无偏值（`6.0`、`4.5`/`6.25`、分母 1.0、`channel_stats(unbiased=)` 双读数），这是本轮唯一"改别人断言"
的地方，理由与 S70 的 `copy` 同构：被钉住的是错误语义。

**边界**：`ops.batch_norm`（前向归一化）仍用有偏方差，`LayerNorm` 不变；`BatchNorm1d` 走的是
`BatchNorm2d` 的同一个 `update_running`，所以一并修好。

## 79. 快照说的是形状，查的是元素个数（0.1.227）

`BestWeights` 和 `ParameterAnchor` 两处 docstring 各自写着同一句话：回写前先查参数**形状**，
"否则另一个形状的模型快照会被写到恰好对上的那片内存里"。两处代码查的都是 `numel`。

元素个数不是形状。`[2, 3]` 与 `[3, 2]` 都装六个值，所以一个转置过的模型能通过检查，拿到一份
**按错的顺序铺进去的**参数：大小对、dtype 对、含义错。`ParameterAnchor::matches` 也一样——它正是
`RateSweep` 用来问"这个起点还能不能放回去"的那句问话，对转置模型答"能"。

第二半是写回本身不走 `DType::cast_value`。快照里存的是 `Double`，回写直接赋值给 `data[j]`。同一
形状跨 dtype 的交接（`f32` 训练、`f16` 部署）因此会把 `0.1` 写进 `f16` 参数——那个 dtype 表示不了
它，下一次存盘/读盘就变成 `0.0999755859375`。这正是 S71 给 `load_parameters` 立的规矩（"dtype
装不下的值不许进缓冲"），只是这两条路当时被评估为"快照值本来就来自同一批参数，惰性"，而跨 dtype
交接让它变成可达。

| 用例 | 断言 |
|---|---|
| 转置的张量 | `[2,3]` 快照 → `[3,2]` 参数：`InvalidArgument: best snapshot tensor 0 is [2, 3] but the parameter is [3, 2]`，且目标缓冲仍是全 0（拒绝发生在散播之前） |
| anchor 的同一句 | `[2,3]` → `[3,2]`：`anchor tensor 0 is [2, 3] but the model is [3, 2]`；`matches` 同时答 `false` |
| 跨 dtype 回写 | `f32` 快照 `0.1` → `f16` 参数：落地值为 `0.0999755859375`（不止 `BestWeights`，anchor 同） |
| 同形状仍逐位相等 | 同形状回写后目标与源 `==`（不比字面量：字面量 `0.1` 是 f64，`from_data` 存的是它的 f32 邻居） |

RED 记录：这 4 条先写、先在 0.1.226 上跑 → `Total tests: 214, passed: 211, failed: 3`（第 4 条是
对照，第一次自己也红，因为断言写成了 `== 0.1` 这个字面量而不是读回来的源值——测试自己的前提错，
改法是比源值，不是改实现）。修完 `train/sweep_guard_sprint46_wbtest.mbt` 里一句旧消息跟着改：
`anchor tensor 0 covers 4 values but the model has 6` → `anchor tensor 0 is [2, 2] but the model is [3, 2]`
（拒绝行为没变，只是句子开始说形状）。

**边界**：`BestWeights`/`ParameterAnchor` 的字段由 `sizes : Array[Int32]` 改为
`shapes : Array[Array[Int32]]`（公开结构体字段，0.x 内的接口变化，已写进 CHANGELOG）；快照里存的是
形状的私有副本，调用方之后改 `Tensor::shape` 的数组不会影响快照。`nn/embedding.mbt` 的
`load_table` 仍是同一族里未修的第三处（`Embedding::new` 没有 dtype 参数，当前不可达）。

## 80. 标签是 3.5 时它选了第 3 类（0.1.228）

`cross_entropy` 与 `nll_loss` 从目标缓冲里取类别下标，取法是 `target.data[i].to_int()`，然后对**截断后的
整数**做范围检查。`to_int` 向零截断，于是：

| 目标值 | 截断后 | 范围检查 | 结果 |
|---|---|---|---|
| `1.5` | `1` | 过 | 用第 1 类算损失，没有任何提示 |
| `-0.5` | `0` | **过** | 用第 0 类算损失——一个越界标签被读成了合法类别 |
| `NaN` | `0` | **过** | 同上 |

`-0.5` 那一行是这一轮的题目：它同时越界又非整数，但检查跑在截断之后，`cls < 0` 看到的是 `0`。一个标签
偏移半格的 bug（CSV 的浮点列直接当标签、`mean` 出来的目标、缩放过头的 one-hot）会因此训练得"看起来
正常"：损失曲线平滑、准确率不高不低，没有任何一处报错。

这不是新立的规矩。`ops/embed.mbt` 与 `ops/gather.mbt` 早就在同一件事上拒收：

> an index tensor holds integers. `to_int` alone truncates 3.5 to 3 and maps NaN to 0, which reads a
> real row on an id that names no row at all.

两个损失函数是同一类下标，却没有这句话。修法是共用一个小函数 `class_index(raw, classes, what)`：
先判 `raw != raw.floor()`（整性，`InvalidArgument`），再判 `0 <= raw < classes`（范围，`IndexOutOfBounds`），
两次都拿**原值**比，最后才 `to_int`。两处前向与两处反向闭包共用一份校验过的 `idx` 数组，所以
"前向校验、反向再读一次目标"这条路上不会出现第二份判断。

| 用例 | 断言 |
|---|---|
| 分数目标 | `cross_entropy` 对 `1.5` → `InvalidArgument: cross_entropy target class 1.5 is not an integer` |
| 负分数目标 | 对 `-0.5` → `... target class -0.5 is not an integer`（改动前返回第 0 类的 1.4076，不报错） |
| `nll_loss` 同一句 | `2.5` 与 `-0.25` 各自报错，前缀是自己的名字 |
| `NaN` 目标 | `... target class NaN is not an integer`（不被读成第 0 类） |
| 整数目标照旧 | `f32` 的 `[1.0]` 与 `I32` 的 `[1.0]` 得到同一个数（`1.407606…`，损失跟 logits 的 dtype 走，故用 1e-6 容差比），越界的 `5.0` 仍是旧句子 `target class 5 outside [0, 3)` |

RED 记录：5 条先写、先在 0.1.227 上跑 → `Total tests: 221, passed: 217, failed: 4`。第 5 条（整数目标照旧）
第一次自己也红：手写的解析值 `1.4076059644443801` 是 f64，而损失按 logits 的 `f32` dtype 落地为
`1.4076060056686401`——改成"两条路径相互比较 + 1e-6 容差对解析值"才是它该断言的东西。实现落地后又有
两条红，因为 `-0.5` 先撞整性检查、句子是 "is not an integer" 而不是 "outside"：整性先判是 `embed`/`gather`
的既有次序（先问"这是不是下标"，再问"这个下标有没有越界"），改的是断言文字、不是断言强度。

**边界**：`train/epoch_run.mbt` 的 `targets_i32`、`train/metrics.mbt::accuracy`、`train/topk.mbt::top_k_accuracy`
仍在用 `to_int` 读标签。驱动路径上标签会先在损失里被校验，但这三处独立调用时口径仍与损失不同，已记进
台账等下一轮修（要先决定 `class_index` 是公开出去还是各包各留一份）。

## 81. 指标把 -0.5 算成一次命中（0.1.229）

上一节把损失函数的类别下标改成了"先判整性再判范围"，同一节末尾留了一句边界：`train` 侧三个读者
（`accuracy`、`top_k_accuracy`、`confusion_matrix`）仍在 `to_int` 直读。这一轮修的就是它。

三个读者各自取标签的方式一样：`target.data[i].to_int()`。`to_int` 向零截断，而指标做的是**相等比较**：

```
accuracy([0], [-0.5])          → 1.0        -0.5 截断成 0，正好等于预测的 0：算一次命中
accuracy([0], [1.5])           → 0.0        1.5 截断成 1，与预测不符：算一次未中
top_k_accuracy([[0,1],…], [-0.25]) → 命中      -0.25 截断成 0
```

损失那边同一个标签会报错，所以这里看起来"迟早会被上游挡住"。可达性要分开算：

| 入口 | 前面有没有损失 | 分数标签能否走到指标 |
|---|---|---|
| `fit` / `evaluate` / 累积驱动 | 有，同一批标签先算 loss | 走不到：`cross_entropy` 会先拒收 |
| `confusion_matrix(logits, targets, C)` | **没有**，它只读 logits | 走得到 |

`confusion_matrix` 是真正可达的那一个，而且错得更难看：`-0.5` 被归进第 0 行，配上一个"总猜第 0 类"的模型，
混淆矩阵看上去预测正确、`accuracy` 看上去是 1.0。这也是为什么这一轮不改 `targets_i32`——它的三个调用者
都在损失之后，改了只是多一次判断；给它补的是注释，说明"为什么这里可以直读"。

修法是在 `train` 包内加一个私有助手（同包跨文件可见），而不是把 `ops.class_index` 公开出去：

```
fn whole_class(raw : Double, what : String) -> Int32 raise @core.TorchError
```

只判两件事：`raw != raw.floor()` → `InvalidArgument "<what> target class <raw> is not an integer"`，
以及 `raw > 2147483647.0` → `IndexOutOfBounds ...`（防御性，`to_int` 对超出 `Int32` 的整数值会给出无意义的结果）。
**范围不在这里判**：`accuracy` 不知道有几个类别，`confusion_matrix` 知道，它本来就有
`target class ... outside [0, C)` 的守卫，而且被 S44 的测试钉住（不能对负整数另报一句）。

| 用例 | 断言 |
|---|---|
| `accuracy` 的 `-0.5` | `InvalidArgument: accuracy target class -0.5 is not an integer`（改动前返回 `1.0`） |
| `accuracy` 的 `1.5` | 同一句、前缀 `accuracy` |
| `top_k_accuracy` 的 `-0.25` | `InvalidArgument: top_k_accuracy target class -0.25 is not an integer` |
| `confusion_matrix` 的 `-0.5` | `InvalidArgument: confusion_matrix target class -0.5 is not an integer` |
| 整数标签照旧 | `accuracy([1,0,0,1],[1,0,1,1]) = 0.75`、`accuracy_of_logits` 同一组 0.75、`top_k_accuracy` 1.0、`dtype=I32` 的同一组仍是 0.75 |

RED 记录：5 条先写、先在 0.1.228 上跑 → `Total tests: 219, passed: 215, failed: 4`，四条红全是
"没报错"（返回 `""` 而断言要的是那句话），不是算错值——这正是这类缺陷的形状：它不抛错，只是把结果算高了。

**边界**：`whole_class` 只在 `train` 包内可见；`ops.class_index` 仍不公开（它要类别上界，`accuracy` 没有）。
`epoch_run.mbt::targets_i32` 保留直读，注释写明"三个调用者都已在损失里校验同一批标签"。

## 82. 空批次把 NaN 折进运行均值（0.1.230）

`BatchNorm2d::update_running` 把每通道的和除以 `count = N * H * W` 折进滑动统计。空批的
`count` 是 `0`，而 `0.0 / 0.0` 是 `NaN`——不是"什么都没有"，也不是 `0`，是一个会一路走完动量混合的数：

```
running_mean[c] = cast_value((1 - momentum) * running_mean[c] + momentum * NaN)   →   NaN
```

`cast_value(NaN)` 对每个 dtype 都仍是 `NaN`，所以这是一次单向注入：只要有一批空数据走过，
这个层的 `running_mean` 在本进程剩下的生命里都是 `NaN`。而 `running_var` 一点没动（`count > 1`
那一支根本不会进），于是层里并排放着"合理的方差"和"不是数的均值"；`eval` 模式两个都读，
每个激活都被归一化成 `NaN`。

为什么训练那一步不报错：`ops/batch_norm` 对 `N = 0` 只查了秩和 `gamma`/`beta` 的长度，没查样本数，
`per_channel` 为 0 时算出的 `NaN` 只落在空的输出缓冲里（`numel == 0`，一处也没写），所以前向"成功"
返回一个空张量。症状因此延后到下一次 eval 才出现。

空批不罕见：数据加载器的尾块为空、过滤掉全部行、序列模型拿到 `[N, C, 0, W]`。

这和 S77 修的是同一句话的下一格：**一个样本钉住均值、钉不住散布，所以 `count == 1` 只折均值；
零个样本什么都钉不住，所以 `count == 0` 一个都不折。** `hw == 0` 是同一件空，只是从另一个因子进去。

| 用例 | 断言 |
|---|---|
| 空批不动统计 | `apply(zeros([0,1,1,2]))` 之后 `running_mean = [0.0]`、`running_var = [1.0]`（改动前是 `[NaN]`） |
| 空批不污染之后的 eval | 先折一个真批（均值 2、无偏方差 2），再走一个空批，`eval` 对 `[1,3]` 仍给 `±1/√2` |
| `H = 0` 同一件空 | `[1,1,0,2]` 同样 `count == 0`，同样一个都不折 |
| 非空批照旧 | `[1,3]` 在 `momentum = 1.0` 下折出均值 2、方差 2（守卫不是一刀切） |

RED 记录：4 条先写、先在 0.1.229 上跑 → `Total tests: 146, passed: 143, failed: 3`，三条红分别是
`[NaN] != [0]`（两次）与 eval 那条的 `false is not true`；第 4 条对照是绿的。

**边界**：`update_running` 是 `pub`，单独调用时传 rank < 4 的张量仍会越界读取 `shape[3]`（既有行为，
本轮未改，属调用方契约）。已经被污染过的 `running_mean` 无法自愈——本轮保证的是不再产生新的污染。

## 83. 两个超参没有值域（0.1.231）

上一轮挡住的是从**数据**进来的 `NaN`：空批的 `0.0 / 0.0`。同一个数还能从**参数**进来，而且更早一步——
`BatchNorm2d::new(num_features, eps, momentum)` 两个超参一个都没查值域，于是每一批都按一个不成立的系数
折统计。

`momentum` 是 `(1 - m) * old + m * new` 的系数，所以 `m` 出了 `[0, 1]` 就从"滑动平均"变成"滑动外推"。
在 0.1.230 上实测（`[1,3]` 折一次、`[5,5]` 再折一次、`[1,1]` 第三次）：

| `momentum` | 三次折入后的 `running_mean` | 说明 |
|---|---|---|
| `2.0` | `4.0` → `6.0` → `-4.0` | `-old + 2 * new`：超调、变号、持续发散 |
| `-0.5` | `-1.0` | 指向数据的反方向，一个批次里从未出现过的均值 |
| `NaN` | `NaN` | 一步注入，正是上一轮在数据侧关掉的那条单向污染 |

`eps` 是根号下的加数（`sqrt(running_var + eps)`）。`eps = -1.0` 时 `running_var = 1` 让根号变成虚数，
`ops.sqrt` 如实报 `NaN`（它把 `x < 0` 判为域错误，而不是回到 `0`），`eval` 于是零除零、整层输出 `NaN`；
`eps = NaN` 通过分母直接做到同一件事。

两者的共同点是：**问题不在某一批数据，而在层的整个生命周期**。每一批都读这个数，所以"等第一批出错再说"
等于让每一批都出错一次。

| 用例 | 断言 |
|---|---|
| `momentum = 1.5` / `-0.1` / `NaN` | `InvalidArgument: BatchNorm2d momentum must be in [0, 1], got <值>` |
| `eps = -1` / `NaN` | `InvalidArgument: BatchNorm2d eps must be non-negative, got <值>` |
| `BatchNorm1d` 的两个入口 | 同一句（它委托给 `BatchNorm2d::new`，错误前缀是内层的名字） |
| 闭区间仍可用 | `momentum = 0` 冻结（`running_mean` 仍 0.0）、`momentum = 1` 直接替换（2.0 / 2.0）、`eps = 0.0` 照旧（三轮测试靠它钉精确算术）、默认值 `1e-5` / `0.1` |

RED 记录：6 条先写、先在 0.1.230 上跑 → `Total tests: 153, passed: 147, failed: 6`，六条全是"没报错"（返回 `""`）。

**边界**：`eps = 0.0` 是有意保留的合法值（它是下溢护栏，不是必需项，参考实现也接受）。`LayerNorm::new`
与 `GroupNorm::new` 的 `eps` 仍是同一件事的未修处（半径要各自补一条用例），已记台账。`num_features = 0`
不受影响：空通道是既有的合法形状（`zeros([0])` 照旧允许）。

## 84. 校验的写法本身会漏掉 NaN（0.1.232）

0.1.231 挡住了 `BatchNorm2d` 的两个超参，用的是 `!(x >= lo && x <= hi)`。回头用同一把尺子量优化器包，
发现那里所有区间判断都写成「越界才报错」：`if lr <= 0.0`、`if momentum < 0.0 || momentum >= 1.0`。
**`NaN` 与任何数的比较都是 `false`**，所以这些判断对它一律不成立、一律放过：

```
SGD::new(ps, 0.1, momentum = 0.0 / 0.0)      // 构造成功
step()                                        // v = 0.9 * 0 + NaN * g = NaN
                                              // p = p - lr * v          = NaN
```

一步就够了，而且之后每一步都是 `NaN`——与上一轮 `BatchNorm2d` 的 `momentum = NaN` 是同一条单向污染，
区别只在于这次它穿过的是一段**已经写了校验**的代码。

同一形态在本包里出现 12 次：`SGD::new` 的 `lr` 与 `momentum`、`SGD::set_learning_rate`、
`clip_grad_norm` / `clip_grad_norm_per_param` / `clip_grad_value` 的上限、`RMSprop::new` 的五条边界与它的
`set_learning_rate`、`Adam::new` 的 `lr` 与 `betas`、`adamw` 的 `lr`、`Adam::set_learning_rate`。
另外 `Adam` 有两条**根本没查**：`eps` 与 `weight_decay`。

| 用例 | 断言 |
|---|---|
| `SGD::new(ps, NaN)` / `set_learning_rate(NaN)` | `SGD learning rate must be positive`，且失败的 setter 不改动 `learning_rate()` |
| `SGD::new(ps, 0.1, momentum=NaN)` | `SGD momentum must be in [0, 1)` |
| `RMSprop::new` 的 `lr`/`alpha`/`eps`/`weight_decay`/`momentum` 逐个给 `NaN` | 各自的五句话；`set_learning_rate(NaN)` 同理且不改动活值 |
| `Adam::new(lr=NaN)`、`beta1=NaN`、`beta2=NaN` | `Adam learning rate must be positive` / `Adam betas must be in [0, 1)` |
| `Adam::new(eps=-1)`、`eps=NaN` | `Adam epsilon must be positive`（此前不查） |
| `Adam::new(weight_decay=-0.5)`、`adamw(weight_decay=NaN)` | `Adam weight decay must not be negative` / `AdamW ...`（此前不查） |
| `adamw(beta1=1.0)`、`adamw(eps=-1)` | `AdamW betas must be in [0, 1)` / `AdamW epsilon must be positive`（`adamw` 此前只查学习率） |
| 裁剪上限 `NaN` | `clip_grad_norm requires a positive max_norm` / `clip_grad_value requires a positive max_value` |
| 合法值仍构造 | `momentum = 0.0` 与 `0.9`、`lr = 0.01`、默认 `eps` / `weight_decay` 全部照旧 |

RED 记录：6 条先写（其中一条把 5 个 `NaN` 逐个走一遍），0.1.231 上 `Total tests: 133, passed: 128, failed: 5`，
五条全是 `"no error"`——门禁看不出问题，因为从来没有一个用例把 `NaN` 送进构造函数。

修法只有形态：**把「越界才报错」写成「在区间内才放行」**，`!(x > 0.0)`、`!(m >= 0.0 && m < 1.0)`。
区间本身一个都没动（`momentum = 1.0` 仍在外面，`eps = 0` 仍被 RMSprop 拒），所以既有用例全部照旧。

**边界**：`optim/` 之外还有同一形态（`nn/dropout.mbt` 的 `p`、`scheduler.mbt` 的 `base`/`gamma`、
`plateau.mbt` 的 `factor`、`groups.mbt` 的 `scale`、`tensor/create.mbt` 的 `step`、`early_stop.mbt` 的
`min_delta`），本轮不扩半径，已记台账作下一格。`lr = +inf` 仍被接受：它"是正的"，语义没变，只是加了
NaN 与 ≤0 的拒绝。

## 85. 同一形态的剩余六处（0.1.233）

上一轮把优化器包的 12 处判断改成正向形式，并在同一节末尾记了"包外还有同一形态"。本轮就做这六处。
它们的共同点是：**校验写了、形状也对，但方向反了**——写成「越界才报错」，而 `NaN` 与任何数比较都是 `false`，
于是它从每一条判断边上走过去。

最有价值的一处不是"多一步 `NaN`"，而是**静默的空结果**：

```
arange(0.0, 10.0, step = 0.0 / 0.0).shape()    // [0]
```

`step <= 0.0` 为假 → 通过校验；`ceil((10 - 0) / NaN)` 得 `NaN`，`NaN.to_int()` 得 `0`，`count = 0`。
返回的空张量与"`start == end` 本来就空"完全无法区分，调用方拿不到任何信号。（上一轮台账里这条
写的是"死循环风险"，实测是静默返回空——先看事实再动手，这一条自己纠正了自己。）

其余五处是单向污染：`Dropout::new(NaN)` 让遮罩比较 `rand >= NaN` 恒假、整层静默全丢弃；
`StepLR` / `ExponentialLR` / `CosineAnnealingLR` / `LinearWarmup` / `WarmupCosineLR` 的 `base` 与 `gamma`
让之后每次调度把学习率乘成 `NaN`；`ReduceLROnPlateau` 的 `base` / `factor` 同；`uniform_lr_scale` /
`grouped_lr_scale` / `lr_scale_or_ones` 的缩放让整组参数一步污染；`EarlyStopping::new(min_delta = NaN)`
让 `loss < best - NaN` 恒假——停止器永不触发，也永不说原因。

| 用例 | 断言 |
|---|---|
| `Dropout::new(NaN)` | `dropout probability must be in [0, 1)`；`p = 0.0` 仍构造、`p = 1.0` 仍被拒 |
| 五个调度器的 `base = NaN`、两个 `gamma = NaN` | 各自的 `... base learning rate must be positive` / `... gamma must be in (0, 1]`；`gamma = 1.0` 仍构造 |
| `ReduceLROnPlateau::new(base=NaN)` / `factor=NaN` | `plateau base learning rate must be positive` / `plateau factor must be in (0, 1)`；`factor = 0.1` 仍构造 |
| `uniform_lr_scale(ps, NaN)` / `grouped_lr_scale(..., NaN)` | `lr_scale entries must be positive, got NaN` |
| `EarlyStopping::new(min_delta = NaN)` | `early stopping min_delta must not be negative, got NaN`；`min_delta = 0.0` 仍合法且 `patience = 2` 的计数照旧 |
| `arange(0, 10, NaN)` | `arange step must be positive`；`arange(0, 10, 2)` 仍给 5 个元素、`data[4] = 8.0`，`arange(0, 0)` 仍给空 |

RED 记录：4 个新文件、11 项（7 条真红 + 4 条对照），`moon test --target wasm` 是
`Total tests: 1169, passed: 1162, failed: 7`，红的全部是 `""` 或 `"no error"` 而期望各自那句话。

修法仍是形态，端点和文案一处没动。`groups.mbt` 那次批量替换踩了个小坑：2 空格缩进的
`  if scale <= 0.0 {` 是 4 空格缩进的 `    if scale <= 0.0 {` 的子串，脚本数到 2 处而期望 1 处、整条判失败，
于是留了一处没改；补丁按块精确补上后全量转绿。

**边界**：`arange` 的 `start = NaN` 与 `step = +inf` 仍静默返回空——参考实现（PyTorch）对它们也不报错，
本轮不擅自加严，留作单独决定。`nn/embedding.mbt` 的 `load_table` 仍是同族唯一的写入点，要等 `Embedding`
有 dtype 构造入口才能一起收口。

## 86. 两个归一化层的 eps 没有值域（0.1.234）

0.1.231 给 `BatchNorm2d` 的 `momentum` / `eps` 加了值域，0.1.232 把判断的形状改成正向形式，
0.1.233 收掉了包外六处——但 `LayerNorm` 与 `GroupNorm` 的 `eps` 一直没人查。它们的 `eps` 也进
`sqrt(variance + eps)`，所以后果与 BatchNorm 同族，只是少了 running buffer 那一层：

| `eps` | `LayerNorm` 常量行 | `LayerNorm` `[[1,2,3],[4,5,6]]` | `GroupNorm` `[1,2,2,2]` |
|---|---|---|---|
| `0.0` | 全 `NaN`（有意：`0/0`） | `-1.2247, 0, 1.2247` | `-1, -1, 1, 1, …` |
| `-1` | 全 `NaN` | 全 `NaN`（方差 0.667 < 1，根号下为负） | 全 `NaN` |
| `NaN` | 全 `NaN` | 全 `NaN` | 全 `NaN` |
| `+inf` | 全 `0` | 全 `0` | 全 `0` |
| `-inf` | 全 `NaN` | 全 `NaN` | 全 `NaN` |

三件事值得分开记：

1. **`-1` 不是「只在常量行炸」。** 只要某行方差小于 1（归一化层里是常态：`[[1,2,3]]` 的方差是
   `0.667`），`sqrt(var - 1)` 就是开负数，整行变 `NaN`。判据不能写成「只有退化输入才受影响」。
2. **`+inf` 是最安静的。** 输出是六个有限的 `0`，没有 `NaN` 也没有异常——下游看到的是「这层把输入
   抹平了」。在数值库里，这种「看起来健康的错值」比 `NaN` 更难追，与 0.1.233 `arange` 的静默空张量同型。
3. **`LayerNorm::new(0)` 能建出来。** `gamma.numel() = 0`，`apply` 必然 `ShapeMismatch`——错误在离
   配置地点很远的地方才出现。负数则靠 `ones([-1])` 报 `negative dimension in shape`，那是「形状写错」
   的口径，不是「层配置写错」。

修法两条：`!(eps >= 0.0)`（同时拒 `NaN` 与负数，`0.0` 保留）与 `normalized_shape < 1` 的拒绝；
`GroupNorm` 只加 `eps` 一条（它的 `groups` / `channels` 早有校验）。

| 用例 | 断言 |
|---|---|
| `LayerNorm::new(3, eps = NaN)` / `(eps = -1)` | 两条都 `LayerNorm epsilon must not be negative, got …` |
| `LayerNorm::new(0)` / `(-1)` | `LayerNorm needs a positive normalized_shape, got …` |
| `GroupNorm::new(1, 2, eps = NaN)` / `(eps = -1)` | `GroupNorm epsilon must not be negative, got …` |
| 对照 | `eps = 0.0` 仍给出探针实测的 `-1.2247447967529297` / `-1`；`GroupNorm` 默认 `1e-5` 仍给出 `-0.9999799728393555` |

RED 记录：3 条用例用「先收集再断言」的写法，0.1.233 上 `Total tests: 159, passed: 156, failed: 3`，
三条的差异全是 `["", ""]`——两个值都没被拒，一次就看到了全部漏洞。GREEN 后 `159/159`，全量 `1173/1173`。

**边界**：`eps = +inf` 仍被接受（与 `BatchNorm2d` 口径一致，`!(eps >= 0.0)` 放行 `+inf`），它在两个
归一化层里会让输出静默全 0，已记台账作单独决定。`ops.layer_norm` / `ops.batch_norm` 的 `eps~` 参数
本身仍不校验——它们是算子层入口，本轮不扩半径。

## 87. eps 的上界也是边界（0.1.235）

0.1.231 给 `BatchNorm2d` 定了 `eps >= 0`，0.1.234 给 `LayerNorm` / `GroupNorm` 补齐同一条。三次都只看了
**下界**。上界看起来"没有"——`+inf` 不就是最大的 eps 吗？实测不是：

```
BatchNorm2d::new(2, eps = 1.0 / 0.0)
  apply([[1,1,2,2],[1,1,2,2]] as [1,2,2,2])
    train out    = [0, 0, 0, 0, 0, 0, 0, 0]
    running_mean = [0.15, 0.15]         // 正确的统计
    running_var  = [0.9333, 0.9333]     // 正确的统计
    eval  out    = [0, 0, 0, 0, 0, 0, 0, 0]
```

这一处比 `NaN` 和负值都更值得记，因为它**什么都没有污染**：running buffers 是准确的、没有 `NaN`、没有
异常、`loss` 也不会烂，只有这一层的输出被 `sqrt(var + inf) = inf` 除成了全 0。排障时看 buffers 会以为层是
健康的。`LayerNorm` / `GroupNorm` 在 0.1.234 的探针里也是同样的全 0（`eps = +inf → 全 0`）。

判据改成「有限非负」：`!(eps >= 0.0 && eps < 1.0 / 0.0)`。三档一起挡——`NaN`（比较为假）、负值、`+inf`
（`inf < inf` 为假）——而 `0.0` 与所有有限非负值仍合法。

| 用例 | 断言 |
|---|---|
| `BatchNorm2d::new(2, eps=inf)` | `BatchNorm2d eps must be finite and non-negative, got Infinity` |
| `BatchNorm1d::new(2, eps=inf)` | 同一句（`BatchNorm1d` 委托 `BatchNorm2d`，报内层消息） |
| `LayerNorm::new(3, eps=inf)` / `GroupNorm::new(1, 2, eps=inf)` | 各自的 `... must be finite and non-negative, got Infinity` |
| 对照 | `eps = 0.0`、`1e-12`、`1e-3` 仍能构造；`BatchNorm2d(eps=0.0, momentum=0.0)` 的一批仍给出 `-1, 1` |

RED 记录：收集式断言一次看到 `["", "", "", ""]`——四处都放行 `+inf`。GREEN 后 `161/161`、全量 `1175/1175`。

**连带改文案**：三条消息从 `must be non-negative` / `must not be negative` 统一成
`must be finite and non-negative`，因为它们现在确实管三档。两处既有测试的断言随之更新
（`batchnorm_params_sprint82_wbtest.mbt` 三条、`norm_eps_sprint85_wbtest.mbt` 四条），断言变严不变松。

**边界**：`ops.batch_norm` / `ops.layer_norm` 的 `eps~` 参数仍不校验（直接调 ops 可绕过 `nn` 层），这是
台账里那条 open 的剩余部分，本轮仍未扩半径。

## 88. ops 的两个归一化入口是 eps 的最后一道门（0.1.236）

前四轮把 `eps` 的值域一层层收口：0.1.231 的 `BatchNorm2d`、0.1.234 的 `LayerNorm` / `GroupNorm`、
0.1.235 的「有限非负」。但 `ops.layer_norm` 与 `ops.batch_norm` 自己收 `eps~` 参数，**一处都没查**——
`nn` 层的构造判据保护不到直接调 ops 的路径，而这两个函数是公开 API。

探针（`[1,2,3,4,5,6]` as `[2,3]`；`[1,2,2,2]` 走 `batch_norm`）：

| `eps` | `ops.layer_norm` | `ops.batch_norm` |
|---|---|---|
| `0.0` | `-1.2247, 0, 1.2247` ×2 | `-1, -1, 1, 1` ×2 |
| `-1` | 全 `NaN` | 全 `NaN` |
| `NaN` | 全 `NaN` | 全 `NaN` |
| `+inf` | 全 `0` | 全 `0` |

与 `nn` 层的三档后果逐项同型，所以判据也照抄：`!(eps >= 0.0 && eps < 1.0 / 0.0)`。

| 用例 | 断言 |
|---|---|
| `layer_norm(..., eps=NaN/-1/inf)` | `layer_norm eps must be finite and non-negative, got NaN / -1 / Infinity` |
| `batch_norm(..., eps=NaN/-1/inf)` | `batch_norm eps must be finite and non-negative, got NaN / -1 / Infinity` |
| 对照 | `eps = 0.0` 仍给 `-1.2247, 0, 1.2247`（`layer_norm`）与 `-1, -1, 1, 1`（`batch_norm`）；默认 `1e-5` 仍归一化 |

RED 记录：六条收集式一次看到 `["", "", "", "", "", ""]`——两个入口、三档值全放行。GREEN 后 `ops` 包
`223/223`、全量 `1177/1177`。

**边界**：`nn` 层在构造时就拒，所以正常路径根本到不了这里；这条判据只服务直接调 ops 的使用者。
`eps = 0.0` 与所有有限非负值保持合法（0.1.230/0.1.231 靠它钉精确算术）。

## 89. 预训练表只收浮点（0.1.237）

`Embedding::load_table` 是「安装预训练表」的入口，此前只比形状，不比 dtype。装载实现是逐元素拷贝：

```
let emb = Embedding::new(4, 2, seed=0)            // weight dtype = f32
emb.load_table(from_data([1..8], [4,2], dtype=I32))
  emb.table().dtype = f32
  emb.table().data  = [1, 2, 3, 4, 5, 6, 7, 8]     // 整数被当成向量
  emb.apply([0, 2]) = [1, 2, 5, 6]                 // 看起来完全正常
```

同一次探针里 `f16` 表也能装（值保持 f16 取整后的 `0.0999755859375`）——那是**合法**方向：`f16` / `bf16` 的值
在 `f32` 权重里精确可表示，与检查点装载「按目标精度收窄」的口径一致。真正错的是整数与布尔表：它们不是
「低精度的向量」，而是另一种语义。

| 表 dtype | 0.1.237 之前 | 现在 |
|---|---|---|
| `f32` | 装入，逐位相等 | 装入，逐位相等 |
| `f16` / `bf16` | 装入，保持取整后的值 | 装入，保持取整后的值 |
| `i32` / `i64` / `bool` | **装入**，整数被当成向量 | `InvalidArgument: Embedding table must hold floating-point values, got i32` |

判据用现成的 `DType::is_float()`，消息带 `DType::to_str()`。被拒的装载**不写入任何元素**（校验在拷贝之前），
失败后权重仍是原值——测试里用种子表的首元素为负来钉住这一点。

RED 记录：三条收集式一次看到 `["", "", ""]`——`i32` / `i64` / `bool` 全放行。GREEN 后 `nn` 包 `163/163`、
全量 `1179/1179`。

**边界**：`Embedding` 本身仍只有 `f32` 权重（`Embedding::new` 不收 dtype）；要让整表落在 `f16` 存储上得先给
构造器加 dtype 入口，那是另一件事，本轮不动。`load_table` 也不查 `device` 与 `requires_grad`。

## 90. 批统计的两扇门都要 4 秩（0.1.238）

`BatchNorm2d` 从 0.1.231 起有 `momentum` / `eps` 的值域，但从没查过**输入秩**。两扇门都按 4 秩写死：

| 入口 | 非 4 秩输入的后果（探针） |
|---|---|
| `apply`（eval 分支） | rank-2 `[2,2]` 被广播成 **8 个元素**的 `[1,2,2,2]` 输出，无报错 |
| `update_running`（`pub`） | rank-1 → `RuntimeError: unreachable`（`Array::at` 越界），**整进程崩** |

探针细节：eval 态喂 `[1,3,2,4]` as `[2,2]` 得到
`[0.9999, 2.9999, 1.9999, 3.9999, 0.9999, 2.9999, 1.9999, 3.9999]`——元素数翻倍，形状从 `[2,2]` 变成
`[1,2,2,2]`。train 分支之所以没崩，只是因为 `ops.batch_norm` 先查了秩；`update_running` 是公开的，
`apply` 的检查护不住它。

两处各加一句秩检查：

| 入口 | 消息 |
|---|---|
| `BatchNorm2d::apply` | `InvalidArgument: BatchNorm2d expects a 4-D tensor` |
| `BatchNorm2d::update_running` | `InvalidArgument: BatchNorm2d running statistics need a 4-D tensor` |

`update_running` 因此从 `-> Unit` 变成 `-> Unit raise @core.TorchError`（公开签名变化；`cmd/bench` 的
`run` 本来就接受 `() -> Unit raise`，无需改动）。`ops.batch_norm` 自己那句 `batch_norm expects a 4-D tensor`
保持不变——两扇门各报自己的名字。

RED 记录：eval 两例一次看到 `["", ""]`（都放行），`update_running` 那条直接 `RuntimeError: unreachable`。
GREEN 后 `nn` 包 `166/166`、全量 `1182/1182`。

**边界**：`BatchNorm1d` 委托 `BatchNorm2d`，因此继承这两句。`ops.batch_norm` 对 `N = 0` 仍会算出 `NaN`
（落在空输出里），这条 open 本轮不动。

## 91. 检查点里的 lr 必须是自己能读回来的数（0.1.239）

`train.save` 把学习率写成 JSON 数字，而 JSON 数字带不了 `NaN` 与 `±inf`——它们被写成字符串
哨兵 `"NaN"` / `"Infinity"`。读回来的 `document_number` 只收 `Json::Number`，于是：

| 写入的 `lr` | 文档里的样子 | `peek` 的反应 |
|---|---|---|
| `0.1` | `"lr":0.1` | 正常，`lr = 0.1` |
| `NaN` | `"lr":"NaN"` | `IoError: training state has no numeric field lr` |
| `+inf` | `"lr":"Infinity"` | 同一条 `IoError` |

也就是说 `save` 能写出**同版本自己读不回来**的检查点。原判据是 `lr <= 0.0`，它对 `NaN` 与
`+inf` 都为假（任何与 `NaN` 的比较都是假，而 `+inf` 本来就不小于 0），所以两条都放行。

改成正向且带上界：`if !(lr > 0.0 && lr < 1.0 / 0.0)`，消息
`InvalidArgument: training learning rate must be finite and positive`。`peek` 的同一个判据
（`lr <= 0.0` → 正向写法）一并改，避免读侧留着同形态的洞；消息保持
`training state records lr=…`，手改文件的人能立刻看出是哪个数不对。

RED：`train/checkpoint_lr_sprint90_wbtest.mbt` 2 项——`NaN` 与 `+inf` 回 `no error`，`0.0` /
`-1.0` / `-inf` 回旧文案，五条与期望全部不同；GREEN 后 `train` 包 `223/223`、全量 `1184/1184`。

**边界**：`step` 与 `epoch` 没有跟着改。它们从文档里以 `Double` 读出、再用 `to_int()` 落成
`Int32`，`"step":"NaN"` 一样过不了 `document_number`，所以非有限值到不了那两个比较。

## 92. 三个调度器的地板都要是有限的数（0.1.240）

`CosineAnnealingLR`、`WarmupCosineLR`、`ReduceLROnPlateau` 都有一个「地板」`min_lr`，三处都用越界式写法：

```text
CosineAnnealingLR: if min_lr < 0.0 || min_lr >  base
WarmupCosineLR:    if min_lr < 0.0 || min_lr >= base
plateau:           if min_lr < 0.0 || min_lr >= base
```

`NaN` 与任何数的比较都是假，所以两侧同时放过。探针：

| 构造 | 结果 |
|---|---|
| `CosineAnnealingLR::new(1.0, t_max=10, min_lr=NaN)` | 放行，`lr(5) = NaN` |
| `WarmupCosineLR::new(1.0, warmup=2, t_max=10, min_lr=NaN)` | 放行，`lr(5) = NaN` |
| `ReduceLROnPlateau::new(1.0, min_lr=NaN)` | 放行 |
| `min_lr = -0.5`（余弦） | 拒（旧文案） |

地板不是只在训练末尾才用：余弦族的每个速率都是 `min_lr + (base - min_lr) * (1 + cos(phase)) / 2`，
一个 `NaN` 地板让 **epoch 0 之后的每一步**都用 `NaN` 学习率写参数；plateau 则在降到地板那一步把
`current` 变成 `NaN`。

改成正向写法，三个区间与三条消息都不动：

```text
CosineAnnealingLR: !(min_lr >= 0.0 && min_lr <= base)     // [0, base]
WarmupCosineLR:    !(min_lr >= 0.0 && min_lr <  base)     // [0, base)
plateau:           !(min_lr >= 0.0 && min_lr <  base)     // [0, base)
```

RED：`optim/min_lr_nan_sprint91_wbtest.mbt` 2 项——三处 `NaN` 一次收集到
`["no error", "no error", "no error"]`；GREEN 后 optim 包 `140/140`、全量 `1186/1186`。第二个测试守着
端点语义：`min_lr == base` 在闭区间的余弦上仍是合法配置（速率恒为 `base`），在半开的两处仍被拒。

**为什么 S84 没修到**：0.1.233 那轮修的是 `base` / `gamma` / `factor` 的 `NaN`，`min_lr` 用的是另一种
比较形状（`x < 0 || x >= base` 而不是单一上界），被「同形态」的 grep 漏掉了。同族的洞要按**语义**
扫（「所有区间判据」），不是按写法扫。

## 93. BCE 的两个 target 门都要拒 `NaN`（0.1.241）

`bce_loss`（概率形式）与 `bce_with_logits_loss`（logits 形式）都这样检查标签：

```text
if t < 0.0 || t > 1.0
```

`NaN` 与任何数的比较都是假，两侧同时放过。探针（`pred = [0.5, 0.5]`、`target = [NaN, 0.0]`）：

| 调用 | 改前 | 改后 |
|---|---|---|
| `bce_loss`，`target = [NaN, 0.0]` | 放行，`loss = NaN`，`grad = [NaN, 1]` | 拒 |
| `bce_with_logits_loss`，`target = [NaN, 1]` | 放行，`loss = NaN`，`grad = [NaN, -0.25]` | 拒 |
| `t = 1.5` / `-0.5` / `+inf` / `-inf` | 拒 | 拒（不变） |

标签不是超参，它来自数据：一个缺失或解析失败的标注强转成浮点张量后就是 `NaN`。整个 batch 的 loss
变成 `NaN`，下一步所有参数都拿到 `NaN` 更新；而梯度数组里只有那一个元素是 `NaN`，从输出看不出问题在标签。

改成闭区间的正向写法，区间与两条消息都不动（`got NaN` 本来就是 `\{t}` 的打印结果）：

```text
if !(t >= 0.0 && t <= 1.0)
```

RED：`ops/bce_target_nan_sprint92_wbtest.mbt` 2 项——两扇门一次收集到 `["no error", "no error"]`；
GREEN 后 ops 包 `225/225`、全量 `1191/1191`。第二个测试守着闭区间的端点：`t = 0.0` 与 `t = 1.0` 仍合法，
`p = 0.8` 时给出 `-ln 0.8` / `-ln 0.2` 与梯度 `-1.25`（用 `p = 0.5` 会掩盖两端的区别）。

**为什么它与 `cross_entropy` 不同**：同一目录下的类别下标早在 0.1.228 就拒了 `NaN`——但它不是靠值域判据，
而是靠前面那句 `raw != raw.floor()`（`NaN != NaN` 为真）。概率标签这两扇门没有这道第二道检查，于是
「越界式判据放过 `NaN`」这一族在 `ops/loss.mbt` 被挡住了、在 `ops/bce.mbt` 没有。**一道门挡住不代表同族都挡住了。**

## 94. 空操作也得真的被调用一次

`GRUCell` 与 `LSTMCell` 没有 dropout、没有 running statistics，所以 `set_training` 只能是空操作。空操作是最容易不写测试的方法，也是最容易悄悄坏掉的一个：每次把模型切到推理态都会调到它，一旦那里 panic 或顺手改了点东西，只会在推理侧暴露。

`nn/recurrent_trait_sprint62_wbtest.mbt`（2 条）：

| 用例 | 断言 |
|---|---|
| `GRUCell` | `set_training(false)` 前后同一输入的前向逐位相同；`name()` 为 `GRUCell(in=3, hidden=2)` |
| `LSTMCell` | 隐藏态与细胞态**两路**在切换前后逐位相同（只验一个输出会漏掉另一半），切回训练态后仍不累积变化；`name()` 为 `LSTMCell(in=2, hidden=3)` |

同一轮把 `nn/init.mbt` 里 `match` 的 `None` 分支写进 `docs/limits.md`：`Init` 只有 uniform / normal / zero 三种取值，那条臂按构造不可达，保留为新增初始化变体时的兜底。

`nn/rnn.mbt`、`nn/lstm.mbt` 随之收口，`nn/` 只剩这一条已登记的结构不可达。

本轮同时把三份文档里**过期的计数**改回实测：README / `docs/ci.md` 还写着测试 `1188/1188`、覆盖率 `6999/8526 = 82.09%`（库包 `6954/7099 = 97.96%`），而 `0.1.282` 的树上实测已是 `1189` 条、`7152/8695 = 82.25%`（库包 `7099/7254 = 97.86%`）；`docs/acceptance.md` 第 7 节的 `cmd/` 行数也从三个程序（`1427` 行）改为四个（含 `cmd/convbench`，合计 `1441` 行）。这类数字只有跑一次覆盖率才知道对错，写下来之后就该由发版门守——本轮先把它们对齐到实测，把「数字与实测一致的核验」留给后续 Sprint。

## 95. 训练驱动的四处边角都要点名拒绝

`train/` 里四面守卫都只在「调用方给了不常见的参数」时才走到，一次正常的训练循环从不经过它们——所以它们最容易写着写着就变成静默返回 0 或越界读。`train/edge_sprint63_wbtest.mbt`（4 条）把它们逐一走一遍：

| 用例 | 断言 |
|---|---|
| `batches_per_epoch` | `n=-1` 报 `InvalidArgument: batches_per_epoch: n must be non-negative`；`n=0` 零个批次（`drop_last` 两种取值）；对 `n = 0/1/2/3/5/9`，它给出的数逐一律等于 `epoch_batches` 实际返回的批数 |
| `accuracy` 的类别标签 | 积分为整数但超过 `Int32` 的标签（`3e9` 与 `2147483648`）在转换前拒掉，报 `IndexOutOfBounds: accuracy target class … is above the Int32 range`；上限 `2147483647` 仍正常匹配 |
| `sweep_rate_accum` 无种子 | 不传 `seed` 的分支两次调用给出逐字段相同的试验表（批序回落到默认种子），且每次结束都把锚点参数原样交回（参数差 `0.0`） |
| `BestWeights::restore` 秩不同 | 同元素数、不同秩的 `[2, 2]` 快照写入 `[4]` 参数报 `InvalidArgument: best snapshot tensor 0 is [2, 2] but the parameter is [4]`，拒绝发生在写回之前（目标仍全为 0） |

两条附带发现：

- `DType` 没有 `F64`，而 `Tensor::from_data` 的默认 dtype 是 `F32`——`F32` 连 `Int32` 上限 `2147483647` 本身都会舍入成 `2147483648`，于是边界用例的标签张量必须用 `I64` 构造，否则「上限仍匹配」那半句根本测不出来。
- `same_dims` 的长度分支与元素分支是两回事：`snapshot_shape_sprint78_wbtest.mbt` 覆盖的是 `[2, 3]` 对 `[3, 2]`（元素循环），`[2, 2]` 对 `[4]` 走的是长度分支。

`train/batching.mbt`、`train/metrics.mbt`、`train/sweep_accum.mbt`、`train/best_weights.mbt` 随之全部收口：测试 `1191` → `1195`，全仓 `7156/8695 = 82.30%` → `7180/8695 = 82.58%`，仅库包 `7103/7254 = 97.92%` → `7127/7254 = 98.25%`。

## 96. 交叉熵累积驱动的 `on_nonfinite` 三臂

`on_nonfinite` 的三条路在 0.1.222 被固定时，测试走的是逐批的 `train_epoch` 与 MSE 累积的 `train_epoch_mse_accum`——交叉熵累积驱动 `train_epoch_accum` 只有默认的 `Step` 臂被正常训练经过，`SkipBatch` 与 `ZeroGrads` 两臂无人覆盖。同一个判定里的第二份实现，一份挡住不代表同族都挡住。

`train/accum_nonfinite_sprint64_wbtest.mbt`（4 条）。溢出构造与 0.1.222 相同：`1e39` 在 f32 存储饱和为 `inf`，logits 为 `inf`，`softmax` 得 `NaN`，梯度为 `NaN`（不是 `inf`）；一个 `1 → 2` 的线性层两权重都设 `1.0`，`batch_size=2`、`micro_batch=1`：

| `on_nonfinite` | `skipped()` | `batches()` | `samples()` | `slices()` | 权重 |
|---|---|---|---|---|---|
| `SkipBatch` | 1 | 0 | 0 | 2 | 仍为 `1.0` |
| `ZeroGrads` | 0 | 1 | 2 | 2 | 仍为 `1.0` |
| `Step`（默认） | 0 | 1 | 2 | 2 | `NaN` |

要点：`SkipBatch` 丢的是**整个逻辑批**，但它的两个切片都已经前向过，所以 `slices()` 照计为 2、`samples()` 为 0、`loss()` 为 0.0；`to_epoch_report()` 把 `skipped` 原样带进逐批报告的形状。`ZeroGrads` 则是步照走、批照算，只是零梯度乘任何学习率都不动权重。另一条干净 epoch（`accum_dataset` / `accum_model`）报 `skipped() == 0`、`batches() == 2`，守住访问器 `AccumEpochReport::skipped()` 本身没写错。

`train/accum.mbt` 的 `104` 与 `235–241` 随之收口（`188` 的空批分支早已登记在 `docs/limits.md`）：测试 `1195` → `1199`，全仓 `7160/8695 = 82.35%` → `7180/8695 = 82.58%`，仅库包 `7107/7254 = 97.97%` → `7127/7254 = 98.25%`。

## 97. MSE 累积驱动剩下的两臂

`train_epoch_mse_accum` 是回归任务的累积驱动，是 `train_epoch_accum` 的孪生。它的 `on_nonfinite` 在 0.1.222 只被固定了 `SkipBatch` 一臂；默认的 `Step` 与 `ZeroGrads` 两臂没有任何测试进入过（其余 MSE 累积测试都在有限数据上跑），两臂各一行、同在 `match` 里，写反了在干净的一轮里毫无症状。

`train/mse_accum_policy_sprint65_wbtest.mbt`（3 条）。溢出构造沿用 S74：`1e39` 的行让 f32 存储饱和为 `inf`，于是预测、损失、梯度与梯度范数全是 `inf`；`batch_size=4`、`micro_batch=2`，学习率 `0.5`：

| `on_nonfinite` | `batches()` | `samples()` | `skipped()` | 权重 |
|---|---|---|---|---|
| `Step`（默认） | 1 | 4 | 0 | `-inf`（`1 - 0.5 * inf`） |
| `ZeroGrads` | 1 | 4 | 0 | 仍为 `1.0` |

第三条守住前两条的前提：**有限数据上 `ZeroGrads` 是空操作**——同种子（`67`）、同数据、同批大小的两次 `train_epoch_mse_accum`，`Step` 与 `ZeroGrads` 的报告字段相等、参数逐位相同（参数差 `0.0`）。

`train/accum.mbt` 的 `501`、`506` 随之收口，该文件只剩两个已登记的空批分支（`188`、`465`）：测试 `1199` → `1202`，全仓 `7166/8695 = 82.42%` → `7180/8695 = 82.58%`，仅库包 `7113/7254 = 98.06%` → `7127/7254 = 98.25%`。

## 98. `on_nonfinite` 全表的最后两格

`on_nonfinite` 的判定分布在四份驱动里（逐批交叉熵 `train_epoch`、逐批 MSE `train_epoch_mse`、累积交叉熵 `train_epoch_accum`、累积 MSE `train_epoch_mse_accum`），三种策略共十二个格子。到 0.1.286 已覆盖十个：S74 覆盖逐批交叉熵的 `SkipBatch`、逐批 MSE 的三臂与累积 MSE 的 `SkipBatch`，S64 覆盖累积交叉熵的三臂，S65 补齐累积 MSE 剩下的两臂。缺的正是逐批交叉熵的默认 `Step` 与 `ZeroGrads`。

`train/epoch_nonfinite_sprint66_wbtest.mbt`（3 条）。构造同 S64：`1e39` 在 f32 存储饱和为 `inf`，logits 为 `inf`，`softmax` 得 `NaN`，梯度为 `NaN`；一个 `1 → 2` 的线性层两权重均为 `1.0`，`batch_size=2`：

| `on_nonfinite` | `batches()` | `samples()` | `skipped()` | 权重 |
|---|---|---|---|---|
| `Step`（默认） | 1 | 2 | 0 | `NaN` |
| `ZeroGrads` | 1 | 2 | 0 | 仍为 `1.0` |

第三条守住前提：**有限数据上 `ZeroGrads` 是空操作**——同种子（`68`）、同数据（`accum_dataset` / `accum_model`）两次 `train_epoch`，报告字段相等、参数逐位相同（参数差 `0.0`）。

`train/epoch_run.mbt` 的 `143`、`148` 随之收口，该文件只剩已登记的空批分支（`124`）：测试 `1202` → `1205`，全仓 `7168/8695 = 82.44%` → `7180/8695 = 82.58%`，仅库包 `7115/7254 = 98.08%` → `7127/7254 = 98.25%`。

## 99. 优化器构造函数与访问器的边角

`optim/` 里九行未覆盖各有各的原因，没有一行是训练循环正常经过的：调度器与 plateau 的构造函数只在配置写错时报错；`base_lr()`、`RMSprop::params()` 两个访问器没有任何调用方；`WarmupCosineLR` 是少数没被 `&LrSchedule` 分发调过的调度器；`plateau_number` 的报错臂只在手改过的文档上出现。

`optim/guard_edges_sprint67_wbtest.mbt`（5 条）：

| 用例 | 断言 |
|---|---|
| 余弦调度族 | `CosineAnnealingLR::new(0.0)` 与 `new(NaN)` 均报 `InvalidArgument: CosineAnnealingLR base learning rate must be positive`（正向写法 `!(base > 0.0)`，`NaN` 也拦得住）；`WarmupCosineLR::new(0.0, …)` 报 `WarmupCosineLR base learning rate must be positive`；`warmup=0` 报 `WarmupCosineLR warmup must be at least 1`；合法 `warmup=1` 的 `lr(0) == 0.1` |
| plateau 构造与回落 | `patience=-1` 报 `plateau patience must not be negative`；`cooldown=-1` 报 `plateau cooldown must not be negative`；回落之后 `lr()` 变小而 `base_lr()` 仍是 `0.2` |
| `RMSprop::params()` | 返回构造时的那两个张量本身：通过列表写 `data[0]` 原张量可见 |
| `LrSchedule for WarmupCosineLR` | `&LrSchedule::rate_at` 与自带 `lr` 在 `step = -1, 0, 1, 2, 3, 5, 9` 上逐点相等，且同一步问两次同值 |
| `plateau_number` 报错臂 | `load_state_json("{\"format\":\"mtorch-plateau/1\"}")` 报 `IoError: plateau state has no numeric field base` |

`optim/` 只剩 `optim/sgd.mbt:223` 的 `None => ()`：`grad_norms` 对无梯度参数记 `0.0`，进不了 `norm > max_norm`，按构造不可达——已登记 `docs/limits.md`（证据路径 100 → 101）。测试 `1205` → `1210`，全仓 `7170/8695 = 82.46%` → `7180/8695 = 82.58%`，仅库包 `7117/7254 = 98.11%` → `7127/7254 = 98.25%`。

## 100. 张量包最后的未覆盖行

`tensor/` 剩五行，三种原因，本轮走了四行（第五行 `create.mbt:107` 早已登记在 `docs/limits.md`）。

`tensor/edges_sprint68_wbtest.mbt`（3 条）：

| 用例 | 断言 |
|---|---|
| 两扇构造门 | `from_owned([1,2,3], [2,2])` 报 `ShapeMismatch: data length 3 does not match shape [2, 2] (= 4)`；`from_buffer([1,2,3], [2,2])` 报 `ShapeMismatch: buffer length 3 != numel 4`；长度正确的同一数据从两扇门都进得去 |
| `zero_grad_values` 的 `None` 臂 | 从没拿到过梯度的张量仍是 `grad = None`、不 panic；有梯度的张量保留缓冲并清零（`Some` 分支） |
| 无限校验和 | `[inf, inf]` 与 `[-inf, -inf]` 各自往返成功（`[inf, -inf]` 的和是 `NaN`，属已覆盖的 `NaN` 分支）；把有限张量的校验和改成 `"Infinity"` 仍报 `IoError: checksum mismatch on load: tensor is corrupted` |

长度是调用方数组与按 `numel` 读它的内核之间唯一的防线；`checksum_matches` 的 `stored.abs() == inf` 分支此前没被走过，是因为唯一覆盖的无限张量是 `[inf, -inf]`（和为 `NaN`）而不是 `[inf, inf]`。

测试 `1210` → `1216`（含 0.1.289 的 3 条），全仓 `7180/8695 = 82.58%` → `7190/8698 = 82.66%`，仅库包 `7127/7254 = 98.25%` → `7137/7257 = 98.35%`。

## 101. 零批评测与空维 `log_softmax` 反向

`ops/` 与 `train/` 各自只剩最后一条「未登记、native 可执行」的未覆盖行，本轮两条一起收口（3 条测试，不改库代码）。

`ops/empty_norm_wbtest.mbt`（1 条）：

| 用例 | 断言 |
|---|---|
| 空维 `log_softmax` 反向 | `sum(log_softmax(zeros([3, 0], requires_grad=true)))` 损失 `0.0`；`backward()` 后梯度缓冲长度 0（`None` 则 `fail`） |

`train/evaluate_guards_sprint69_wbtest.mbt`（2 条）：

| 用例 | 断言 |
|---|---|
| 空数据集 | `evaluate(m, zeros([0, 2]), zeros([0], I32))` 报 `InvalidArgument: evaluate visited no samples` |
| `drop_last` 丢光 | 4 行、`batch_size=8`、`drop_last=true` 报同一文案；同数据 `drop_last=false` 得 `samples()=4`、`batches()=1` |

原计划的 S69（`ops/conv.mbt:39`、`ops/conv.mbt:205`、`ops/pool.mbt:33`）在 `docs/limits.md` 已登记为保留守卫，未再重复。
同一版本（0.1.306）里还有 S68q 的三条 `batch_norm` 空批回归测试。合并后测试 `1216` → `1222`，全仓
`7190/8698 = 82.66%` → `7194/8698 = 82.71%`，仅库包 `7137/7257 = 98.35%` → `7141/7257 = 98.40%`。

## 102. 本期明确不做（不属本切片）

ONNX 导入导出、CUDA / HCCL、真实 WASM kernel codegen、strided view 物理布局（当前 `strides` 为声明
元数据 + 视图物化）、MobileNet / Transformer 基准。这些在 `MTorch需求规格说明书.md` 的后续阶段中跟踪。
