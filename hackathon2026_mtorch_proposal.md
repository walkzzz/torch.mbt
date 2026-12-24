# MTorch 项目申报书

**基本信息**

- 参赛者：蒋本雄（GitHub：walkzzz）
- 方向：基础库 / AI 计算框架与异构算力基础设施
- 参赛仓库：https://github.com/walkzzz/torch.mbt（MoonBit 模块名 `walkzzz/torch`）
- 本期赛事：2026 年十二月 MoonBit 月度黑客松（报名与验收截至 2026-12-31 23:59）
- 许可证：Apache-2.0
- 当前状态：`walkzzz/torch@0.1.241` 已发布 mooncakes.io；16 个包、`moon test --target all` 1188/1188 通过（native / wasm / wasm-gc / js，debug 与 release 各一轮）、`moon check --deny-warn` 零警告；三 OS CI 六个作业（质量 / 测试 / release / 消费端安装 / 覆盖率 / 基准与内存）全绿；首期交付目标已全部落地，并已补齐本版新增的《性能承诺》（见下节，`docs/perf-commitment.md`）

**项目简介**

MTorch 是面向 MoonBit 的张量计算、自动微分与多后端 AI 框架：提供 PyTorch 风格的
Tensor / nn / optim API 与反向自动微分，核心是后端无关的分层 IR（Graph IR /
MTensor IR / Exec IR）与 Backend Planner——同一模型语义经统一接口部署到
CPU reference、WASM 与（长期）native / ONNX / 昇腾 NPU 等后端。

**生态现状核实与独立贡献**（mooncakes.io 与 `moon search` 复核，2026-12-13）

生态已有：tonyfettes/torch@0.2.8（PyTorch 风格张量运算，纯 MoonBit 单后端）、
chnlkw/moonxi-net（tape autograd 训练框架，CPU + CUDA 固定双后端）、
lyjttio/moongrad、mizchi/nn、Milky2018/minigpt（轻量 autograd / 训练库）、
matrixlt/tensor + moon-onnx（张量库与 ONNX 推理）。上述项目均为单后端或固定后端
直接执行：没有项目提供后端无关的分层 IR、后端能力声明与规划（planner / 子图切分 /
fallback）、跨后端数值一致性测试，也没有任何项目覆盖昇腾 NPU。

MTorch 的独立贡献：① 语义与执行分离的分层 IR（核心 IR 禁止厂商私有算子）；
② `pub(open) trait Backend`（supports_op / estimate_cost / lower）驱动的多后端
lowering 与可回退执行；③ 跨后端数值一致性测试体系（F32 rtol 1e-4 / atol 1e-5
容差矩阵）；④ 经同作者已发布项目 walkzzz/cann（昇腾 AscendCL 绑定，mooncakes
v0.1.2）打通的昇腾路径。与 tonyfettes/torch 模块命名空间不同、定位互补
（张量运算库 vs 多后端框架），非重复项目。

**首期交付目标（本期赛期验收范围）**

取自需求规格 Phase 0/1 与里程碑 M1/M2 的首个可验收切片，务实不扩大：

- Tensor 抽象（shape / dtype / strides / device / requires_grad）与 25 个 MVP
  算子（创建、逐元素、matmul、conv2d、归约、softmax、归一化等）
- 反向自动微分：前向记录、backward、梯度累加、no_grad
- nn 模块（Linear / Conv2d / ReLU / Softmax / BatchNorm2d / LayerNorm /
  Sequential）与 SGD / Adam / AdamW 优化器
- CPU reference 后端（正确性基线）+ WASM f32 推理
- 示例：MLP（784-128-10）训练收敛；小 CNN 推理
- CPU 与 WASM 跨后端一致性测试；三 OS CI（已有 workflow）；README 与使用文档；
  验收前发布 mooncakes.io

**性能承诺**（按初审意见补充；一页纸承诺书 [`docs/perf-commitment-letter.md`](docs/perf-commitment-letter.md)，
全文与逐轮观测 [`docs/perf-commitment.md`](docs/perf-commitment.md)，机器可读基线 `docs/perf-baseline.json`）

不承诺跨机器的绝对毫秒（同一构建两次运行可差 1.5×，wasm 与 native 差 1.2–3.4×），而承诺
**与机器无关、任何评审机都能复现的比值**，外加一条参考机口径的回归预算。每条承诺都绑定
一条命令和一道会失败的 CI 门禁（`scripts/check_perf_commit.mjs`，`perf-commit@1`）；
绝对值取 **N=5** 次独立运行的最小值（单次快照的抖动可达 1.5×，亚毫秒项 2×以上），
比值取中位数。**下表「最近一次采集」仅供核对量级，判定一律以门槛为准**——数值随机器与
轮次变化，逐轮观测记在 `docs/perf-commitment.md` §2。

| 编号 | 承诺 | 门槛（判定条件） | 最近一次采集（0.1.241，最小-of-5） | 是否与机器无关 |
| --- | --- | --- | --- | --- |
| PC-1 | 复杂度不超线性增长 | add 4× 元素：2.8×–6.5×；matmul 8× FLOPs：4×–12.5×；softmax 4× 元素：3×–7.5×（含下界，防止把没测到的工作算成加速） | add 4.17×/3.99×、matmul 7.26×/7.96×、softmax 5.55×/4.24×（wasm/native） | 是 |
| PC-2 | 默认目标劣化有上界 | 判定域由基线清单固定（`cross_backend_items`，15 项），每项 wasm/native ≤ 5.0×；某项本轮 native < 0.5 ms 记为「分辨率不足」，不判违约但逐项列出（超 3 项判红） | 清单 15 项、判定 14 项（`conv2d` 分辨率不足），最差 `randn` 1.89× | 是 |
| PC-3 | 同机同目标不回归 | 每项 ≤ 基线 × max(1.35, 该项实测重复性)，重复性补偿封顶 2.0×；两侧 N 必须相同 | 62 项全部在预算内（0 项需放宽） | 否（限参考机档；门禁先比对基线 `env` 的 cpu/核数，不符则本项进 `notJudged`） |
| PC-4 | 训练与图构建内存有上界 | OS 峰值工作集 ≤ 24 MiB | 13.39 MiB（图构建 phase 8.25 MiB） | 是 |
| PC-5 | 基准必须跑全 | 关键项齐全、无 `failed`、每目标 ≥ 12 条度量 | 31 + 31 条 | 是 |

参考机指纹（`docs/perf-baseline.json` 的 `env` 段）：Windows 11 x86_64 / 12th Gen Intel Core
i5-12600KF / 16 逻辑核 / moon 0.1.20261126 / node v22.23.2，单线程。

复现（任何评审机，PC-1/2/4/5）：

```bash
for i in 1 2 3 4 5; do
  moon run --release cmd/bench                 > bench-wasm-$i.txt 2>&1
  moon run --target native --release cmd/bench > bench-native-$i.txt 2>&1
done
moon run --target native cmd/memcheck > memcheck.txt 2>&1
node scripts/check_perf_commit.mjs --profile=ci \
  --wasm=bench-wasm-1.txt,bench-wasm-2.txt,bench-wasm-3.txt,bench-wasm-4.txt,bench-wasm-5.txt \
  --native=bench-native-1.txt,bench-native-2.txt,bench-native-3.txt,bench-native-4.txt,bench-native-5.txt \
  --mem=memcheck.txt
```

PC-3 需在与参考机同档的机器上跑（去掉 `--profile=ci`）。退出码 `0` 即全部承诺成立，`1` 会逐条
打印哪一项、多少、门槛多少。

**明确不承诺**：跨机绝对毫秒、GPU / 昇腾 CANN / ONNX 后端性能（尚未落地，没有可测对象
就不给数字）、多线程加速、并发吞吐与长时间稳定性。违约处置固定为「先定位内核、再改实现、
最后才允许用 `--record` 重建基线」，不允许放宽门槛、删度量或跳过门禁。

**长期愿景（V1.0 方向，验收不以此为准）**

分层 IR 完整化、图优化与 Backend Planner、ONNX 导出、libtorch native、昇腾
CANN 后端（复用 walkzzz/cann：aclnn / Ascend Graph / OM）——按需求规格
Phase 2–6 演进。本期仅交付上述首期目标；Backend trait 接口为后续后端预留。

**使用场景**

1. MoonBit 原生训练：Sequential 组网 + Adam 在 CPU reference 后端训练
   MNIST 风格 MLP（784-128-10），`moon run` 一键复现训练与推理
2. 浏览器 / 边缘推理：训练所得模型在 WASM 后端执行 f32 推理，与 CPU 输出在
   容差内一致，无需服务器
3. 跨后端一致性验证：同一算子测试集在 CPU / WASM 双后端执行同一断言，数值偏差
   超容差即 CI 失败，作为框架通用性与正确性的回归门禁
4. 昇腾部署（长期）：模型经 MTensor IR 子图切分下沉 NPU，复用 walkzzz/cann
   绑定与其 Mock 后端思路，无昇腾硬件亦可先行开发测试

**技术方案**

七层架构：用户 API → 图与自动微分（Graph IR + shape/dtype 推导）→ MTensor IR
（后端无关张量语义）→ 优化与规划（常量折叠 / CSE / Backend Planner / 子图切分）→
Backend Lowering → Runtime（Storage / Allocator / Copy）→ Backend。关键取舍：
autograd 只在 Graph IR 高层实现一份，各后端不重复；先 CPU reference 后 WASM，
每步可测试再扩后端；核心 IR 零厂商算子，昇腾 / CUDA 经 annotation 与 lowering
扩展；算子与后端均为开放 trait 扩展点，第三方可注册新算子与新后端。

**参考来源与移植边界**

原创实现。借鉴 PyTorch（https://github.com/pytorch/pytorch，BSD-3-Clause）的
API 风格与张量 / 自动微分语义，不移植其源码；昇腾侧接口语义经 walkzzz/cann
项目核对华为 CANN 官方文档与头文件，不复制上游代码。

**已有基础**

《MTorch 需求规格说明书》V1.0 评审稿（1228 行，含 IR / 多后端 / CANN 后端完整
设计）、`walkzzz/torch@0.1.241` 已发布 mooncakes.io 的完整实现（tensor / core / ops / nn /
optim / ir / train / numerics / gradcheck / examples / cmd 共 16 包）、三 OS CI
workflow（check --deny-warn / fmt / test --target all / release test / 消费端安装 / 覆盖率
双门 / 基准与内存 / 性能承诺门）、Apache-2.0 LICENSE；姊妹项目 walkzzz/cann@0.1.2 已发布
mooncakes.io 并通过同规范 CI 门禁，验证了本作者的 FFI / Mock / 测试工程路径。

**AI 使用说明**

AI 辅助需求分析、架构设计与部分代码 / 测试 / 文档撰写；架构取舍、API 边界与
验收结论由人工确认，以 `moon check` / `moon test` 与 CI 实测为准，不以生成
内容作为事实来源。

**预期交付**

MoonBit 模块 `walkzzz/torch`（tensor / autograd / nn / optim / CPU / WASM 后端
等包）、MLP 训练与 WASM 推理可运行示例、跨后端一致性测试、CI 工作流、README
与本文档；验收前发布 mooncakes.io。后续路线见《MTorch 需求规格说明书》。
