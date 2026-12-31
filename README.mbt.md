# MTorch (`walkzzz/torch`)

[![CI](https://github.com/walkzzz/torch.mbt/actions/workflows/ci.yml/badge.svg)](https://github.com/walkzzz/torch.mbt/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

面向 MoonBit 的张量计算、自动微分与多后端 AI 框架。API 对齐 PyTorch 的
`Tensor` / `nn` / `optim` 习惯用法，内部以「厂商中立的图 IR + `Backend` trait +
贪心后端规划」承载多后端扩展，首期交付 CPU reference 后端与 WASM 子集后端。

- 版本：`0.1.462`；首选目标：`wasm`；工具链下限 `moonc >= 1.0.0-rc3`（本仓库在 `v1.0.0-rc3+59b6157b9` 上实测，CI 跟踪 latest）
- 门禁：`moon check --deny-warn` 零警告；`moon test --target all` 1436/1436 通过（0.1.393 实测；native / wasm / wasm-gc / js），debug 与 `--release` 各一轮，三 OS CI 覆盖（见 [docs/ci.md](docs/ci.md)）
- 性能承诺：五条可判定的门槛（复杂度增长比 / 跨后端比 / 参考机回归预算 / 内存上限 / 基准完备性），逐条绑定可跑命令与 CI 门禁 —— 见下文[《性能承诺》](#性能承诺)，一页纸承诺书在 [docs/perf-commitment-letter.md](docs/perf-commitment-letter.md)
- 许可证：Apache-2.0

## 架构分层

```
用户 API        tensor / nn / optim
                 │
图 IR 与规划     ir.Graph / OpKind / Backend / plan
                 │
执行            ir.execute（解释执行 + 精度模拟）
                 │
内核            ops（前向 + 反向，单精度 float32 存储）
                 │
基础            core（dtype / device / layout / shape / error / grad mode）
```

`graph → plan → execute` 与 eager 的 `ops` 路径共享同一套算子语义，因此可以
直接把 IR 执行结果与 eager 结果逐元素对拍（见 `ir/ir_wbtest.mbt`）。

## 性能承诺

本项目的性能承诺是**可核验的判定条件**，不是宣传数字：五条承诺各自绑定一条命令和一道会失败的
CI 门禁（`node scripts/check_perf_commit.mjs`，`perf-commit@1`）。不承诺跨机器的绝对毫秒（同一构建
连跑两次可差 1.5×，wasm 与 native 差 1.2–3.4×），只承诺**比值与上限**。

| 编号 | 承诺 | 门槛（判定条件） | 最近一次采集（`0.1.256`，最小-of-5） | 与机器无关 |
| --- | --- | --- | --- | --- |
| PC-1 | 复杂度不超线性增长 | add 4× 元素 ∈ [2.8, 6.5]；matmul 8× FLOPs ∈ [4, 12.5]；softmax 4× 元素 ∈ [3, 7.5]（含下界，防止把没测到的工作算成加速） | add 4.17×/3.99×、matmul 7.26×/7.96×、softmax 5.55×/4.24×（wasm/native） | 是 |
| PC-2 | 默认目标劣化有上界 | 判定域由基线清单固定（`cross_backend_items`，15 项），每项 wasm/native ≤ 5.0×；某项本轮 native < 0.5 ms 记为「分辨率不足」，不判违约但逐项列出（超 3 项判红） | 清单 15 项、判定 14 项（`conv2d` 分辨率不足），最差 `randn` 1.89× | 是 |
| PC-3 | 同机同目标不回归 | 每项 ≤ 基线 × max(1.35, 该项实测重复性)，重复性补偿封顶 2.0×；两侧 N 必须相同 | 62 项全部在预算内（0 项需放宽） | 否，限参考机档：门禁先比对基线 `env` 的 cpu 与核数，不符则本项标 `skipped` 并进 `notJudged`，不给判定 |
| PC-4 | 训练与图构建内存有上界 | OS 峰值工作集 ≤ 24 MiB | 13.39 MiB（图构建 phase 8.25 MiB） | 是 |
| PC-5 | 基准必须跑全 | 关键项齐全、无 `failed` 行、每目标 ≥ 12 条度量 | 31 wasm + 31 native 条 | 是 |

**表里的采集值是量级参考，判定一律以门槛为准**（数值随机器与轮次变化）。逐轮观测见
[docs/perf-commitment.md](docs/perf-commitment.md)；一页纸承诺书（可单独提交给评审）见
[docs/perf-commitment-letter.md](docs/perf-commitment-letter.md)；机器可读基线（门槛、噪声、
参考值、机器指纹）在 `docs/perf-baseline.json`。

承诺要成立，靠的是四条测量口径：每行先热身、再标定，按「一轮至少 20 ms 的工作」定迭代数
（5–50000 次），重复 5 轮、报最快的一轮；绝对值取 5 份独立运行的最小值，**两侧 N 必须相同**
（不一致时门禁拒判，而不是硬比）；比值取中位数；PC-3 的阈值随该项实测重复性抬高、封顶 2.0×，
噪声超上限时判「本轮不可判定」并给出降负载重跑的指引。

任何评审机都能复现 PC-1 / PC-2 / PC-4 / PC-5：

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

退出码 `0` 即全部承诺成立，`1` 会逐条打印哪一项、多少、门槛多少。PC-3 需在与参考机同档的机器上跑
（命令同上，去掉 `--profile=ci`）。

违约处置固定为「先复现、再定位内核、再改实现、最后才允许用 `--record` 重建基线」，不允许放宽门槛、
删度量或跳过门禁。明确**不承诺**：跨机绝对毫秒、GPU / 昇腾 CANN / ONNX 后端性能（尚未落地，
没有可测对象就不给数字）、多线程加速、并发吞吐与长时间稳定性。

## 快速开始

已发布到 mooncakes.io（`walkzzz/torch@0.1.462`）：

```
moon add walkzzz/torch@0.1.462
```

最小前向（三行；`scripts/check_quickstart.mjs` 保证它与 `examples/minimal.mbt` 逐字一致，
并由 `examples/minimal_wbtest.mbt` 验证输出等于手算的 `x @ w^T + b`）：

<!-- quickstart -->
```moonbit nocheck
///|
let layer = @nn.Linear::new(4, 3, seed=1)

///|
let x = @tensor.ones([1, 4])

///|
let logits = layer.apply(x)
```

一个可训练的例子：


```moonbit nocheck
///|
import {
  "walkzzz/torch/tensor",
  "walkzzz/torch/ops",
  "walkzzz/torch/nn",
  "walkzzz/torch/optim",
}

///|
fn train() -> Unit raise {
  let model = @nn.Sequential::new([
    @nn.Linear::new(16, 32, seed=1),
    @nn.ReLU::new(),
    @nn.Linear::new(32, 4, seed=2),
  ])
  let opt = @optim.SGD::new(model.params(), 0.05, momentum=0.9)
  let x = @tensor.randn([8, 16], seed=3)
  let y = @tensor.randn([8, 4], seed=4)
  for _ in 0..<50 {
    let pred = model.apply(x)
    let loss = @ops.mse_loss(pred, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
  }
}
```

命令行演示：

```
moon run cmd/main           # 功能演示：张量/自动微分/MLP+CNN/自注意力/序列分类/规划与图优化/IR 形状算子
moon run --release cmd/bench # 基准（默认 wasm 目标）；加 --target native 测 native 口径
moon run --release cmd/convbench # 模型包推理基准：eager / 手写算子链 / bundle 三条路径
moon run --target native cmd/memcheck # 内存峰值（仅 native）
```

输出张量元信息、`sum(tanh(x^2))` 的解析梯度、MLP 训练损失、余弦退火学习率的前后取值与损失、后端规划结果，以及「建图 → 死节点消除 → 计划审计 → 严格计划执行」的完整链路。

## 包与 API

| 包 | 关键 API |
| --- | --- |
| `core` | `DType`（F32/F16/BF16/I32/I64/BOOL）、`Device`、`Layout`、`TorchError`、`shape_to_str`、`no_grad`、`Tolerance`/`DType::tolerance`/`within`/`max_relative_error`（容差矩阵的唯一来源） |
| `tensor` | `Tensor::from_data`、`from_buffer`/`from_owned`（无拷贝接管缓冲区）、`zeros/ones/full/arange/eye/rand/randn/uniform`、`reshape/flatten/transpose/t`、`slice_assign`（按 `dim` + `offset` 就地写一段，供 KV cache 追加：两侧同秩、写入区先判界再写、不建 autograd 边且拒绝 `requires_grad`）、`backward/zero_grad`、`serialize/deserialize`、`max_abs_diff`/`allclose`（同形状同 dtype 才比较，NaN 永不相等） |
| `ops` | 25 个 MVP 算子 + `exp/log/abs/sqrt`、`gelu`、`sum_dim/mean_dim/argmax`、`mse_loss/nll_loss/bce_loss/bce_with_logits_loss`、`clamp/permute/narrow/stack/concat`、`avg_pool2d`、`pad`、`topk`、`scatter_add`、`select`/`masked_fill`（按掩码选支/填充，梯度按掩码分流；两者都已进图 IR，`select` 是 IR 里第一个三操作数算子）、`tril`/`triu`（末两轴取带、前面的轴是批，`diagonal` 收任何 `Int32`，dtype 跟随输入，带外是结构零；由 `tril_mask` + `select` 组合而成，不是第二个内核）、`take_rows`（按行号列表整行取，即 NumPy 的 `x[idx]`：`gather` 要求索引与数据同宽，取一批图像要先铺一张同样大的索引张量；这里直接给行号，反向对重复行累加）、`gather`（沿任意轴按索引取值，索引张量与被取张量同秩，反向按命中位置 scatter-add 累加，重复索引自然累积）、`bmm`（批量矩阵乘，复用 2-D `matmul` 与 `stack` 组合，梯度由自动微分给出）、`einsum`（`Einsum` 进 IR，spec 直接写在节点的 `text` 字段里；字符码编码只用于读 `mtorch-graph/1` 旧文档）、`topk`（`TopK` 取前 k 值、`TopKIndex` 取对应下标，输出 i32 且不被精度模拟改写）、`silu`、`scaled_dot_product_attention`（自 0.1.38 起也是 IR 里的三操作数 `Sdpa` 节点） |
| `nn` | `Module` trait、`Init` 参数初始化策略（`Default` / `XavierUniform` / `XavierNormal` / `KaimingUniform` / `KaimingNormal` / `Normal` / `Zeros`，`Linear`、`Conv2d` 的 `init~` 参数；`Default` 与历史行为逐位一致）、`Linear`、`Conv2d`、`MaxPool2d`/`AvgPool2d`（无参数层）、`ReLU/Sigmoid/Tanh/GELU/SiLU/LeakyReLU`（包装层与 `@ops` 核逐位相等，`Softmax` 的 `dim`、`Flatten` 的 `start_dim` 都有测试）、`Softmax`、`Flatten`、`BatchNorm2d`（`update_running` 公开，供推理后手动累计统计）、`BatchNorm1d`（`[N, C]` 与 `[N, C, L]` 两种输入，内部按 `[N, C, 1, L]` 交给同一套 2-D 核，`running_stats`/`is_training` 供检查）、`LayerNorm`、`GroupNorm`（按通道分组归一化，`[N, C, H, W]`）、`Dropout`、`Embedding`（`apply` 委托 `ops.embedding_gather`，`load_table` 装载预训练向量）、`save_parameters`/`load_parameters`（整模型检查点，JSON、就地覆盖、形状与格式校验）、`MultiheadAttention`（四路 `Linear` 投影 + 逐头 SDPA + 拼接 + 输出投影，输入 `[1, T, D]`）、`TransformerBlock`（pre-norm：LayerNorm + 多头注意力 + FFN 两条残差）、`GRUCell`（单步 GRU，输入/状态各一次投影到三门）、`LSTMCell`（单步 LSTM，返回 `(h, c)` 双状态）、`Sequential`、`Identity`（占位分支，零参数、值直通）、`ModuleList`（可按序整跑，也可 `apply_at`/`get`/`set_at` 路由到单块）、`freeze`/`unfreeze`（冻结整层参数，用于微调）、`count_trainable_parameters` |
| `optim` | `SGD`（momentum/weight_decay/nesterov）、`Adam`、`AdamW`（解耦衰减）、`RMSprop`（按梯度 RMS 归一化，可选 momentum）、`Adagrad`（按累加平方梯度归一化：`lr_decay` 按步衰减有效速率、`initial_accumulator_value` 做预热，`exempt_rank` 与 `lr_scale` 与其余优化器同口径）、`decay_skip_mask` 与四个优化器的 `exempt_rank`（按秩豁免 weight decay：默认 `-1` 全部衰减，`1` 时 bias 与归一化缩放不衰减，与 PyTorch 惯例一致）、`StepLR`/`ExponentialLR`/`CosineAnnealingLR` 学习率调度、`ReduceLROnPlateau`（按监控指标降速：首轮作基线、`patience` 计连续未改进、`cooldown` 抑制紧邻的再次降速、`min_lr` 为地板且地板处不再虚报降速；其余调度是纯 `epoch -> lr` 函数，这一个必须记状态；`state_json`/`load_state_json` 让续训接上原速率，超参不符即拒）、`LinearWarmup`（线性预热到基准速率后保持）、`WarmupCosineLR`（预热后余弦退火，接缝处连续）、`clip_grad_norm`（全局）、`clip_grad_norm_per_param`（逐参数）、`grad_norms`、`clip_grad_value`、`state_json`/`load_state_json`（SGD 与 Adam/AdamW 的动量/速度缓冲、RMSprop 的 `square_avg` 与 Adagrad 的 `sum_squares`、步数与学习率进 JSON，用于真正中断续训；`lr_scale` 一并入档，缺字段的旧档在带倍率的优化器上会被拒绝而不是静默按 1 倍继续）、`lr_scale`（逐参数学习率乘子，`lr_scale_or_ones`/`uniform_lr_scale`/`grouped_lr_scale` 构造；调度改写 `lr` 时组间比例保持） |
| `ir` | `Graph/Node/OpKind`、`OpKind::infer_shape`/`Graph::verify`（静态形状推断与校验）、`Backend` trait、`CpuRefBackend`、`WasmBackend`、`plan`/`plan_with`（含切换代价的 DP 规划）、`execute`、`execute_with_plan`（按计划分段执行、按段指定精度、搬运边界值并给出段级统计，可选 `timed` 段级耗时）、`Graph::retarget`（按新输入形状重推声明形状，供多 batch 复用同一图）、`Graph::prune`/`Graph::dead_node_count`（死节点消除）、`ExecPlan::audit`/`is_executable`（计划可执行性审计，`execute_with_plan` 的 `strict` 模式据此拒绝非法计划）、`Graph::to_json`/`to_json_string`（导出带 `mtorch-graph/2` 标签的图文档，节点可带 `text` 符号属性，输入形状与节点声明形状一并写入）、`graph_from_json`/`graph_from_json_string`（重载时重跑形状推断并自校验，兼容读入 `mtorch-graph/1`，损坏文档直接拒绝）、`OpKind::parse`（文档算子名反解）、`Model::new`/`Model::forward`/`Model::to_json_string`/`model_from_json_string`（把图与权重打成单个 `mtorch-model/1` 文档：权重按输入槽绑定、`forward` 只收数据输入，装载时校验槽位唯一、权重形状与槽位一致） |
| `numerics` | `fast_ln`、`fast_exp`/`approx_exp`、`fast_tanh`、`fast_pow`、`sin_turns`/`cos_turns`（快速超越函数；`ops` 按目标挑选 `exp`/`tanh`/`pow` 核，`pow` 另折 `x^2`/`x^3`/`x^0.5`） |
| `gradcheck` | `check`（解析梯度 vs 中心差分，返回 `GradCheckReport{checked, max_abs_error, max_rel_error, ok}`）、`assert_ok`（失败即抛）、`numerical_grad`、`self_check`（对 tanh/sigmoid/silu/mul/mse 一组定点样本逐算子出报告，可对任一目标自检）、`check_vjp`（张量输出算子用调用方给的余切做全收缩校验，形状不符即报错）、`check_module` / `assert_module_check`（对已建模块逐参数张量做中心差分：每个元素 ±eps 重算 loss，与 `backward` 累积值比较，行名带张量下标与形状；要求 loss 标量、参数 `requires_grad`，退出时清空 `grad`）、`ops_check` / `assert_ops_check`（另 20 个算子：matmul/linear/conv2d/relu/leaky_relu/gelu/softmax/log_softmax/layer_norm/batch_norm/mean_dim/exp/log/sqrt/pow/div/cross_entropy/bce_with_logits/attention/embedding，逐行返回 `OpCheck{name, report, note}`，某行抛错只让该行失败） |
| `train` | `save`（模块参数 + 优化器状态 + `step`/`epoch`/`lr` 打成单个 `mtorch-training/1` 文档，可选一并嵌入 `History` 曲线与 `ReduceLROnPlateau` 状态）、`load`（就地恢复参数与优化器状态，参数个数不符先拒）、`peek`（只读元数据，用来决定要不要续训）、`resume_run`（一次调用完成 `load` + 调度器 + 曲线的恢复，缺段即报错；曲线先清空再逐行写回）、`load_history`（从同一文档取回曲线；文档没记曲线即报错，而不是给空记录）、`load_plateau`（就地恢复调度器，文档没记调度器即报错且不改对象）、`row_argmax`/`accuracy`/`accuracy_of_logits`、`row_topk`/`top_k_accuracy`/`top_k_accuracy_of_logits`（每行取前 k 个类并按分值降序、同分保低位索引，所以排名与构建无关；`k` 大于类数即拒而非悄悄退化成「全部」，这样「十类却问 top-32」的错配不会被一个满分盖住；`fit_validated` 现也透传 `drop_last~`）、`EarlyStopping`（`patience`/`min_delta`，首轮作基线、新最优清零计数、已停则持续返回停）、`BestWeights`（按最优损失快照参数并可回滚，`best_epoch` 可追溯；快照与参数数量/元素数不符即拒绝）（按行分类指标，`ops.argmax` 是全局归约，batch 上不可用）、`shuffled_indices`/`epoch_batches`/`batches_per_epoch`（按种子的 Fisher-Yates 置换与分桶，`drop_last` 可控；整数 LCG，四个后端结果逐位相同）、`fit_validated`（按行号划训练/验证，判停与留最优都读验证损失——与 `fit_early` 读训练损失形成对照，返回两侧曲线、最优轮与两侧准确率，并可用 `to_csv()` 导出 `epoch,train_loss,val_loss,train_accuracy` 四列表）、`fit_early`（预算 + 早停：patience/min_delta 触发即停，`BestWeights` 留最优快照并默认回滚，返回 `EarlyFitReport` 的实际轮数与最优轮）、`evaluate`（全量测一遍：不打乱、不建图、不走优化器，返回加权交叉熵与行准确率；模式由调用方决定，不偷偷改）、`fit`（一次调用跑完 N 轮并把每轮 loss/准确率写进 `History`，种子随行号推进、行号恒等于 epoch，可选 `schedule~` 逐轮写入学习率，续跑按行号接着走调度）、`train_epoch_accum`（梯度累积：逻辑批按 `micro_batch` 切片前向，每片损失按「片行数/逻辑批行数」缩放后再反传，尾部短切片不会与整片同权；每逻辑批只走一步优化器，`AccumEpochReport` 多给一个 `slices` 让「要了 4 片、实际 3 片」这种尾巴可见；等价性只对逐样本作用的层成立：含 `BatchNorm2d` 的模型在训练模式下按切片各自归一——整批一步与切片一步的参数差 >1e-4（测试就此断言），冻结运行统计（eval 模式）后重新对齐到 1e-6）、`fit_accum`（同上但整轮跑完，曲线与 `fit` 同形；`micro_batch == batch_size` 时与 `train_epoch` 逐位一致）、`fit_validated_accum`（留出验证集判停 + 切片训练，返回同一个 `ValidatedFitReport`；`micro_batch == batch_size` 时与 `fit_validated` 的停轮、最优轮、两侧准确率完全一致）、`fit_plateau_accum`（`ReduceLROnPlateau` + 切片训练：调度只看轮损失，与切片方式无关，`micro_batch == batch_size` 时逐轮速率、降速次数、最优损失、整条曲线与 `fit_plateau` 全等）、`fit_early_accum`（早停 + 切片训练：停轮、最优轮、最优损失、是否回滚、整条曲线在 `micro_batch == batch_size` 时与 `fit_early` 全等，参数差 0）、`sweep_rate_accum`（学习率搜索 + 切片训练：逐行速率/停轮/两侧损失/准确率在 `micro_batch == batch_size` 时与 `sweep_rate` 全等，且 5 片与 2 片选出同一个胜者、胜者损失差 <1e-5——胜者不能随内存上限改变）、`train_epoch`（一个 epoch 的完整训练循环：按批切数据、清梯度、前向、交叉熵、反向、优化器走一步，返回 `EpochReport` 的批数/样本数/加权 loss/行准确率；输入只把首轴当 batch，`[N, features]` 与 `[N, C, H, W]` 同样可用，卷积栈在分类头前接 `Flatten` 即可；`clip_norm~` 每批按全局梯度范数裁剪一次，`EpochReport::grad_norm` 报的是裁剪前的真实范数）、`fit_plateau`（由损失曲线决定学习率的驱动：`ReduceLROnPlateau` 盯训练损失，停涨即降速，`PlateauFitReport` 给出逐轮速率、降速次数、待生效速率与 `epoch,loss,accuracy,rate` 表格）、`sweep_rate`（按给定顺序对每个学习率跑一次 `fit_validated`，每轮试跑前把 `anchor` 的初值写回，行间差别只有学习率；`RateSweep` 给出胜者与 `rate,epochs_run,train_loss,val_loss,val_accuracy` 表格）、`anchor`/`ParameterAnchor`（参数值快照，`restore` 写回前校验形状）、`evaluate_regression`/`RegressionEval`（实数目标的度量：`mse`/`rmse`/`mae` 回到目标自身量纲，`r2` 为 1 减残差方差比、可小于 0，常量目标上 `r2_defined` 为假而不是编一个满分；形状不等即拒，不广播）、`train_epoch_mse`（回归版一个 epoch：前向、均方误差、反向、可选裁剪、走一步）、`train_epoch_mse_accum`/`fit_regression_accum`（回归版累积：整批一步与切片一步的参数差 0、mse 差 2e-9，40 轮后 mse 0.5181→0.00086、r2 0.9978）、`fit_regression`（一次跑完 N 轮并把每轮 MSE 写进 `History` 的 loss 列、metric 列留空——准确率对实数目标无意义，可选 `schedule~` 按行号续接）、`fit_regression_validated`/`RegressionValidatedReport`（按行号划训练/验证，判停与留最优都读验证 MSE，返回两条曲线、最优轮与收尾的 train/val MSE 及 `r2`，`to_csv()` 只给两列损失——分类报告里的第三列在这里没有意义）、`confusion_matrix`/`Confusion`（逐对计数而非只数对了多少：`count`/`precision`/`recall`/`f1`/`macro_f1`/`to_csv`，一个从未被预测到的类会以空列暴露出来，而准确率看不出来）、`TrainingState`、`History`（逐轮 loss/metric 追加记录，行号即 epoch；给出最优轮、改进次数、尾窗均值与 CSV 导出，非有限值在入口即拒）、`History::to_json_string`/`from_json_string`（`mtorch-history/1`，每行带自身 epoch，装载时行号必须对齐）；`optim.OptimizerState` trait 让 `save`/`load` 不关心具体是 SGD/Adam/AdamW/RMSprop/Adagrad |
| `sysinfo` | `current_rss_bytes`、`peak_rss_bytes`、`format_bytes`（仅 native，经 C stub 读 OS 工作集） |
| `examples` | `train_mlp`（回归，损失下降 >75%）、`train_mlp_mnist`（784-128-10 + 交叉熵，MNIST 形态收敛示例）、`train_mlp_cosine`（余弦退火学习率端到端）、`train_mlp_rmsprop`（RMSprop 端到端）、`cnn_logits`（Conv2d + pool + Linear 推理）、`cnn_training`（同一 CNN 端到端训练：conv2d→relu→max_pool2d→flatten→linear，25 轮全量批，交叉熵，实测损失 0.76→0.12、准确率 45%→97%，并验证两次运行逐位一致）、`train_binary`（逻辑回归口径的二分类，BCE-with-logits 训练到 100% 准确率）、`resume_training`（Adam 跑到一半把参数与优化器状态序列化、在新对象上恢复，两条轨迹参数差为 0）、`mlp_graph`（同一 MLP 的 IR 图，权重作为图输入）、`SequenceClassifier`（GRU 逐步编码序列 + Linear 分类头，Adam 端到端训练）、`SelfAttention`（Q/K/V 投影 + `scaled_dot_product_attention` + 残差，含单步训练）、`minibatch_training`（192 样本三分类：打乱分批 + `take_rows` 切批 + AdamW（`exempt_rank=1`），每轮在全量数据上测损失与准确率，实测 1.01→0.27、49%→95%）、`finetune_lr_scale`（同一批权重分别按「主干冻结 / 主干 0.1 倍 / 统一速率」微调，断言冻结位移为 0、0.1 倍位移不足统一速率的 35%、头部照常全速；实测 frozen=0、scaled=0.958、uniform=5.64、head=2.83，准确率 0.771→0.802）、`train_and_export`（Adam 训练 `Linear→ReLU→Linear`，把参数按 IR 的 `[in,out]` 布局导出为自包含模型包，重载后预测逐位一致）、`training_curve`（`History` + `BestWeights` + `EarlyStopping` 同环：余弦退火到 0 使尾段变平，40 轮计划里第 35 轮早停、最优轮 34，回滚后复算 loss 与 `best_loss` 逐位相等，CSV 35+1 行）、`heldout_split`（按行号 3:1 划分训练/留出，标签每 11 条翻转一个；`fit` 训练后切推理模式，两侧都用 `evaluate` 测，实测准确率 0.861 vs 0.833、loss 0.355 vs 0.533）、`train_linear_regression`、`probe_norm_accumulation`/`NormAccumRun`（同一 `BatchNorm2d -> Flatten -> Linear` 栈上量一次「切片还等价吗」：统计量活跃时整批与两片一步的参数差 6.80e-4、损失差 2.13e-3，冻结统计后参数差 **0**、损失差 3.0e-8）、`probe_sequence_norm_accumulation`/`SequenceNormRun`（同一批 `[8, 3, 4]` 数值分别过 `BatchNorm1d` 与 `BatchNorm2d`：整批一步 vs 两片一步的参数差两层**都是 4.86e-3**（逐位相同）、损失差**都是 5.77e-2**，冻结统计后**都是 0**——1-D 层与 2-D 层在切片上完全同构）、`probe_regression_norm_accumulation`/`RegressionNormRun`（同一问题换成回归头：`BatchNorm1d -> Flatten -> Linear` 到单列实数，统计量活跃时整批一步与两片一步的参数差 1.10e-2、MSE 差 2.81e-2；冻结统计后参数差 **0**、MSE 差 3.7e-9（f32 存储尾位）——结论不随损失函数形式改变；同一探针还把数值按 `[N, C, 1, L]` 走 `BatchNorm2d`，与 1-D 路径的四个数**逐位相同**，回归口径下两种视图也是同一个算子）、`train_accumulated_mlp`（一次逻辑批 32 拆成 4 次前向：整批与切片的一步损失差 1e-8、参数差 0，12 轮 loss 1.3576→0.5865、准确率 1.0）/`RegressionRun`（两进两出回归：目标为 `[N, 2]`，`fit_regression_validated` 盯留出 MSE，训练前先用同一划分量一次基线；无噪声数据上 200 轮内把验证 MSE 压到 `<1e-6`、`r2 > 0.999999`，同一个拟合对两列同时成立）、`plateau_resume`（`ReduceLROnPlateau` + 动量 SGD：跑到一半存文档、重建对象后接着跑，末轮 loss 与不中断跑逐位相等、降速次数与当前速率一致、曲线行数为 12） |
| `cmd/bench` | 第一阶段基准：逐元素、matmul、Linear、MLP 训练步、conv2d、pool、`exp`/`log`/`tanh`/`pow`、IR 执行；延迟分位数、冷启动，以及 20 节点图上的「形状推断 + 校验 + DP 规划」「按计划执行」，还有 MLP 图的校验/重定向/执行与 eager 前向的对照 |
| `cmd/memcheck` | 两段内存峰值（仅 native）：200 节点 IR 的建图/校验/规划与一次计划执行，以及训练步的 baseline / 稳态 / OS 峰值工作集 |

### MVP 算子对照

创建 `zeros` `ones` `full` `arange`；逐元素 `add` `sub` `mul` `div` `neg`；
线性代数 `matmul` `linear` `transpose` `reshape`；归约 `reduce_sum` `reduce_mean`
`reduce_max`（`sum` `mean` `max` 及 `sum_dim/mean_dim`）；激活 `softmax` `relu`
`sigmoid` `tanh`；卷积 `conv2d` `max_pool2d`；归一化 `batch_norm` `layer_norm`
`rms_norm`；
损失 `cross_entropy`。全部算子均带反向实现，并由有限差分校验覆盖。

在 MVP 之外还提供形状/索引类算子：`clamp`（标量上下界）、`permute`（任意轴置换，
结果物化为连续 buffer）、`narrow`（沿轴切片）、`stack`（沿新轴拼接）与
`avg_pool2d`（`count_include_pad` 语义，窗口重叠时反向累加）、`concat`（沿已有轴拼接）、`silu`（Swish 激活）、`gelu`（tanh 近似）、`leaky_relu`（负半轴按斜率缩放，斜率可配置）、`pad`（尾轴常量填充，反向即裁回中心区域）、`topk`（末轴取前 k 大/小，返回值与下标，梯度只回传给被选位置）、`scatter_add`（末轴散加，重复下标累加、梯度按写入位置回传）、`einsum`（二元显式 spec 的收缩乘积，`ij,jk->ik` / `bij,bjk->bik` / `i,j->ij` 等；重复标签的对角形式显式拒绝）与 `scaled_dot_product_attention`（按批拆开、用既有算子组合实现，梯度由自动微分给出）。

## 自动微分

- 每个 `Tensor` 记录 `parents` 与 `grad_fn`（闭包），`backward()` 以节点 `id`
  去重后逆拓扑遍历，把梯度累加进叶子张量的 `grad`。
- 广播的二元算子按元素 scatter 累加梯度；`reshape/transpose` 的梯度按逆变换回灌。
- `core.no_grad(f)` 关闭建图，用于推理与统计量更新。
- `ops/ops_wbtest.mbt` 中的 `check_grad` 用中心差分逐元素校验解析梯度
  （判据 `|analytic - numeric| < tol * (1 + |numeric|)`）。

## 多后端：IR、规划与一致性

`Backend` trait 只有四个成员，新增后端无须改动算子库：

```moonbit nocheck
///|
pub(open) trait Backend {
  fn name(Self) -> String
  fn supports_op(Self, OpKind) -> Bool
  fn estimate_cost(Self, OpKind, Array[Int32]) -> Double
  fn lower(Self, Graph) -> String raise TorchError
}
```

`plan(graph, backends)` 做贪心分配：每个节点选择“支持该算子且代价最低”的后端，
连续同后端节点合并成 segment，后端切换处计入 `boundary_copies`（未来的跨设备拷贝）。
`CpuRefBackend` 声称支持全部算子作为正确性基准；`WasmBackend` 声明 52 个算子的子集
（逐元素、矩阵乘、归约，以及 `transpose`/`narrow`/`concat`/`stack`/`embedding`/`softmax`
这类无需新 kernel 的算子，`layer_norm` 是均值/方差/rsqrt/affine 的逐行组合），其余 9 个连同理由一起登记在 `unsupported_reason` 里，
因此含 `conv2d`、`batch_norm` 的图仍会被切开，用来验证 fallback 与切段逻辑。

数值一致性：`ir.execute(graph, inputs, dtype=...)` 在每个节点后按目标 dtype
舍入中间结果，以此模拟低精度设备。测试对同一张图分别以 F32 与 F16 执行，
断言满足需求规格的容差矩阵：

| dtype | rtol | atol |
| --- | --- | --- |
| F32 | 1e-4 | 1e-5 |
| F16 | 1e-2 | 1e-3 |
| BF16 | 5e-2 | 5e-3 |

## 持续集成

`.github/workflows/ci.yml` 在 push / PR 上跑一条七作业流水线，详见 [docs/ci.md](docs/ci.md)；`release.yml` 额外在发布后用一个全新的空模块验证注册表安装：

| 作业 | 内容 |
| --- | --- |
| `quality` | `moon fmt --check`、四目标 `check --deny-warn`、`*.mbti` 公开 API 漂移、`scripts/check_release_ready.mjs`、`scripts/check_scope.mjs`（申报范围逐条核验） |
| `test` / `test-release` | ubuntu / Windows × debug、release；macOS 只在 PR 与手动触发时加入（稀缺 runner 会让 `main` 连推互相排队，理由见 [docs/ci.md](docs/ci.md)） |
| `consumer` | 发布后在空模块里按注册表版本装一次并跑通最小程序（`6` / `1`），验证「别人装得上、算得对」 |
| `mtest` | 外部 mtest 套件（独立模块 `testing/`，`walkzzz/torch.testing`）：`node tools/mtest.mjs` 生成临时 `moon.work`、在 `testing/` 下跑 `moon test . --target native`，28 条表驱动用例 + 1 条 manifest 指纹，失败经 `summary.failed` 映射成红；不并入主模块，因为 mtest 只能 native 编译（详见 [docs/mtest.md](docs/mtest.md)） |
| `coverage` | native 覆盖率双门：全仓 60% + 仅库包 80%（当前 83.45% = 7369/8830，库包 **98.92%** = 7309/7389；`cmd/` 四个可执行程序不参与，理由见 [docs/acceptance.md](docs/acceptance.md)） |
| `bench` | wasm 与 native 基准 + `scripts/check_bench.mjs` 结构门 + 模型包推理基准 `cmd/convbench`（`scripts/check_convbench.mjs`）+ native 内存探针 + 性能承诺门 `scripts/check_perf_commit.mjs --profile=ci`（PC-1/2/4/5，与机器无关） |

`.github/workflows/release.yml` 在推送 `v*` tag 时校验 tag 与 `moon.mod` 版本一致、跑完整测试，
再生成 GitHub Release（附基准与内存快照）并按需发布到 mooncakes.io。版本号用
`node scripts/bump_version.mjs x.y.z` 一处改动即可对齐 `moon.mod` 与 README 安装命令。

## 测试

```
moon check --deny-warn
moon test                  # 0.1.393 实测 1436/1436（native）
moon test --target all     # 0.1.393 实测 1436/1436 × native / wasm / wasm-gc / js
moon test --target all --release
```

外部 mtest 套件（`testing/`，与主模块分属两个模块，`moon.mod` 零改动）：

```
node tools/mtest.mjs       # 0.1.416 实测 [mtest] total=28 passed=28 failed=0（native）
```

覆盖面：算子前向/反向与有限差分梯度校验（含 conv2d、avg_pool2d、max_pool2d、batch_norm、layer_norm、softmax、mean_dim、cross_entropy）、`clamp`/`permute`/`narrow`/`stack` 的切片与梯度路由、
卷积窗口越界的拒绝路径、序列化往返、`no_grad`、
模块形状与参数计数、Dropout train/eval 差异、Embedding gather/scatter 梯度、`load_table` 形状校验与重复行累加、
BatchNorm 训练/推理切换、优化器闭式单步、梯度裁剪、IR 与 eager 对拍、图文档往返后逐位一致与损坏文档的四类拒绝、模型包往返后 `forward` 逐位一致、权重按槽位绑定而非按位置（权重在前、数据在后也能算对）、权重形状与槽位不符被拒、重复槽位与错格式被拒、数据输入个数不符被拒、
后端切段、F32/F16 精度一致性、非法图拒绝。

mtest 外部套件的理由、28 条用例与踩坑记录见 [docs/mtest.md](docs/mtest.md)。上手路径与各 API 的最小例子见 [docs/usage.md](docs/usage.md)（其中的数字由 `examples/quickstart_wbtest.mbt` 断言）。实测出来的边界（dtype、空输入、切片等价、部署转置、WASM 算子子集）集中在一页：[docs/limits.md](docs/limits.md)，每条都带可跑的证据文件。报错文案与原因、处理方式的对照表在 [docs/errors.md](docs/errors.md)，由 `node scripts/check_errors.mjs` 核对「文档里的消息仍能在源码里逐字找到」。首期验收项与证据（命令、文件、实测数据）逐条对照见 `docs/acceptance.md`，其中申报的十一项由 `node scripts/check_scope.mjs` 机器核验（已进 `quality` 作业）。性能承诺（PC-1 复杂度增长比、PC-2 跨后端比、PC-3 参考机回归预算、PC-4 内存上限、PC-5 结构完备）逐条绑定命令与门禁，见 [docs/perf-commitment.md](docs/perf-commitment.md)，基线数值在 `docs/perf-baseline.json`。后续排期见 [docs/roadmap.md](docs/roadmap.md)。内核假定的公理（索引界、裁剪幂等、累加与顺序无关、softmax 分母缩放）在 [docs/formal.md](docs/formal.md) 里用 Lean 4 证明（16 条定理，无 `sorry`/`axiom`，`node scripts/check_formal.mjs --build` 可复核）。逐版变更见 [CHANGELOG.md](CHANGELOG.md)。

## 已知限制

- 视图一律物化：`reshape/transpose` 返回新 buffer，`strides` 仅作元数据
  （V0.1 的显式取舍，见 `docs/architecture.md`）。
- `ir.execute` 是解释器，`WasmBackend` 目前以“按 dtype 逐节点舍入”的方式模拟
  低精度路径，尚未生成独立 WASM kernel。
- 图文档只带结构与形状，权重仍需调用方以 `Tensor` / 优化器状态 JSON 单独提供（两者刻意分开：结构稳定、权重每步都在变）。
- 尚未接入 CUDA / 昇腾 CANN；`Backend` trait 已为其预留扩展点。
- `Softmax`、`Conv2d` 等重量级算子仍是标量循环实现，未做向量化与阻塞优化。
- 内存峰值经 `sysinfo`（C stub + OS 工作集）采集，仅 native 目标可用；
  其余性能指标见 `docs/benchmarks.md` 的覆盖矩阵。

## 路线图

1. 视图语义（strided view + `contiguous()` 物化）与算子融合。
2. `ir` 接入 eager 运行路径，按 `plan` 自动切分后端并插入边界拷贝。
3. 昇腾 CANN 后端（复用 `walkzzz/cann`），并补齐 ONNX 导入。
4. 基准套件：WASM 与 native 对比、多后端真实切分的端到端耗时与内存峰值。

## 许可证

[Apache License 2.0](LICENSE)，Copyright 2026 walkzzz，版权与归属声明见 [NOTICE](NOTICE)。
`moon.mod` 的 `license` 字段与本文件、`LICENSE`、`NOTICE` 四处一致。

- 仓库内全部源码（含原生内存统计桩 `sysinfo/procstat.c`）均为本项目原创，未收录第三方代码、
  数据集或图片素材。
- 唯一运行时依赖为 MoonBit 标准库 `moonbitlang/core`（Apache-2.0）。
- 文档中的 `PyTorch` 仅指 API 风格参照，不包含、不衍生于其任何代码。
