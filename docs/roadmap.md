# 路线图与 Sprint 计划

版本：0.1.478

本文是申报范围之外的开发排期。判据只有一条：**每个 Sprint 结束时，仓库里多出一个可以被第三方复核的增量**——一条新断言的测试、一个真正跑通的示例、一次真发版后的 CI/注册表记录，而不是「计划完成度」。

申报的首期范围（Tensor + 25 MVP 算子 + 反向自动微分 + nn/optim + CPU reference & WASM + 示例 + 跨后端一致性 + 三 OS CI + 文档 + mooncakes 发布）已由 `scripts/check_scope.mjs` 逐条机器核验，结论见下表；它属于 Phase 0，不再计入后续排期。

| 申报条目 | 核验位置 | 现状 |
|---|---|---|
| Tensor 抽象（shape / dtype / strides / device / requires_grad） | `tensor/pkg.generated.mbti` 结构体字段 | 通过 |
| 25 个 MVP 算子 | `ops/pkg.generated.mbti`（该包共 61 个导出函数） | 通过 |
| 反向自动微分（记录 / backward / 累加 / no_grad） | `tensor` + `core` 快照，`gradcheck` 的 `check` / `assert_ok` / `check_vjp` | 通过 |
| nn 模块（Linear / Conv2d / ReLU / Softmax / BatchNorm2d / LayerNorm / Sequential） | `nn/pkg.generated.mbti` | 通过 |
| SGD / Adam / AdamW | `optim/pkg.generated.mbti` | 通过 |
| CPU reference 后端 + WASM f32 推理 | `ops/math_kernel.mbt`、`ir/backend.mbt`、`ir/wasm_subset_wbtest.mbt` | 通过 |
| MLP（784-128-10）收敛 + 小 CNN 推理 | `examples/mlp.mbt` 的 `train_mlp_mnist`、`examples/cnn.mbt` 的 `cnn_logits` | 通过 |
| CPU 与 WASM 跨后端一致性 | `examples/parity.mbt`、`train/regress_parity_wbtest.mbt` | 通过 |
| 三 OS CI | `.github/workflows/ci.yml` 三个 runner 标签 + debug/release 双矩阵 | 通过 |
| README 与使用文档 | `README.mbt.md`、`docs/usage.md`、`docs/architecture.md`、`docs/acceptance.md` | 通过 |
| 验收前发布 mooncakes.io | `moon.mod` + 注册表（`--online` 时联网核对） | 通过 |

## 节奏与发版规则

- 一个 Sprint 一个版号。版本号只增不改，历史 `## [x.y.z]` 标题永不重写。
- 每个 Sprint 的合并门槛固定为：`moon fmt --check` → `moon check --deny-warn --target all` → `moon test --target all` → 覆盖率双门（全仓 60% / 库包 80%）→ `check_release_ready.mjs --tag vX` → `check_scope.mjs` → tag → push → 等 CI 与 Release 变绿、注册表 `build=success`。
- 增量口径：要么补一条此前**从未执行过**的分支/守卫，要么补一个**对外可观察**的行为不变量；只增加行数的重构不计入 Sprint。
- 一个 Sprint 失败即回滚到上一个 tag，不做「带病发版」。
- **两条执行线**：写域与占号规则见仓库根 `AGENTS.md` 的「Concurrent agent lines」，号的归属只认
  [`release-tags.md`](release-tags.md)。占号是跑门禁**之前**的一次单文件提交、不动 `moon.mod`，
  所以窗口里已发布版本号不变、没有门会红；跑完门禁再 bump 并 `--atomic` 推 main + tag。
  撞号会暴露在那一个文件上，而不是在「门禁跑完、上传失败」那一刻。

## Phase 0.5：S 编号之前（0.1.52–0.1.147）

这一段没有 Sprint 台账：排期单位就是版本号本身，一版一件事，节律由「下一个最贵的未知」决定而不是由计划表决定。
下表的来源是 `CHANGELOG.md` 的同号段落，每行压成一句「这一版想解决什么」，不补推断、不改写结论。

判据在这一段自己长了出来，顺序是：先有示例能跑（0.1.53–0.1.59），再有可复现的训练驱动
（0.1.86–0.1.96），再有数值复核（0.1.78–0.1.81），最后才发现**验证器本身也需要被验证**
（0.1.80：`ops_check` 里 7 行从未被复核过）。0.1.118–0.1.147 是补测期，一条主线是
「覆盖率数字涨了，但涨的是哪些行」——`nll_loss`、`at`/`set_at`、`Dropout` 的遮罩、
`load_parameters` 的写一半，全是这时候被逐个数出来的。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.52 | 申报范围的底座一次立起：Tensor 抽象、25 个 MVP 算子、反向自动微分、nn/optim、CPU+WASM 双后端、三 OS CI。 |
| 0.1.53 | 示例 `cnn_backend_parity`：挑「规划器必须切段」的图去比 CPU 与 WASM，图太浅的示例证明不了后端一致。 |
| 0.1.54 | 激活层族补齐（`leaky_relu` / `GELU` / `SiLU` / `LeakyReLU`），负斜率成为参数而不是常数。 |
| 0.1.55 | 打乱与分批进 `train`（`shuffled_indices` / `epoch_batches`），用整数 LCG 而不是对序号取模。 |
| 0.1.56 | weight decay 的豁免面（`decay_skip_mask` + `exempt_rank~`）：偏置与归一化参数不该被拉向 0。 |
| 0.1.57 | `take_rows`：重复索引走 scatter-add 累加而不是覆盖，空索引得空结果。 |
| 0.1.58 | 示例 `minibatch_training`：打乱 + 分批把 loss 从 1.01 走到 0.27，证明闭环真的在学。 |
| 0.1.59 | 示例 `cnn_training`：`conv2d → relu → max_pool2d → reshape → linear` 端到端可训。 |
| 0.1.60 | `release.yml` 增 `consumer` 作业：发布后在空模块里 `import` 并跑通，仓内构建证明不了别人装得上。 |
| 0.1.61 | 行级指标下沉到 `train`（`row_argmax` / `accuracy` / `accuracy_of_logits`）。 |
| 0.1.62 | IR 算子 `take_rows`：行列表替换首轴、尾部形状保留。 |
| 0.1.63 | `nn.Identity`：让「可选分支关闭」与「真的接了一个空层」在类型上可区分。 |
| 0.1.64 | `CHANGELOG.md` 作为用户可见变更的账本立起来，并写清图 / 模型 / 检查点三种文档格式。 |
| 0.1.65 | 逐参数学习率乘子 `lr_scale`：四个优化器都接受「每参数一个倍率」。 |
| 0.1.66 | 状态文档漏了 `lr_scale`：带倍率的运行续训后静默退回全 1 倍——存下来的与接着跑的必须是同一件事。 |
| 0.1.67 | 示例 `finetune_lr_scale`：冻结 / 主干 0.1 倍 / 统一速率三臂对照。 |
| 0.1.68 | `train.EarlyStopping`：首轮损失作为基线，判据是「相对最优变差多少」而不是绝对阈值。 |
| 0.1.69 | `train.BestWeights`：早停只回答「何时停」，收尾那一轮常比历史最优更差，所以最优要单独留。 |
| 0.1.70 | `train.History`：行号即 epoch 编号，于是「loss 最好的是哪一轮」可被查询而不是被回忆。 |
| 0.1.71 | 示例 `training_curve`：曲线、最优权重与「跑了多少轮」一次导出。 |
| 0.1.72 | History 的 JSON 往返：曲线可以和它所描述的模型存在一起。 |
| 0.1.73 | `train.save(history~)` / `load_history`：一次训练产出的东西只写一个文档。 |
| 0.1.74 | `ReduceLROnPlateau`：其余调度是纯 `epoch -> lr` 函数，这一个必须按运行时指标降速。 |
| 0.1.75 | plateau 的状态持久化：权重能续、调度器不能续，等于续训后学习率曲线重新开始。 |
| 0.1.76 | `train.save(plateau~)` / `load_plateau`：中断续训要带走权重、优化器状态、调度器三样。 |
| 0.1.77 | 示例 `plateau_resume`：一次真实中断再恢复。 |
| 0.1.78 | `gradcheck.ops_check` 从 5 个激活/损失算子扩到 20 个：数值复核要覆盖全部算子，而不是挑好算的。 |
| 0.1.79 | `check_vjp`：给张量输出的算子一个可复核的形状（`check` 只收标量）。 |
| 0.1.80 | 查出 `ops_check` 里 7 行从未真正被复核过——「复核表里有这一行」不等于「这一行跑过」。 |
| 0.1.81 | `check_module`：模块级、逐参数逐元素的数值复核。 |
| 0.1.82 | `train.resume_run`：一次调用恢复权重、动量、调度器与曲线，四件事漏一件就是四份文档各自漂移。 |
| 0.1.83 | 示例改用 `resume_run`：把「应该这么用」变成「示例就是这么用的」。 |
| 0.1.84 | `max_abs_diff` / `allclose`：比较原语先落地，后面的断言才有一致的口径。 |
| 0.1.85 | 小 CNN 进跨后端一致性：只有 MLP 比得上，说明不了卷积路径。 |
| 0.1.86 | `train_epoch`：把「一个 epoch 怎么跑」固定成库函数，示例不再各写一遍。 |
| 0.1.87 | `train.fit`：多 epoch。 |
| 0.1.88 | `train.evaluate`：把模型在数据集上量一遍。 |
| 0.1.89 | 示例 `heldout_split`：3:1 划分 + 每 11 条翻一个标签，让「指标好看」付出代价。 |
| 0.1.90 | `fit_early`：预算驱动的早停。 |
| 0.1.91 | `fit_validated`：留出验证集判停，训练损失不再兼任两职。 |
| 0.1.92 | `ValidatedFitReport::to_csv`：训练与验证损失并排导出。 |
| 0.1.93 | `LrSchedule` trait + 四个调度器：把学习率从常数变成可替换的策略。 |
| 0.1.94 | `fit_early(schedule~)`：早停与调度组合。 |
| 0.1.95 | `train.anchor` / `ParameterAnchor`：写回前先校验，快照不是「记下来了」而是「能验回来」。 |
| 0.1.96 | `fit_plateau`：由损失曲线决定学习率的训练驱动。 |
| 0.1.97 | 输入不再要求恰好二维：只把首轴当 batch，其余维度原样传给模型。 |
| 0.1.98 | `clip_norm`：每批在优化器走步前按全局范数裁一次（`<= 0` 表示不裁）。 |
| 0.1.99 | `confusion_matrix`：按「真实类 × 预测类」逐对计数，总准确率掩盖不了类间错配。 |
| 0.1.100 | `evaluate_regression`：实数目标的度量（`mse` 才是训练真正最小化的量）。 |
| 0.1.101 | `row_topk` / `top_k_accuracy`：多类问题上 top-1 是不够的信息量。 |
| 0.1.102 | `fit_regression_validated`：回归版的验证驱动。 |
| 0.1.103 | 示例 `train_linear_regression`：两进两出的端到端回归。 |
| 0.1.104 | `docs/usage.md` 补到 12 节，新增「训练驱动（分类与回归）」。 |
| 0.1.105 | 同种子两次运行逐位相同：驱动不读时钟、不读全局状态，可复现是断言而不是印象。 |
| 0.1.106 | 梯度累积 `train_epoch_accum` / `fit_accum`：逻辑批按 `micro_batch` 切片前向、按逻辑批走一步。 |
| 0.1.107 | 示例 `train_accumulated_mlp`：把累积放到真正需要它的形状上。 |
| 0.1.108 | 回归版累积（`train_epoch_mse_accum` / `fit_regression_accum`）。 |
| 0.1.109 | `fit_validated_accum`：留出判停 + 切片训练。 |
| 0.1.110 | WASM 子集 32 → 33：`layer_norm` 进声明，`unsupported_reason` 里只剩 `batch_norm` 一条。 |
| 0.1.111 | `cmd/bench` 加两项：整批 MLP 与同批分 4 片的对照，累积的开销要有数字。 |
| 0.1.112 | 累积的适用条件写进代码与文档，并由两条测试从两个方向钉住。 |
| 0.1.113 | 示例 `accum_norm`：把 0.1.112 的条件变成可执行的数字。 |
| 0.1.114 | `fit_plateau_accum`：损失停涨即降速 + 切片训练。 |
| 0.1.115 | `fit_early_accum`：早停 + 切片训练。 |
| 0.1.116 | `sweep_rate_accum`：学习率搜索 + 切片训练。 |
| 0.1.117 | 「裁剪是整批的一个决定」变成可判定的事实。 |
| 0.1.118 | `check_coverage` 改双口径门槛（全仓 60% / 库包 80%，`coverage-gate@2`）：一个数字同时要求两件事时，两边都会被拉低。 |
| 0.1.119 | 48 条拒绝性与边界测试把库包覆盖率从 86.93% 推到 89.05%。 |
| 0.1.120 | `nn.BatchNorm1d`：接受 `[N, C]` 与 `[N, C, L]` 两种输入，内部统一成一份实现。 |
| 0.1.121 | 示例 `accum_norm1d`：序列归一化 + 累积。 |
| 0.1.122 | 示例 `accum_norm_reg`：回归任务上的同一组合。 |
| 0.1.123 | 把回归探针扩成两种视图：同一批数据的两种排布都要等价。 |
| 0.1.124 | 「累积形态一览」表补一列「断言的测试」：文档里的每条主张都要能点回用例。 |
| 0.1.125 | 激活层补 5 条直接用例：此前只经 `Module` 间接验证。 |
| 0.1.126 | `ops/loss_wbtest.mbt`：`nll_loss` 此前一条测试都没有。 |
| 0.1.127 | `reshape` 的 `-1` 推断四条失败路径。 |
| 0.1.128 | `cat` 只校验了秩：`[[2,2],[1,3]]` 被拼上一个形状不对的结果。 |
| 0.1.129 | usage 补「形状编辑」：`reshape` / `unsqueeze` / `squeeze` / `cat`。 |
| 0.1.130 | 包根 `VERSION` 常量停在 0.1.0 而 `moon.mod` 已到 0.1.129——两处版本号开始各说各话。 |
| 0.1.131 | 优化器检查点「被手工编辑或外来工具改过」的拒绝面。 |
| 0.1.132 | 参数组学习率乘子的拒绝文案。 |
| 0.1.133 | `Dropout` 每次前向的遮罩完全相同：`apply` 每次新建随机流，于是 dropout 恒等。 |
| 0.1.134 | `load_parameters` 边校验边写：校验到一半失败时，模型已被写坏一半。 |
| 0.1.135 | `Model::new` 的校验分支。 |
| 0.1.136 | `model_from_json_string` 的信封解析。 |
| 0.1.137 | `at` / `set_at` / `flat_index` 此前一行测试都没有。 |
| 0.1.138 | 初始化策略此前只验过一两处闭式值。 |
| 0.1.139 | `train_epoch_accum` 一族的守卫。 |
| 0.1.140 | 循环层（`GRUCell` / `LSTMCell`）的守卫首次被执行。 |
| 0.1.141 | 发布门禁补上 `pkg.generated.mbti` 的版本比对：`v0.1.140` 的 CI 因此红过。 |
| 0.1.142 | 两个池化层的 `Module` 表面（此前零执行）。 |
| 0.1.143 | 四个优化器与两个裁剪辅助函数的构造守卫。 |
| 0.1.144 | top-k 用例只断言异常类型、不断言文案与边界。 |
| 0.1.145 | 两个容器（`Sequential` / `ModuleList`）的表面。 |
| 0.1.146 | `check_scope`：把申报的十一项声明逐条机器核验。 |
| 0.1.147 | `formal/`：Lean 4 把 kernel 依赖的假设写成可检查的命题。 |

## Phase 1：数值内核的可信度（S1–S3）

目标是把「算子写完了」变成「算子在任何形状、任何 dtype 下都算对了」。

### S1 边界形状清扫（0.1.148，已完成）

- 交付：`ops` 逐元素与归约算子在「1 元素 / 空尾维 / 广播到标量 / 极端 stride」四类形状上的行为测试。
- 判据：广播不匹配的拒绝文案带两侧形状；空张量归约给出与 PyTorch 一致的定义值（`sum→0`、`max→拒绝或 -inf` 二选一并钉死）。
- 退出：新增测试全绿，覆盖率不下降。
- 实测（0.1.148）：6 条新测试；`mean` / `max` / `min` / `argmax` 在空张量上从 panic 或 `NaN` 改为带形状文案的 `InvalidArgument`，`sum` 保持加法单位元 0，广播失配文案带两侧形状；测试 717 → 723。

### S2 混合精度语义（0.1.150，已完成）

- 交付：F16 / BF16 存储与 F32 计算的边界测试——哪些算子按 F32 计算后再降位、哪些直接拒绝。
- 判据：量化误差上界写成断言，而不是「约等于」。
- 退出：`dtype` 相关拒绝路径全部有文案断言。
- 实测（0.1.150 首批）：F16 存储取整规则、`add` 单次取整（半值远离零）、`matmul`/`softmax` 误差上界（半个 ulp，`4.88e-4`）、I32 向零截断、BOOL 折叠成标志位，以及 `add`/`mul`/`matmul` 三条 `DTypeMismatch: operands have different dtypes: <a> vs <b>` 文案；共 7 条测试。BF16 批次（0.1.150）：8 位有效位随指数缩放（`0.1 → 0.10009765625`、`1/3 → 0.333984375`、`1234.5 → 1232`），`matmul` 误差上界 `5e-3`（三次舍入之和），`softmax` 和值 `0.998046875`（一个 2^-8 步长），并记录了三处混合 dtype 拒绝文案；同时把 `softmax` / `log_softmax` 对 I32 / BOOL 从「截断成 0、和值为 0」改为 `InvalidArgument: softmax expects a float dtype, got i32`。

### S3 数值稳定性（0.1.151，已完成）

- 交付：`softmax` / `log_softmax` / `bce_with_logits` / `layer_norm` 在 `1e4` 量级输入上的溢出行为测试。
- 判据：无 NaN/Inf 泄漏；与稳定实现（减最大值）逐位或按 `1e-6` 对齐。
- 退出：稳定性回归测试纳入 CI 常规路径。
- 实测（0.1.151）：`softmax` / `log_softmax` 在 `1e4` 上保分布（和值偏差 `< 1e-6`），`±1e4` 极差给出 `[1, 0]` 与 `[0, -20000]`（不走 `log(0) = -inf`）；`bce_with_logits` 对「高置信且正确」返回 0、对「高置信且错误」返回 `1e4`（朴素 `log(sigmoid)` 实现会给 `∓inf`）；`layer_norm` 在 `1e4` 偏移下保住 `0/1/2` 的区分度（`±1.2247356`）；存储层在 f32 边界饱和（`1e39 → Infinity`）。同时记录一项跨后端事实：`wasm`/`js` 的快速 `exp` 与 `native` 的 libm 相差 1 个 f32 ulp（`0.7310585379600525` vs `0.7310585975646973`），断言宽度取 `1.5e-7` 而非逐位相等。

## Phase 2：训练闭环的可靠性（S4–S6）

目标是让「训练能收敛」变成「训练在任何中断/恢复/混合策略下都可复现」。

### S4 断点续训全覆盖（0.1.152，已完成）

- 交付：`SGD`（含动量、Nesterov）、`Adam`、`AdamW`、`RMSprop`、`ReduceLROnPlateau` 的状态序列化—恢复—续跑一致性测试。
- 判据：中断续跑与不中断的末轮损失、参数逐位相等。
- 退出：五条优化器路径都有该断言。
- 实测（0.1.152）：五条路径全部逐位相等——SGD+Nesterov（5+5 步）、RMSprop（4+4）、AdamW（3+3，含解耦权重衰减）、双参数 Adam（3+3，耦合损失，防槽位错配）、`ReduceLROnPlateau` + SGD（8 epoch，调度与优化器同时存档恢复，速率序列、`reductions`、`best_metric`、`bad_epochs` 全部与不中断运行一致）。断言用 `.abs() == 0.0`，不给容差。

### S5 梯度累积与真实批的等价边界（0.1.153，已完成）

- 交付：把「切片等价」从分类/回归扩展到带统计量的层（BatchNorm 训练态）与带随机性的层（Dropout），明确写出**不等价**的量化幅度。
- 判据：等价情形逐位或 `1e-6`；不等价情形给出可复现的数字上界并写进文档。
- 退出：`docs/acceptance.md` 增补「哪些层在切片下不等价」的结论段。
- 实测（0.1.153）：`Linear` 堆叠切片逐位相同（差 `0.0`）；`micro_batch=4` 累积与整批参数的 `dw`/`db` 均为 `0.0`；训练态 `BatchNorm2d` 切片最大差 `0.758`（方向系统性）；训练态 `Dropout` 元素差恒为 `0` 或 `2.0`，推理态两者都是 `0.0`。结论表已写入 `docs/acceptance.md` 第 9 节。

### S6 学习率调度组合（0.1.154，已完成）

- 交付：`StepLR` / 余弦 / warmup / plateau 两两组合下的调度序列测试。
- 判据：任意组合在 40 个 epoch 上的速率序列与手算表逐项相等。
- 退出：组合矩阵测试纳入 CI。
- 实测（0.1.154）：5 条测试，全部对照手算表逐项断言——`StepLR(0.4, 10, 0.5)` 四段十进制台阶（`0.4/0.2/0.1/0.05`，边界处 `lr(10) == lr(9) / 2`，段内恒定）；`WarmupCosineLR(0.3, warmup=5, t_max=40)` 爬升 `0.06/0.12/0.18/0.24/0.3`、交接处 `lr(5) == lr(4)` 无跳变、半程在 `22.5`（22 高于 `0.15`、23 低于）、`t_max` 起精确落到 `0.0`、峰后单调不增，并按闭式 `0.3*(1+cos(3π/7))/2` 校对 epoch 20（容差 `1e-15`）；warmup 与 `StepLR` 相乘只缩放台阶不动边界（`at(10) == at(9) / 2`）；`ReduceLROnPlateau(1.0, factor=0.5, patience=1)` 在 40 个恒定 metric 上 `reductions=19`、`rates[39] = 0.5^19 = 1.9073486328125e-6`、每次变化必为「持平或恰好一半」，metric 每轮改善时 `reductions=0`；最后一条钉死「组合是乘积而非替换」——warmup 2 的 `0.36` 与 plateau 的 `0.5` 相乘得 `0.18`，若被替换成 `0.36` 则两者相差整 2 倍，且该差异只在 warmup 窗口内可见。测试 754 → 759。

## Phase 3：部署路径（S7–S8）

目标是让 WASM 不只是「一致」，而是「能带走」。

### S7 模型包端到端（0.1.155，已完成）

- 交付：训练 → 导出 → 独立进程加载 → 推理逐位一致的端到端用例，覆盖 `Linear/ReLU` 之外的 `Conv2d` 与池化。
- 判据：导出产物自包含；重载后与训练时同一输入的输出差为 0。
- 退出：`examples/export.mbt` 覆盖面写进 README。
- 实测（0.1.155）：`examples/conv_bundle.mbt` 把同一套导出/重载路径扩到卷积网——`conv2d(1→2, k3, p1) → relu → max_pool2d(2) → reshape(18) → linear(18→3)`，`nn.Conv2d` 的 `[out, in, k, k]` 与 `ops.conv2d` 一致故**不做转置**（与 `Linear` 必须转置形成对照，规则按算子而非全局）。两条独立文档（`max_pool2d` / `avg_pool2d`）各自声明算子，重载后对 3 组探针输入的 logits 与 eager 模型逐位相等（差 `0.0`），同时另一个测试实测两种池化在同一权重下 logits 确有差异（`> 0`），因此「同时与两者相符」不是同义反复。

### S8 WASM 推理基准（0.1.156，已完成）

- 交付：`cmd/bench` 增加 WASM 目标下的推理耗时段（同一模型、同一输入）。
- 判据：只有绝对耗时与相对倍率，不做跨机器回归门（抖动不可控，已在 `docs/benchmarks.md` 说明）。
- 退出：基准结果进 `docs/benchmarks.md`。
- 实测（0.1.156）：新增独立可执行 `cmd/convbench`（同一卷积网、同一个 `1x1x6x6` 输入，20 次/轮、5 轮取最小）测三条路径——eager 模块前向、手写同序算子链（用重载后的权重）、bundle 前向。native `0.0221 / 0.0173 / 0.0120` ms，wasm `0.0342 / 0.0306 / 0.0273` ms；`bundle/eager` 为 `0.54x` / `0.80x`。结论：服务端路径不比训练态调用贵（重载权重无梯度历史，无 tape）。门禁 `scripts/check_convbench.mjs` 只校验三条路径齐备与比率有限正数，不设耗时阈值（跨机抖动）。

## Phase 4：生态衔接

### S9 最小可用示例与文档防漂移（0.1.157，已完成）

- 交付：`moon add walkzzz/torch` 之后可复制的三行前向，并且在仓库里是可编译、被断言的代码。
- 判据：README 的示例与编译进测试的版本逐字一致；示例输出等于手算的 `x @ w^T + b`。
- 退出：文档漂移由 CI 拦截。
- 实测（0.1.157）：`examples/minimal.mbt` 用 `// BEGIN/END quickstart` 标记包住三行；`examples/minimal_wbtest.mbt` 断言形状 `[1, 3]`、与手算 `matmul + bias` 逐元素差 `< 1e-6`、三次列值不全相等（不是常量张量）、两次调用逐位相同。`scripts/check_quickstart.mjs` 把 README `<!-- quickstart -->` 后的第一段 `moonbit` 码块与源码标记区间做归一化比较（去注释、去空行、去行尾空白），并要求有效行数 ≤ 5；`--self-test` 先自检两侧解析器。CI `quality` 作业新增 `Quickstart drift` 步骤。


### S10 使用边界页（0.1.158，已完成）

- 交付：把分散在 acceptance/benchmarks/各测试文件里的实测边界汇总为 `docs/limits.md`，每条带证据路径。
- 判据：页内每个反引号路径真实存在；README 链接到该页；页内保留「明确不做」一节。
- 退出：`scripts/check_limits.mjs` 进 CI `quality` 作业。
- 实测（0.1.158）：15 条证据路径（`ops/*_wbtest.mbt`、`train/*_wbtest.mbt`、`optim/*_wbtest.mbt`、`examples/*.mbt`、`cmd/*`、`docs/*.md`）全部存在；`--self-test` 先自检提取器，避免「解析失败 = 全通过」。
- 若上游出现标准张量接口提案，评估对齐成本后单列 Sprint。

### S11 优化器分支语义（0.1.159，已完成）

- 交付：`SGD` 的六个可选分支（动量、Nesterov、权重衰减豁免、逐参数学习率、逐参数范数裁剪、按值裁剪）各有一条等式判据，参数校验三条文案逐字比对。
- 判据：同一梯度下 plain / momentum / nesterov 三步互不相等；`exempt_rank=1` 只豁免低秩参数；`lr_scale` 与 `set_learning_rate` 相乘而非覆盖；`momentum=1.0`、`lr=0`、无动量的 Nesterov 均被拒绝并给出原因。
- 退出：`optim/sgd.mbt` 行覆盖 62/77 → 70/77，`moon test --target all` 775/775。
- 实测（0.1.159）：7 条测试全部断言显式数值（`0.8` / `0.62` / `0.675`、`0.95` vs `1.0`、`0.8/0.9` 与 `0.4/0.7`），容差 `1e-6` 只因内部以 `f32` 存储；越界点 `momentum=1.0` 走拒绝路径而非静默裁剪。

### S12 计划审计的反例集（0.1.160，已完成）

- 交付：`ExecPlan::audit` 认识的每一种不一致（条目数、id 数、非节点、段内错序、段覆盖、后端不支持）各有一个专门构造的计划，错误文案逐字断言。
- 判据：6 条测试的期望字符串与实现完全一致；`ir/audit.mbt` 行覆盖从 32/42 升到满覆盖。
- 退出：`moon test --target all` 781/781；全仓覆盖 77.47%。
- 实测（0.1.160）：错序段与覆盖不足同时触发时两条句子按发现顺序出现；空段列表只报覆盖、不报边界拷贝；把 `argmax` 强派给 `wasm` 的句子与自动分配后的 `is_executable=true` 成对照，说明报的是分配而非算子。

### S13 `topk` 边界语义（0.1.161，已完成）

- 交付：rank-0、并列、全等行、`k = 行长`、`permute` 后的非连续输入五条边界，值、索引与梯度全部写成等式。
- 判据：并列时低索引在前（两个方向一致）；非连续输入按 stride 读取并把梯度送回原张量的对应槽位；结果保持输入 dtype 与 device。
- 退出：`ops/topk.mbt` 剩余未覆盖行在 `docs/limits.md` 中被解释为结构性不可达。
- 实测（0.1.161）：`[3,1,3,2]` 取 2 得 `[3,3]/[0,2]` 与 `[1,2]/[1,3]`；`permute([1,0])` 的列最大 `[4,5,3]`、索引 `[1,0,0]`，梯度 `[0,1,1,1,0,0]`。

### S14 归一化的训练/推理分界（0.1.162，已完成）

- 交付：`BatchNorm2d` 的训练态折叠与推理态读取、`LayerNorm` 的散布不变性与常值行、以及 `Sequential.set_training` 这条用户路径，全部写成等式。
- 判据：推理态数值只由 running buffers 决定（`rm=1`、`rv=4`、`eps=0` 时 `[3,5] → [1,2]`）；训练一批后 `momentum=1.0` 的 buffers 完全替换，推理结果随之变为 `(x-2)/sqrt(2/3)`；零方差通道给出 `0` 而不是 `NaN`。
- 退出：`nn/norm.mbt` 行覆盖 46/52 → 50/52。
- 实测（0.1.162）：批 `[2,6]` 在 `momentum=0.5` 下两次训练把 `rm` 从 `0` 推到 `2`、`3`，`rv` 从 `1` 推到 `2.5`、`3.25`；`Sequential` 切回训练态后同一输入得 `[-1,1]`。

### S15 后端声明与成本模型的算术（0.1.163，已完成）

- 交付：`wasm` 子集的计数（33/40）、7 个排除项名单与 5 条理由的质量、三种成本（元数据 `0`、逐元素、重计算）、参考后端的全声明，以及降级程序的行序，各一条断言。
- 判据：`matmul` 在 `[8,8]` 上 wasm `384` > cpu `256`，这条不等式解释了调度器为何把重计算留在 `cpu-ref`；三个窗口算子共用一条理由是有意的，测试显式允许并断言这种共用。
- 退出：`ir/backend.mbt` 32/42 → 满覆盖。
- 实测（0.1.163）：`relu` 为 cpu `64` / wasm `32`，`matmul` 为 `256` / `384`；降级程序首行 `# lowered for cpu-ref: 2 nodes`，`relu` 行在 `add` 行之前。

### S16 错误信息速查与文案门禁（0.1.164，已完成）

- 交付：`docs/errors.md` 收 15 条最常见的 `TorchError` 文案，按「消息 → 条件 → 处理 → 实现位置」排列；`scripts/check_errors.mjs` 逐条核对消息仍能在源码里逐字找到。
- 判据：任一条消息被改写而文档未跟即失败；右列路径必须存在；解析到的消息少于 12 条即失败；`--self-test` 先验证行解析器。
- 退出：CI `quality` 新增 `Error catalogue` 步骤，与 `Quickstart drift`、`Limits evidence` 同一性质。
- 实测（0.1.164）：15 条消息全部命中；把任一消息改一个词后 `errors-gate@1` 报 `docs/errors.md` 与源码不一致。

### S17 形状推断的拒绝集合（0.1.165，已完成）

- 交付：`OpKind::infer_shape` 的每一种拒绝各一条断言，共 7 条测试覆盖 arity、`matmul` 秩与收缩维、`linear` 权重秩与末维、`reshape` 负值与元素数、`conv2d` 四类、两种池化、`permute`/`pad`/`topk` 参数、`sdpa` 三条形状关系。
- 判据：逐字比较 `e.to_str()`（含 `InvalidArgument` / `ShapeMismatch` 前缀），因此文案改写会红。
- 退出：`ir/shape_infer.mbt` 行覆盖 224/252 → 238/252。
- 实测（0.1.165）：三操作数算子的 arity 检查先于布局检查——补上 bias 才能触发布局文案，测试把这一顺序写明；`avg_pool2d` 与 `max_pool2d` 的「窗口过大」判定条件不同，两条路径各自覆盖。

### S18 读取器的语法与拒绝集合（0.1.166，已完成）

- 交付：`graph_from_json` 的每一种拒绝各一条断言，共 6 条测试覆盖文档级（非对象、缺/坏 `format`、缺数组字段、`inputs` 元素形态、空 `inputs`）、节点级（非对象、缺 `op`、`attrs`/`text`/`shape`/`inputs` 的类型与缺失）、索引位的整数性与数值位的数字性，以及 JSON 解析失败的带前缀文案。
- 判据：逐字比较 `e.to_str()`；字段检查顺序（`format` → `inputs` → 节点对象 → `op` → `attrs` → `text` → `shape` → `inputs`）作为契约写明，顺序变化即红。
- 退出：`ir/serialize.mbt` 行覆盖 122/166 → 138/166。
- 实测（0.1.166）：空 `inputs` 与缺 `inputs` 必须分成两句——合并会让「模型没有输入」被误报成「字段漏写」。

### S19 `avg_pool2d`：分母与反向累加（0.1.167，已完成）

- 交付：`ops/avg_pool_sprint19_wbtest.mbt`（4 条）覆盖四句几何拒绝、重叠与平铺两种前向、重叠窗口的反向累加、以及不重叠时的单次贡献。
- 判据：前向逐元素相等；反向断言角 `0.25` / 边 `0.5` / 心 `1.0`——比值即覆盖次数，赋值式反向会在此处塌成单值。
- 退出：`ops/pool.mbt` 行覆盖 22/26 → 25/26；`out_h <= 0` 一支记为不可达守卫。
- 实测（0.1.167）：默认 `stride = kernel` 与显式 `stride=1` 是两条不同路径，前者平铺、后者重叠，测试分别固定。

### S20 广播索引与维度解析（0.1.168，已完成）

- 交付：`ops/broadcast_sprint20_wbtest.mbt`（5 条）固定 `broadcast_index_map` 的四种广播形态与 `coords_of` 的逆运算，`resolve_dim` 的负索引与越界文案，以及 `dtype` / `device` 两类不匹配的拒绝。
- 判据：映射逐项相等（`[2,3] ← [2,1]` 为 `[0,0,0,1,1,1]`，目标是被广播算子而非输出）；`coords_of` 在每个形状上满足 `Σ coord*stride == flat`。
- 退出：`ops/util.mbt` 行覆盖 25/28 → 27/28；零 stride 分支记为不可达。
- 实测（0.1.168）：越界文案保留调用者写的负数（`-4`）而非规范化后的 `-1`；`cpu` 与 `cuda:0` 相加在同 dtype 下走设备检查、报出两侧设备名。

### S21 广播的反向：累加而非赋值（0.1.169，已完成）

- 交付：`ops/broadcast_grad_sprint21_wbtest.mbt`（5 条）覆盖 `add` / `mul` / `div` 三种广播反向、标量操作数、以及同一叶子经两条路径后的梯度累加。
- 判据：`[2,1]+[1,3]` 的 `dx=[3,3]`、`dy=[2,2,2]`；`mul` 的 `dx=[6,6]`、`dy=[3,3,3]`；`div` 的 `dx=0.75`、`dy=[-3,-0.75]`。赋值式反向会把 `dy` 写成 `[2,2,2]`，形状与总和都对，只有逐元素比较能抓到。
- 退出：测试 820 → 825，覆盖率不变（广播分支已被既有测试走通，本轮增量在断言强度）。
- 实测（0.1.169）：标量操作数 `ds=[6]` 说明标量轴也被求和；同形快路径与广播路径对同一叶子累加得 `3`。

### S22 梯度检查器自身的失败方式（0.1.170，已完成）

- 交付：`gradcheck/gate_sprint22_wbtest.mbt`（5 条）覆盖数值导数对已知二次型的复现、默认容差下的一致判定、低于 f32 噪声底的容差下的不一致判定与 `assert_ok` 文案、三种输入拒绝、以及 `check_vjp` 的余切形状校验与非对称余切通过。
- 判据：`atol=rtol=1e-9` 时 `ok` 必须为 `false`——若恒真，说明报告没有读数值；`assert_ok` 的消息须含实测 `max_abs` 与 `over 3 entries`。
- 退出：`gradcheck/gradcheck.mbt` 行覆盖 46/68 → 49/68。
- 实测（0.1.170）：非对称余切 `[0.3,-1.7,2.1]` 才能覆盖 Jacobian 的非对角项；`w = ones` 只看到行和，交换输出坐标的错误反向会漏过。

### S23 卷积的填充与边界反向（0.1.171，已完成）

- 交付：`ops/conv_pad_sprint23_wbtest.mbt`（5 条）覆盖填充前向的手算值、边界窗口的可见元素数、填充反向的输入/核梯度与总量守恒、`stride=2` 下的角部重叠、填充后的核下界，以及偏置长度校验。
- 判据：`2x2` 输入 + `2x2` 全 1 核 + `padding=1` 得 `[[1,3,2],[4,10,6],[3,7,4]]`；反向输入梯度全 `4`、核梯度全 `10`，且 `4×10` 等于输出总和 `40`。
- 退出：`ops/conv.mbt` 行覆盖 66/73 → 67/73。
- 实测（0.1.171）：`stride=2` + `padding=1` 时四个窗口各只压住一个角，输出恰为输入 `[1,2,3,4]`——直觉相反，只有算过才知道。

### S24 einsum spec 的文法与形状（0.1.172，已完成）

- 交付：`ir/einsum_spec_sprint24_wbtest.mbt`（5 条）覆盖 spec 往返、五类文本拒绝、四类属性解码拒绝、形状推断的四类错误（秩、共享维、对角、输出标签）。
- 判据：`einsum_spec(einsum_attrs(s)) == s` 逐字；错误文案含原 spec，便于用户定位；对角形式报「不支持」而非形状错误。
- 退出：`ir/einsum.mbt` 行覆盖 105/111 → 108/110。
- 实测（0.1.172）：逗号规则是显式的——`ij,,jk->ik` 与 `ij,jk->i,k` 分别命中「逗号重复」与「逗号在箭头之后」。

### S25 训练历史文档的文法（0.1.173，已完成）

- 交付：`train/history_json_grammar_sprint25_wbtest.mbt`（5 条）逐字断言文档级四句、行级四句与 JSON 解析失败前缀，并固定写侧的字段省略行为。
- 判据：`metric` 缺失与非数值分属两句；epoch 检查先于 loss；`"metric"` 在只一行有时只出现一次（省略而非 `null`）。
- 退出：`train/history_json.mbt` 行覆盖 47/55 → 53/55。
- 实测（0.1.173）：把 epoch 缺号当补齐会让 `best_epoch` 指向错行，因此 `claims epoch 1, expected 0` 是独立句子而非通用「格式错误」。

### S26 卷积层的导出路径（0.1.174，已完成）

- 交付：`nn/conv_export_sprint26_wbtest.mbt`（3 条）固定 `weight()` / `bias_tensor()` 交出的是层的存储（就地改核即改前向）、参数表顺序、无偏置形态，以及核与偏置各自经张量文档往返不变。
- 判据：形状与数值相等的断言对副本同样成立，因此以「就地改核 → 前向变化」作为「同一存储」的直接证据。
- 退出：`nn/conv.mbt` 行覆盖 18/21 → 20/21。
- 实测（0.1.174）：`parameters()` 的 `[0]`/`[1]` 与两个取值器逐元素相等，导出器因此可以只依赖公开 API。

### S27 相等掩码的两种属性（0.1.175，已完成）

- 交付：`ops/equal_mask_sprint27_wbtest.mbt`（5 条）——逐元素掩码、广播掩码、掩码的常量性（双操作数可导时仍 `requires_grad=false`）、掩码驱动 `select` 并让梯度只走被选中的分支、跨类型拒绝。
- 判据：`equal_mask` 此前已导出但零测试；本轮同时固定「像算术算子一样广播」与「不带梯度」两条类型看不见的契约。
- 退出：`ops/elementwise.mbt` 行覆盖 85/109 → 95/109。
- 实测（0.1.175）：`[2,3]` 对 `[3]` 得 `[1,1,1,1,0,1]`；`select` 路径下 `x.grad=[1,0,1]`、`pad.grad=[0,1,0]`。

### S28 续训的行号与学习率（0.1.176，已完成）

- 交付：`train/accum_resume_sprint28_wbtest.mbt`（6 条）——续训行号从曲线续上、调度器按曲线索引给速率、`to_epoch_report()` 六字段映射、空 epoch 的零值守卫、切片计数含短尾、两个切面驱动的负 epoch 拒绝。
- 判据：`fit_accum` 的 `history?`/`schedule?` 都是可选参数，签名单上看不出「行号与速率来自曲线」；用 `StepLR(0.1, step_size=1, gamma=0.5)` 让优化器持值直接说出驱动问到的索引（`0.05` → 续训后 `0.025`）。
- 退出：`train/accum.mbt` 行覆盖 114/132 → 123/132。
- 实测（0.1.176）：批 10 切 4 得 `slices=3`；朴素 `batch_size/micro_batch` 会答 2。

### S29 算子拼写表（0.1.177，已完成）

- 交付：`ir/op_spelling_sprint29_wbtest.mbt`（6 条）——40 个变体的 `to_str` ↔ `parse` 往返、四条非 snake_case 拼写、拼写唯一性、拼写字符形状、未知拼写的 `InvalidArgument` 文案（含读侧文档级验证）。
- 判据：写侧与读侧是两张函数而不是一张表，只有在文件落盘再读回时才暴露不一致；用「全表往返 + 长度 40」把「新增变体忘写分支」变成必然失败的测试。
- 退出：`ir/serialize.mbt` 行覆盖 138/166 → 166/166（满覆盖）。
- 实测（0.1.177）：`"op":"warp"` 的文档报 `InvalidArgument: unknown op warp`，与文法错误 `IoError: …` 分属不同句子。

### S30 形状推断的拒绝语义（0.1.178，已完成）

- 交付：`ir/shape_refusal_sprint30_wbtest.mbt`（6 条）——错秩操作数、embedding 表秩、permute 轴数与越界（原样回显 `-9`）、池化窗口两段检查、concat 轴宽与秩、节点越界读取。
- 判据：`InvalidArgument`（图写错，形状无从挽救）与 `ShapeMismatch`（各自合法但合不到一起）必须分开，因为它决定读者去改图还是改参数。
- 修复：IR 侧 `MaxPool2d` 补上除法前的「窗口大于输入」检查——原先整数截断让越界图通过推断、到执行才失败。
- 退出：`ir/shape_infer.mbt` 行覆盖 238/252 → 248/253；`oh<1` 之后的守卫成不可达分支，记入 `docs/limits.md`。

### S31 stack 的四种拒绝与轴解析（0.1.179，已完成）

- 交付：`ops/stack_refusal_sprint31_wbtest.mbt`（6 条）——空列表、秩不同、维不同（带两个形状与列表下标）、类型不同（stack/concat 各一句）、轴解析含负轴与越界（报结果秩）、按片梯度路由。
- 判据：`stack` 沿新轴堆叠，没有哪个轴能吸收维度差异，因此「秩」「维」「类型」必须是三句不同的拒绝；维度那句必须同时给出实际与期望形状，否则调用者只能拆图。
- 退出：`ops/index.mbt` 行覆盖 113/117 → 117/117（满覆盖）。
- 实测（0.1.179）：`dim=3` 对秩 2 输入报 `dimension 3 out of range for rank 3`——校验用的是结果秩，比输入秩大一。

### S32 优化器状态的三级拒绝（0.1.180，已完成）

- 交付：`optim/state_payload_sprint32_wbtest.mbt`（5 条）——缺 `kind`/`momentum`/`velocity` 三句、负步数（SGD 与 RMSprop）、plateau 非对象/缺标/错标、`rate` 越出 `(0, base]`、负计数器（含 `-0.5` 截断陷阱）。
- 判据：`IoError`（文档不成形，无法比对）与 `InvalidArgument`（文档可读但数值不成立）必须分开；计数器判负必须在 `to_int()` 之前，否则 `-0.5` 静默变 `0`。
- 退出：`optim/state.mbt` 行覆盖 205/210 → 210/210（满覆盖）。
- 实测（0.1.180）：`plateau rate 0` 与 `0.5`（base `0.1`）同句拒绝，`0.1` 本身合法。

### S33 续训文档的读入面（0.1.181，已完成）

- 交付：`train/training_doc_sprint33_wbtest.mbt`（6 条）——文档形态三句、字段缺失四句（含 `step` 为字符串）、三个不可能的计数、`save` 的负 epoch 守卫、嵌套 `optimizer_state()` 直接喂新优化器、可选段缺失与两段同时往返。
- 判据：`peek` 必须能在不建模型的前提下回答「第几步、当时速率」，且负数检查必须发生在写权重之前；`optimizer_state()` 交出的必须是优化器自己的 `mtorch-optimizer/1` 文档，否则「联合恢复通过、矩估计为空」这种错误无法被任何单侧断言发现。
- 退出：`train/training_state.mbt` 行覆盖 108/121 → 118/121；余下三行为写入侧嵌入守卫（结构上不可达），已记入 `docs/limits.md`。
- 实测（0.1.181）：`epoch=0` 是合法首存，守卫只针对符号；可选段缺失是 `IoError` 而非空对象。

### S34 模块级梯度检查的抛出层（0.1.182，已完成）

- 交付：`gradcheck/module_assert_sprint34_wbtest.mbt`（4 条）——抛出层返回张量数、失败信息带下标与形状、未进图参数的零填充、冻结参数的前置拒绝（表格层与抛出层同一句）。
- 判据：失败信息必须能指到「第几个参数、什么形状」，否则读者只能二分排查；未使用参数必须留行且为 `0.0`，跳过会让「什么都没接」显示为全绿。
- 退出：`gradcheck/module_check.mbt` 行覆盖 33/46 → 46/46（满覆盖）。
- 实测（0.1.182）：负 `atol` 不足以让正确模块失败（判定还有 `max_rel <= rtol` 一支），验证失败路径须同时把 `rtol` 设负；`@nn.Module` 是 readonly trait，包外无法自建模块，零填充改用「损失只建立在 `parameters()[0]`」触发。

### S35 自检入口与「忽略输入」的函数（0.1.183，已完成）

- 交付：`gradcheck/self_check_sprint35_wbtest.mbt`（4 条）——5 份报告全 `ok` 且 `checked` 为 `5/5/5/5/3`、两次调用逐位相等（固定样本）、函数忽略输入报 `backward produced no gradient`、常函数的数值梯度确实全零。
- 判据：样本固定才有跨目标可比性；「零等于零」不能算通过——解析侧拿不到梯度时必须抛错，否则检查器会把「什么都没接」判为完美。
- 退出：`gradcheck/gradcheck.mbt` 行覆盖 49/68 → 68/68（满覆盖）。
- 实测（0.1.183）：`numerical_grad` 对常函数给全零，拒绝完全来自解析侧。

### S36 设备搬运与图连接（0.1.184，已完成）

- 交付：`tensor/device_move_sprint36_wbtest.mbt`（5 条）——值/类型/梯度标记保留且缓冲为副本、`to` 后反传梯度原样回到源、`no_grad` 内断开连接、`detach` 共享缓冲、`l2_distance` 的双向值与形状拒绝。
- 判据：搬运必须同时「复制缓冲」与「保持图」；这两点在数值上不可见，只能靠写穿与反传分别验证。
- 退出：`tensor/tensor.mbt` 行覆盖 58/75 → 73/76。
- 实测（0.1.184）：**修掉真实缺陷**——`to()` 原先无条件挂 `parents`/`grad_fn`，`no_grad` 内会产出「`requires_grad=false` 却带 `grad_fn`」的对象；现改为仅在结果需要梯度时连接。

### S37 视图拒绝与区间构造边界（0.1.185，已完成）

- 交付：`tensor/create_view_sprint37_wbtest.mbt`（4 条）——`transpose` 的负轴/越界同句、`t()` 的秩 2 限制与转置语义、`arange` 的 `ceil` 计数与空区间、`eye(3)`/`eye(0)`。
- 判据：轴号错误必须在建图前拒绝；`arange` 的上界严格排除（`[0,1)` 步长 0.25 是 4 个元素）；空区间是合法输入而非错误。
- 退出：`tensor/create.mbt` 行覆盖 60/67 → 66/67，`tensor/view.mbt` 86/89 → 88/89；余下 `seed_bytes` 补零分支不可达，已记入 `docs/limits.md`。

### S38 `fast_ln` 的退化输入（0.1.186，已完成）

- 交付：`numerics/fast_log_sprint38_wbtest.mbt`（3 条）——四个 IEEE 特例、次正规输入（与「未缩放会退化成 `ln(1.5)`」的对照断言）、正常区间精度含 `sqrt(2)` 分界点。
- 判据：位级实现漏掉一支不会报错，只会返回一个看起来正常的数；因此必须同时断言「值正确」与「错误路径的量级差」。
- 退出：`numerics/fastmath.mbt` 行覆盖 24/30 → 28/30；余下两行为 `#cfg(not(target="native"))` 的转发，已记入 `docs/limits.md`。

### S39 计算图的叶子 / 材料化 / 拒绝 / 失活分支（0.1.187，已完成）

- 交付：`tensor/autograd_sprint39_wbtest.mbt`（6 条）——`is_leaf` 与 `copy()` 的叶子语义、`grad_tensor` 的快照与形状不符降级、常量上的 `backward` 拒绝先于遍历、直通估计造成的失活分支、`zero_grads` 后图仍可二次反传。
- 判据：`acc_grad` 不写梯度时父节点的 `grad` 保持 `None` 而不是零——「缺失」与「为零」对优化器是两件事，遍历必须把前者当跳过。
- 退出：`tensor/autograd.mbt` 行覆盖 52/56 → **56/56**（`match node.grad { None => () }` 一臂首次被执行）。

### S40 序列化的 dtype / device 词表与校验和（0.1.188，已完成）

- 交付：`tensor/format_dtype_sprint40_wbtest.mbt`（4 条）——六个 dtype 的往返、wasm 设备名跨两跳、未知 dtype/device 的报错、校验和篡改与缺失字段。
- 判据：词表两端的 `match` 必须同步；`checksum` 缺失是「文件不合规」而非「不校验」，两者混为一谈会让损坏的文件静默通过。
- 退出：`tensor/format.mbt` 行覆盖 108/114 → **114/114**。

### S41 算子表的一行失败不拖垮整表（0.1.189，已完成）

- 交付：`gradcheck/op_row_sprint41_wbtest.mbt`（3 条）——抛错行变成带 `note` 的失败行、协向量形状不符、同表健康行不受影响。
- 判据：诊断工具的失败路径是「导数已经错了」之前没人走的路径；清零报告保证聚合时不会把失败行算成比较过的行。
- 退出：`gradcheck/ops_check.mbt` 行覆盖 123/136 → 131/136；余 3 行为 `assert_ops_check` 的行失败分支，需制造回归才能进入，已记入 `docs/limits.md`。

### S42 切片驱动的负 epoch 守卫与续训日程（0.1.190，已完成）

- 交付：`train/fit_accum_guard_sprint42_wbtest.mbt`（3 条）——两个驱动的负 epoch 拒绝且模型零位移、日程按 epoch 推进、续训历史后曲线与索引延续。
- 判据：epoch 序号是 `curve.length()` 而非循环变量，所以续训历史会同时续上学习率日程；守卫必须早于第一步更新。
- 退出：`train/fit_early_accum.mbt` 28/33 → **33/33**、`train/fit_plateau_accum.mbt` 21/23 → **23/23**。

### S43 回归循环的拒绝面与零样本（0.1.191，已完成）

- 交付：`train/regress_guards_sprint43_wbtest.mbt`（7 条）——报告访问器、秩/批量/行数守卫、同元素数不同秩、训练侧同款守卫、空 epoch 与零行数据集、`fit_regression` 负 epoch 与日程索引。
- 判据：广播会放过 `[N,1]` 对 `[N,3]`，所以形状必须逐维比较；「没有样本」在评估侧是错误（沉默会被读成满分），在训练侧是合法的零报告。
- 退出：`train/regress.mbt` 行覆盖 78/94 → 93/94；余 1 行为空批 `continue`，结构上不可达，已记入 `docs/limits.md`。

### S44 混淆矩阵的退化格子与拒绝面（0.1.192，已完成）

- 交付：`train/confusion_guard_sprint44_wbtest.mbt`（3 条）——空表/零类的分数端、形状/批量/logits 秩拒绝、空访问与越界目标类。
- 判据：空表与缺失类必须给 0 而不是除零或伪造满分；输入侧六条拒绝必须发生在索引格子之前且文案逐字固定。
- 退出：`train/confusion.mbt` 行覆盖 58/70 → 69/70；余 1 行预测类守卫结构上不可达，已记入 `docs/limits.md`。

### S45 切片验证驱动的守卫与可选分支（0.1.193，已完成）

- 交付：`train/accum_validated_guard_sprint45_wbtest.mbt`（4 条）——五条前置守卫（扁平输入 / `every<=1` / 负 epoch / 目标行数 / 空训练划分）、日程按曲线索引、无 seed 分支、`restore_best=false`。
- 判据：守卫必须早于第一步更新（速率与参数零位移）；`restore_best=false` 时即便存在最佳快照也不回填，报告写 `restored=false`。
- 退出：`train/accum_validated.mbt` 行覆盖 50/60 → **60/60（满覆盖）**。

## Phase 5：拒绝面与空状态收口（S46–S50）

Phase 1–4 把数值、训练闭环、部署与生态做成了可复核的增量；到 S45 为止，库包覆盖率是 96.21%（6652/6914），剩下的未覆盖行几乎全是「空状态返回什么」「形状不符时拒绝」与「可选分支」三类守卫。Phase 5 的目标是把这三类守卫逐文件收口：每条拒绝文案逐字断言，空状态给定义值（或明确拒绝），确实不可达或只在非 native 编译的行登记进 `docs/limits.md`，而不是靠删代码把数字做漂亮。每个 Sprint 仍是单文件/单主题，退出以库包覆盖率为证据。

### S46 超参扫描的拒绝面与空扫描两端（0.1.194，已完成）

- 交付：`train/sweep_guard_sprint46_wbtest.mbt`（4 条）——`ParameterAnchor::restore` 的张量数/形状双重拒绝、空 `RateSweep` 的 `best`/`best_rate`/`best_index`/`trial_at` 两端、单速率扫描的越界下标、同分取先列出者。
- 判据：同张量数但每张量元素数不同时，文案必须点名到张量与元素数（原句「covers 2 tensors but the model has 2」什么也没说）；空扫描 `best`/`best_rate` 返回 `None`、`best_index` 单独拒绝。
- 退出：`train/sweep.mbt` 行覆盖 66/73 → **77/77（满覆盖）**；库包覆盖率 96.21% → 96.31%。

### S47 History 的空曲线与非有限指标（0.1.195，已完成）

- 交付：`train/history_edges_sprint47_wbtest.mbt`（3 条）——空曲线的 `last_loss`/`last_metric`/`best_epoch`/`improvements`/`window_mean_loss` 端点、NaN 与 Infinity 指标在写入前逐字拒绝、末行无 metric 时 `last_metric` 为 `None`。
- 判据：非有限指标必须在写入前拒绝（文案逐字，`got NaN` / `got Infinity`）；空曲线所有「取最后/取最好」的入口都返回 `None` 或 `0`，不得 panic 或伪造首行。
- 退出：`train/history.mbt` 行覆盖 70/76 → **76/76（满覆盖）**；库包覆盖率 96.31% → 96.40%。

### S48 激活包装层的模块面（0.1.196，已完成）

- 交付：`nn/activation_module_sprint48_wbtest.mbt`（2 条）——`Sigmoid`/`Tanh`/`SoftmaxLayer` 的 `set_training(false/true)` 前后输出逐位相等且参数表为空；`SiLU::parameters()` 为空、名字与 shape 正确。
- 判据：无参数激活层的 `parameters()` 为空且 `set_training(false)` 前后逐位相同；训练标志对纯函数层是 no-op，不是被忽略的错误状态。
- 退出：`nn/activation.mbt` 行覆盖 48/55 → **55/55（满覆盖）**；库包覆盖率 96.40% → 96.50%。

### S49 SGD 对无梯度参数的跳过（0.1.197，已完成）

- 交付：`optim/sgd_none_grad_sprint49_wbtest.mbt`（3 条）——`quadratic_loss` 的值与梯度等于 `w*w`，`grad_norms` / `clip_grad_norm` / `clip_grad_value` / `clip_grad_norm_per_param` 在部分参数 `grad=None` 时跳过该参数而不改动其值，其余参数仍被缩放。
- 判据：`None` 与 `0.0` 必须区分——缺失梯度不应被当成零梯度写回，也不应让裁剪整体报错或跳过健康参数。
- 退出：`optim/sgd.mbt` 行覆盖 71/77 → **76/77**；余 1 行为 `clip_grad_norm_per_param` 的 `None` 分支（`grad_norms` 报告 0、`max_norm>0` 使其恒不可达），已记入 `docs/limits.md`；库包覆盖率 96.50% → 96.57%。

### S50 计划执行的拒绝面与无输出图（0.1.198，已完成）

- 交付：`ir/exec_plan_refusal_sprint50_wbtest.mbt`（4 条）——`PlannedRun::describe` 字段摘要、输入个数（0/2）拒绝与逐字文案、段覆盖不足 1/2 拒绝、零节点段跳过、重复边界来源去重为一次拷贝、无 `set_outputs` 的隐式末节点输出。
- 判据：计划与图不一致必须在执行前拒绝并说明差多少节点；隐式输出与显式 `outputs()` 指向同一节点时结果逐位一致。
- 退出：`ir/exec_plan.mbt` 行覆盖 99/108 → **108/108（满覆盖）**；库包覆盖率 96.57% → 96.70%。

Phase 5 收口（0.1.198）：全仓 6735/8300 = 81.14%，仅库包 6690/6918 = 96.70%。剩余未覆盖行中，`ops/math_kernel.mbt` 的目标条件分支与 `sysinfo` 的平台 API 行按目标/平台口径单列（`docs/limits.md` 已有说明），其余算子与训练守卫进入下一阶段：

## Phase 6：算子内核与剩余守卫（S51–S60）

### S51 pow 内核的特殊指数与一般幂（0.1.199，已完成）

- 交付：`ops/pow_kernel_sprint51_wbtest.mbt`（3 条）——`pow_scalar` 的折叠指数 `1/0/2/3/0.5` 逐值等式、一般指数 `1.5` 的非负底数与负底数分支、`p=0.5` 的反传梯度。
- 判据：折叠指数必须逐值相等（错误折叠不会抛错，只会返回像样的数）；一般幂在 `x≥0` 与 `x<0` 两条路径都给出正确符号与幅值。
- 退出：`ops/math_kernel.mbt` 行覆盖 5/18 → **16/18**；余 2 行为 `#cfg(not(target="native"))` 的 `fast_tanh` / `fast_pow` 转发，已记入 `docs/limits.md`；库包覆盖率 96.70% → 96.86%。

### S52 逐元素与卷积的剩余守卫（0.1.200，已完成）

- 交付：`ops/elementwise_guard_sprint52_wbtest.mbt`（3 条）——`div_scalar(0)` 拒绝、`pow`/`log`/`sqrt` 的零输入梯度分支与 `abs` 的符号梯度、`conv2d`/`max_pool2d` 的秩/通道/kernel/stride 拒绝（新增 `stride`/`kernel` 正数守卫，与 `avg_pool2d` 对齐）。
- 判据：每条守卫逐字断言，空分支返回定义值而非 panic；负/零 stride 不得进入除法或产生静默截断输出。
- 退出：`ops/elementwise.mbt` 行覆盖 95/109 → **107/109**（余 2 行为 `equal_mask` 的不可达 `catch`），`ops/conv.mbt` 67/73 → **73/76**（余 3 行为结构不可达守卫），已记入 `docs/limits.md`；库包覆盖率 96.86% → 97.08%，全仓 81.28% → 81.46%（6764/8303），测试 957 → 961。

### S53 einsum 与归一化的退化输入（0.1.201，已完成）

- 交付：`ops/einsum_norm_guard_sprint53_wbtest.mbt`（4 条）——`einsum` 的操作元计数（1 个 / 3 个）、缺 `->`、非字母标签、dtype 不一致、输出标签无人携带五类拒绝逐字断言；`layer_norm` 的 rank-0 输入与末维 affine 长度、`batch_norm` 的非 4-D 输入与通道 affine 长度两类拒绝，并在同一用例里给出合法调用的数值对照。
- 判据：五类 einsum 拒绝不得合并成一句「坏 spec」——spec 通常由字符串拼装，报错必须指明是数量、字符、dtype 还是输出标签；归一化的 affine 长度错配会静默只缩放前几个通道，必须拒绝而非广播。
- 退出：`ops/einsum.mbt` 行覆盖 105/111 → **110/111**（余 1 行为零维分解的结构不可达分支），`ops/norm.mbt` 51/55 → **55/55**；不可达分支记入 `docs/limits.md`；库包覆盖率 97.08% → 97.21%，全仓 81.46% → 81.57%，测试 961 → 965。

### S54 累积训练的剩余守卫（0.1.202，已完成）

- 交付：`train/accum_epoch_run_sprint54_wbtest.mbt`（4 条）——零批次的空 epoch 报告（`train_epoch` 与 `train_epoch_mse_accum` 两端均报 loss/accuracy/`grad_norm` 全 0）、`clip_norm` 只改步长不改报告（同一批前向、裁剪前后 `grad_norm` 逐位相等而参数已分叉）、冻结参数不进梯度范数（`total_grad_norm` 的 `None` 分支，冻结权重仍在 `parameters()` 里且数值不动）、续训回归曲线（`history` 追加而非替换、`schedule` 按曲线长度取 `rate_at(1)`、无 `seed` 的不播种分支）。
- 判据：空端必须返回可用的零报告而不是 NaN；`grad_norm` 必须是裁剪前的度量（裁剪后取会被钉死在阈值上，发散跑看起来平静）；无梯度参数既不能算 0 也不能 panic。
- 退出：`train/accum.mbt` 123/132 → **130/132**、`train/epoch_run.mbt` 46/51 → **50/51**；余下 3 行（`accum.mbt:176`、`accum.mbt:425`、`epoch_run.mbt:111`）都是「批次为空则跳过」的守卫，而 `epoch_batches` 从不产生空批次，属结构不可达，记入 `docs/limits.md`；库包覆盖率 97.21% → 97.37%，全仓 81.57% → 81.71%，测试 965 → 969。

### S55 早停、平台与验证驱动的剩余守卫（0.1.203，已完成）

- 交付：`train/validated_guards_sprint55_wbtest.mbt`（4 条）——`fit_early` 的负 epoch 拒绝（且学习率零位移）与携历史追加、`fit_plateau` 的播种分支 + `rate_at` 越界文案 + 缺 metric 的 CSV 空列、`fit_validated` 的 rank-1 / 负 epoch / 零行切分三条拒绝与 `to_csv` 空列、`fit_regression_validated` 的同三条拒绝 + `restore_best=false` 的「不还原」路径（含 `schedule` 取 `rate_at(0)`）。
- 判据：三个驱动共用同一套开场（拒绝不可训练的输入、再继承曲线），但每个都必须单独断言——守卫必须落在第一步之前，否则调用方改了参数重试时模型已经动过；CSV 里「没有 accuracy」与「accuracy 为 0」必须是两种写法。
- 退出：`train/fit_early.mbt` 37/39 → **39/39**、`train/fit_plateau.mbt` 40/43 → **43/43**、`train/validate.mbt` 77/81 → **81/81**、`train/regress_validated.mbt` 71/78 → **78/78**；库包覆盖率 97.37% → 97.60%，全仓 81.71% → 81.90%，测试 969 → 973。

### S56 历史 JSON 的非有限数值拒绝面（0.1.204，已完成）

- 交付：`train/history_finite_sprint56_wbtest.mbt`（2 条）——手写载荷里的 `1e999`（JSON 合法、解析后溢出为 `Infinity`）在 `loss` / `metric` / `epoch` 三列各报「history row 0 has a non-finite <列名>」；字面量 `inf` 仍是解析错误并与之区分；写入端 `append` 对非有限 loss/metric 直接拒绝（`history loss must be finite, got Infinity`），而有限曲线仍可往返。
- 判据：非有限的数在标准 JSON 里写不出来，但可以**溢出得到**（`1e999`），所以读者必须有这道检查；报错要指名列而不是判成语法错误——否则调用方会去找一个并不存在的括号。
- 退出：`train/history_json.mbt` 53/55 → **55/55**；`train/training_state.mbt` 的三行（两处嵌入 `try` 的 `catch`、`_checkpoint_of` 的缺 `tensors` 分支）分析为不可达并记入 `docs/limits.md`；库包覆盖率 97.60% → 97.63%，全仓 81.90% → 81.92%，测试 973 → 975。

### S57 bce 与 matmul 的剩余守卫（0.1.205，已完成）

- 交付：`ops/bce_matmul_guard_sprint57_wbtest.mbt`（4 条）——两种 BCE 的空输入拒绝（并给出 `[1]` 的可算对照：`bce_loss(0.5, 1)=ln2`、`bce_with_logits(0, 0.5)=ln2`）、两种 BCE 的「目标数 vs 预测数」报错逐字固定、`matmul` 的 rank-3 与内维不等报错（带两个形状）、`linear` 无 bias 时等于 `matmul`、有 bias 时整体平移。
- 判据：BCE 在 `n=0` 时会除以零并返回 NaN，而 NaN 会穿过整步训练把模型污染掉——只有拒绝是诚实的答案；`matmul` 的广播会让 rank-3 操作元「看起来可用」，内维不等是最高频的形状 bug，报错必须点名形状。
- 退出：`ops/bce.mbt` 40/43 → **43/43**、`ops/matmul.mbt` 37/40 → **40/40**；库包覆盖率 97.63% → 97.72%，全仓 81.92% → 81.99%，测试 975 → 979。

### S58 scatter、pad 与 bmm 的剩余守卫（0.1.206，已完成）

- 交付：`ops/scatter_pad_bmm_guard_sprint58_wbtest.mbt`（3 条）——`scatter_add` 的 rank-0 目标与 dtype 不等两条拒绝（外加「重复下标是累加而非覆盖」的数值对照）、`pad` 只命名最后一个轴时的前向坐标走位（`[2,2]` + `[1,1]` → `[2,4]`，八个元素逐值断言）与反向裁剪（全一梯度）、`bmm` 的空批拒绝与单批对照。
- 判据：`pad` 的 `pads` 从最后一轴往前数，此前的测试都把每一轴点名，于是「某轴未命名」时保留自身 stride 的那一支从未跑过——写错时只有未命名轴会错位，而这正是 CNN 里单轴 padding 的常态。
- 退出：`ops/scatter.mbt` 16/18 → **18/18**、`ops/pad.mbt` 36/38 → **38/38**、`ops/bmm.mbt` 14/15 → **15/15**；库包覆盖率 97.72% → 97.79%，全仓 81.99% → 82.09%，测试 979 → 982。

### S59 表的秩与死掉的分支（0.1.207，已完成）

- 交付：`ops/embed_gather_guard_sprint59_wbtest.mbt`（2 条）——`embedding_gather` 的 rank-1 权重拒绝（并给出 rank-2 下标张量 → `indices.shape ++ [dim]`、重复下标梯度翻倍的数值对照）、`gather` 的 rank-0 数据拒绝（并给出负 `dim` 从右数、结果取下标形状的对照）；同时删掉 `select` 里那句永远不会被抛出的 dtype 检查。
- 判据：两个查表的开场都是**秩**而不是取值，而秩是最不可恢复的错——rank-1 的表没有列 stride 可乘，rank-0 的数据没有轴可读。`select` 的第二道 dtype 检查与 `check_compatible(a, b)` 同条件，前者永远排不到，留着就是一条没人验证过的文案。
- 退出：`ops/embed.mbt` 19/20 → **20/20**、`ops/gather.mbt` 26/27 → **27/27**、`ops/select.mbt` 42/43 → **42/42**（删除死分支，总行数同步减少 1）；`ops/util.mbt` 与 `ops/pool.mbt` 的余行都是已登记的结构不可达（零 stride、除法前的窗口自证）；库包覆盖率 97.79% → 97.83%，全仓 82.09% → 82.09%，测试 982 → 984。

### S60 注意力的三种形状错（0.1.208，已完成）

- 交付：`ops/attention_guard_sprint60_wbtest.mbt`（3 条）——批大小不等（`query` 多一个样本与 `value` 少一个样本都报同一句）、特征宽度不等、`value` 行数与 `key` 行数不等三条 `ShapeMismatch` 逐字固定，并给出 `B=2, T=1` 的最小合法算例（单点 softmax 为 1，输出逐批等于 `value`）。
- 判据：三条拒绝分属三种不同的 bug——批错是把样本配错了头、宽错是让矩阵乘上了错的特征、行数错是把值挂到了错的位置——所以各有各的文案。
- 缺口：「特征宽不等」的文案只打印了 `d` 与 `key.shape[2]`，于是当 `value` 才是错的那一个时会写出「differ: 4 vs 4」这种自相矛盾的句子。测试在断言这一条时把它暴露出来，本轮改为同时点名 `query / key / value` 三个宽度。这是本轮唯一一处**行为改动**：错误文案变了，`docs/acceptance.md` 的错误目录同步更新。
- 退出：`ops/attention.mbt` 24/26 → **26/26**；库包覆盖率 97.83% → 97.86%，全仓 82.09% → 82.11%，测试 984 → 987。

### S61 nn 模块的 trait 接口面（0.1.209，已完成）

- 交付：`nn/trait_surface_sprint61_wbtest.mbt`（4 条）——`LayerNorm` 经 `&Module` 的 `forward` 与它自己的 `apply` 逐元素一致（并验证逐行归零）、`Sequential::name` 固定为 `"Sequential"` 且不展开子模块、`MultiheadAttention::set_training(false)` 前后同一输入的前向逐位不变（注意力没有 dropout 与 running stats）、`load_parameters` 对「有 format 标签但没有 tensor 列表」的载荷报 `checkpoint has no tensor list`。
- 判据：这些方法只能在 `&Module` 上被调到，而层层嵌套时用户正是这样拿的——`Sequential` 里的 `LayerNorm` 走 `forward` 而不是 `apply`，套娃的 `Sequential` 由 `name` 命名。没有一条测试直接经过 trait，就等于没人确认分派之后的路能跑。
- 退出：`nn/norm.mbt`、`nn/sequential.mbt`、`nn/attention.mbt`、`nn/checkpoint.mbt` 全部收口；库包覆盖率 97.86% → 97.95%，全仓 82.11% → 82.19%，测试 987 → 991。`nn/init.mbt:180`（`None` 分支）与循环层的 `set_training` 仍未覆盖，前者按构造不可达、后者留给 S62。

### S62 循环层的 trait 面（0.1.283，已完成）

- 交付：`nn/recurrent_trait_sprint62_wbtest.mbt`（2 条）——`GRUCell` 与 `LSTMCell` 经 `&Module` 的 `set_training(false)`：切换前后同一输入的前向逐位相同，`LSTMCell` 的隐藏态与细胞态两路都验证，且切回训练态后不累积任何变化；`nn/init.mbt` 的 `None` 分支登记进 `docs/limits.md`。
- 判据：循环层没有 dropout 与 running stats，`set_training` 只能是空操作——但它在每次切推理时都会被调用，一旦 panic 只在推理侧暴露。空操作也必须真的被调用一次。
- 退出：`nn/rnn.mbt`、`nn/lstm.mbt` 全部收口，`nn/` 只剩 `init.mbt` 一条已登记的结构不可达；库包覆盖率 97.86% → 97.92%，全仓 82.25% → 82.30%，测试 1189 → 1191，`docs/limits.md` 证据 98 → 99 条。
- 附带：README / `docs/ci.md` / `docs/acceptance.md` 里写着的 `1188`、`6999/8526`、`6954/7099` 已过期（实测 1189、`7152/8695`、`7099/7254`），本轮一并改回实测，并把 `cmd/` 的口径补上第四个可执行程序 `cmd/convbench`。

### S63 训练驱动的边角（0.1.284，已完成）

- 交付：`train/edge_sprint63_wbtest.mbt`（4 条）——`batches_per_epoch(n=-1)` 的拒绝与「计数 = `epoch_batches` 实际批数」的逐一比对；`accuracy` 在转换前拒掉超出 `Int32` 的整数标签（`3e9` 与 `2147483648` 被拒、`2147483647` 仍匹配）；`sweep_rate_accum` 不传 `seed` 的分支两次调用逐字段相同且交回锚点（参数差 `0.0`）；`BestWeights::restore` 拒掉「同元素数、不同秩」的 `[2, 2]` → `[4]` 写入。
- 判据：四处都是「调用方给了不常见的参数」那一侧——负数样本数、超界的类别标签、没给种子的扫参、秩不同的快照——出错时应当点名拒绝，而不是静默返回 0 或越界读；无种子的扫参则要证明它仍然可重放。
- 缺口：写测试时发现 `DType` 没有 `F64`，默认的 `F32` 连 `Int32` 上限本身都会舍入成 `2^31`，所以边界用例的标签张量必须用 `I64` 构造（已写进测试注释）。
- 退出：`train/batching.mbt`、`train/metrics.mbt`、`train/sweep_accum.mbt`、`train/best_weights.mbt` 四个文件全部收口；库包覆盖率 97.92% → 97.97%，全仓 82.30% → 82.35%，测试 1191 → 1195。

### S64 累积路径上的非有限梯度（0.1.285，已完成）

- 交付：`train/accum_nonfinite_sprint64_wbtest.mbt`（4 条）——交叉熵累积驱动 `train_epoch_accum` 的 `on_nonfinite` 三臂：`SkipBatch`（整批丢弃、`slices() == 2` 仍计入、权重逐位不变、`to_epoch_report().skipped() == 1`）、`ZeroGrads`（步与批照算、权重不动）、默认 `Step`（权重变 `NaN`），外加干净 epoch 报 `skipped() == 0`。
- 判据：`train_epoch` 与 `train_epoch_mse_accum` 的三臂在 0.1.222 已固定，但交叉熵累积驱动只有默认臂被正常训练经过；同一策略的第二份实现，一份挡住不代表同族都挡住。
- 缺口：`AccumEpochReport::skipped()` 访问器此前只经字段读取，测试走它一遍才知道它没写错；`count == 0` 的空批分支仍未覆盖且早已登记 `docs/limits.md`。
- 退出：`train/accum.mbt` 的 `104`、`235–241` 收口；库包覆盖率 97.97% → 98.06%，全仓 82.35% → 82.42%，测试 1195 → 1199。

### S65 回归累积驱动的两臂（0.1.286，已完成）

- 交付：`train/mse_accum_policy_sprint65_wbtest.mbt`（3 条）——`train_epoch_mse_accum` 的默认 `Step` 臂（`-inf` 权重、批照算）、`ZeroGrads` 臂（批照算、权重不动），以及「有限数据上 `ZeroGrads` 是空操作」：同种子两次运行报告字段相等、参数逐位相同。
- 判据：`on_nonfinite` 的同一个 `match` 在 MSE 累积驱动上还剩两臂没人进过；`Step` 是默认值、`ZeroGrads` 决定「批照算但梯度清零」，两者被写反都不会在正常训练里暴露。
- 退出：`train/accum.mbt` 的 `501`、`506` 收口，该文件只剩已登记的两个空批分支（`188`、`465`）；库包覆盖率 98.06% → 98.08%，全仓 82.42% → 82.44%，测试 1199 → 1202。

### S66 逐批交叉熵驱动的两臂（0.1.287，已完成）

- 交付：`train/epoch_nonfinite_sprint66_wbtest.mbt`（3 条）——`train_epoch` 的默认 `Step` 臂（权重 `NaN`、批照算）、`ZeroGrads` 臂（批照算、权重不动），以及「有限数据上 `ZeroGrads` 是空操作」（同种子 `68` 两次 `train_epoch`，报告字段相等、参数逐位相同）。
- 判据：`on_nonfinite` 是四份驱动 × 三种策略共十二个格子，到 0.1.286 覆盖了十个；补完最后两格后「同一策略在所有驱动上表现一致」才有全表。
- 退出：`train/epoch_run.mbt` 的 `143`、`148` 收口，该文件只剩已登记的空批分支（`124`）；库包覆盖率 98.08% → 98.11%，全仓 82.44% → 82.46%，测试 1202 → 1205。

### S67 优化器构造函数与访问器的边角（0.1.288，已完成）

- 交付：`optim/guard_edges_sprint67_wbtest.mbt`（5 条）——余弦调度族拒 `base <= 0` 与 `base = NaN`、拒 `warmup < 1`；`ReduceLROnPlateau::new` 拒负 `patience` 与负 `cooldown`；`base_lr()` 在回落之后仍报起始速率；`RMSprop::params()` 返回原张量而非副本；`WarmupCosineLR` 经 `&LrSchedule::rate_at` 与自带 `lr` 逐点相等；`load_state_json` 对缺 `base` 的文档报 `IoError: plateau state has no numeric field base`。
- 判据：`optim/` 里九行未覆盖全是「配置写错」或「没人调过的访问器」——正常训练永远不会走，所以要么点名拒绝、要么在测试里真被调一次。正向写法 `!(base > 0.0)` 对 `NaN` 也成立，顺手验了。
- 缺口：`optim/sgd.mbt:223` 的 `None => ()` 按构造不可达（`grad_norms` 对无梯度参数记 `0.0`，进不了 `norm > max_norm`），已登记进 `docs/limits.md`（证据路径 100 → 101）。
- 退出：`optim/` 只剩这一条已登记分支；库包覆盖率 98.11% → 98.25%，全仓 82.46% → 82.58%，测试 1205 → 1210。
- 备注：原计划的 `train/training_state.mbt` 三行（`157`、`166`、`286`）在 `docs/limits.md` 已登记为不可达（写入端与解析端同源 + `peek` 先拦截），故本轮改攻 `optim/`。

### S67b 可续训文档里的 history 与 plateau（0.1.289，已完成）

两条执行线同日都拿了 S67 号：S67 走 `optim/`，本节走 `train/`，故记 S67b。前一处 S67
的备注写「原计划的 `train/training_state.mbt` 三行已登记为不可达，故本轮改攻 `optim/`」——
这个判断从 0.1.289 起不再成立：那三行是被**消掉**的，不是被登记的。

- 交付：`train/training_state_sections_sprint67_wbtest.mbt`（3 条）——带曲线保存后，文档里的 `history` 段与 `History::to_json_string()` 的文本逐字相同（不是「能读回」而是「就是同一份」）、末行无 metric 时不得补一个 `"metric":null`；带调度器保存后 `plateau` 段与 `state_json()` 相同，读回后 `reductions` 与 `current` 与存档一致；两段同时在时往返仍成立，且新入口 `to_json` / `state_json_value` 与旧的字符串入口逐字相等。
- 判据：曲线与 plateau 状态是「这次运行产出了什么」的一部分，只存过不带曲线的状态就不知道这两段真能落盘并读回；而「能读回」比「同一份」弱得多——少一个字段、补一个空列，`load_history` 都可能照样通过。
- **本轮把三行不可达消掉，而不是登记它们。** `save` 原先 `@json.parse(curve.to_json_string())` 再嵌进文档，即「写出去再读回来」，那两条 `cannot embed …` 的 `catch` 只在写入端与解析端互相不认识时才可能触发——没有任何用例能到达，写进 `docs/limits.md` 也只是把死代码记了个名字。现在改为直接嵌入 `History::to_json()` 与 `ReduceLROnPlateau::state_json_value()` 返回的值，往返连同两条 `catch` 一起消失。
- 第三行同理：`_checkpoint_of` 的「缺 tensor 列表」分支与 `peek` 的同名守卫重复，而 `load` 先调 `peek`，于是后者永远排不到。取列表的动作收进唯一的 `document_tensors`，`peek` 与 `load` 共用，缺失时只剩一个拒绝点、且被 `peek` 的既有用例走到；`load` 也不再为拿两半内容把同一个字符串解析两遍。
- 退出：`train/training_state.mbt` **满覆盖**（不再出现在 `moon coverage analyze -p walkzzz/torch/train` 的未覆盖清单里）；`train` 包未覆盖行 9 → 6，`docs/limits.md` 两条与 `docs/acceptance.md` 两处「不可达」记录改为「已消除」。
- 实测（0.1.289，含 S67 的 `optim/` 改动）：`train` 包 237 → 240，全仓 1210 → 1213，四目标 × debug/release 各 1213/1213；库包覆盖率 98.25%（7123/7250）→ **98.39%（7133/7250）**，全仓 82.58% → **83.58%（7186/8598）**，`check_coverage --min=60 --min-lib=97` rc=0；`train` 包未覆盖行 9 → 6，`moon coverage analyze -p walkzzz/torch/train` 输出 `6 uncovered line(s) in 5 file(s)`，`training_state.mbt` 不在其中。

### S68 张量构造的拒绝与空梯度分支（0.1.290，已完成）

- 交付：`tensor/edges_sprint68_wbtest.mbt`（3 条）——`from_owned` / `from_buffer` 的长度不符拒绝逐字固定（`ShapeMismatch: data length 3 does not match shape [2, 2] (= 4)` / `buffer length 3 != numel 4`）；`zero_grad_values` 在无梯度参数上是空操作、有梯度参数保留缓冲并清零；`checksum_matches` 的无限校验和分支（`[inf, inf]` 与 `[-inf, -inf]` 往返成功，声称 `"Infinity"` 的有限张量被拒）。
- 判据：两扇构造门是调用方数组与按 `numel` 读它的内核之间唯一的防线；`zero_grad_values` 的 `None` 臂按文档注释必须保持 `None`；`[inf, -inf]` 的和是 `NaN`（已覆盖），`[inf, inf]` 的和才是 `inf`（未覆盖）。
- 缺口：`tensor/create.mbt:107` 的 `pad < 0` 夹取早已登记在 `docs/limits.md`（`seed_bytes` 的补零分支，前缀 12 字符 + 至多 8 位数字，`pad >= 12`），本轮无需新增记录。
- 退出：`tensor/` 只剩这一条已登记分支；库包覆盖率 98.35%（7137/7257），全仓 82.66%（7190/8698），测试 1210 → 1216（含 S67b 的 3 条）。
- 备注：本线 0.1.289 的提交与云端线的 0.1.289（S67b）同日撞号，已把本线 S68 重放到 `origin/main` 之上并改记 0.1.290。

### S68c PC-3 的两类定性、以及括号里的回声（0.1.291，已完成）

CSIV 第 75 轮（S135）查出 `scripts/check_perf_commit.mjs` 的 PC-3 把「真的超预算」与「本轮没测到」加进同一句「N 项超常」。当轮门禁全绿、修复做完，但发布时三度被同仓库另一条线抢走版本号，于是只把台账推上 main、修复留在分支 `fix/pc3-missing-wording`——那条 `blocking` 的 major 一直开着。本节是它的落地。

- 交付：`scripts/check_perf_commit.mjs` 的 PC-3 拆成两条（超预算在前、没测到在后），`missing` 只存 `后端/项名`，定性由句子统一说；顺带去掉了 `join(' ')` 叠出来的双空格。`docs/perf-commitment.md` 新增 4.8（两类问题处置方向相反：查内核回归 vs 查采集为什么没产出）与 4.9；`docs/ci.md` 同步。
- 4.9 是同一处文本的第二个毛病：没有整机漂移时括号里印的 `rel` 就是 `it.r`，于是出现 `1.50x（1.50x）`。括号的存在意义是补一个外部参照，同值回声只会让人以为括号里是另一个量。现在印预算：`1.50x（预算 1.35x）`；有漂移时是「中位 1.20x 之外另有 1.50x，预算 1.35x」，三个数各司其职。
- 判据：两类问题处置方向相反，合并成一句会让读者先去查一个根本不存在的性能数据；而同值回声是同一条报告里的第二种误导——它不改变判定，只让人读不懂判定。
- 退出：`node scripts/check_perf_commit.mjs --self-test` 74 条布尔断言全真（含新增 `pc3MissingNotOver` / `pc3OverWording` / `pc3NoEcho` / `pc3BothSplit`）；十三门与 `quality_gate -QualityOnly` 23/23。
- 备注：本线 0.1.290 曾独立做完一套等价的 `tensor/` 五行收口，与另一条线的 `tensor/edges_sprint68_wbtest.mbt` 撞在同一批行上，重复的那份已放弃（仅留本地分支 `local-s68b-dup`，不入库）。两条线读同一份 roadmap 是撞车的直接原因。

### S68d 门槛对象里的三种错不是一种错（0.1.293，已完成）

perf/gate 线自查清单上的一条 open nit：`driftCapOf` 的对象分支把「键缺失」与「键在但值不是有限数字」说成同一句「对象里既没有 X，也没有 default」。

- 交付：`scripts/check_perf_commit.mjs` 的 `driftCapOf` 对象分支按三档分开——键在且是有限数字用它；键在但值不是数字判红并印出那个值，**不退回 `default`**；键不在才退到 `default`，`default` 自身写错时单独说 `default`。新增 `describeCapValue` 负责把值印成人能读的形态（字符串单列，避免「不认识的值」只剩 `[object Object]`）。
- 判据（为什么这不是措辞问题）：`{"wasm": "1.20", "default": 1.10}` 在旧实现下静默退到 1.10，wasm 门槛被改掉而报告一字不提；1.10 与 1.20 之间正是「整机漂移该不该剥离」的边界，判定结果被一个不可见的回退改掉了。而 `{"wasm": "1.20"}` 报「既没有 wasm」会把人引向加键，真问题（那对引号）永远找不到。
- 退出：`node scripts/check_perf_commit.mjs --self-test` 全绿，新增 `driftCapShapesOk`（四种形态：键在值错无 default / 键在值错有 default / default 值错 / 键不在但 default 可用）；`docs/perf-commitment.md` 新增 §4.10；`quality_gate -QualityOnly` 23/23。
- 备注：这是 0.1.292 落地的占号规则第一次被本线使用——占号提交 `dc8d332` 只改 `docs/release-tags.md`，先推上去再动 `scripts/`，整段开发窗口里已发布版本号始终是 0.1.292。

### S68s 空张量是最难查的失败（0.1.309，已完成）

`arange` 的 `step` 在 0.1.233 就被要求为正，而 `start` / `end` 一直是裸的。`+inf` 的 `step` 又能
过「正数」这一关（`inf > 0` 为真）。三者任取非有限值，`(end - start) / step` 得 `NaN` 或 `0`，
`ceil(...).to_int()` 得 `0`，于是**成功返回一个长度 0 的张量**。

这一族缺陷的共同形状：**失败被编码成一个合法的正常结果**。空张量不是错误值，它是 `arange(0, 0)`
的正确答案；`NaN` 至少还是 `NaN`，可以被下游的 `is_nan` 抓到，`[0]` 抓不到——它看起来就像
「你要的范围是空的」。所以判据不能停在「值对不对」，要停在「这个结果能不能与正常结果区分」。

- 三条新消息：`arange start must be finite` / `arange end must be finite` / `arange step must be finite`，
  判据用 `is_nan` / `is_inf`（与同文件 `uniform` 一致；`is_finite` 接受 `Float`）。
- 测 `4` 条：非有限 `start`（NaN / -inf）、非有限 `end`（NaN / +inf）、无穷 `step`、以及
  「有限边界行为不变」（正常区间 / 空区间 / 负数起点 / `end < start`）。测试 `1222` → **`1226`**。
- `docs/errors.md` 首次登记把三条消息挤在一行，`check_errors` 的反向判据把整串当成一条去源码里找，
  当场红——**门既抓「新增未登记」，也抓「登记了但源码里没有」**。拆成三行转绿。

### S68r 只在某个人的 `%TEMP%` 里存在的保护（0.1.308，已完成）

上一轮（S151）撞号那次，救命的是一份临时脚本：`%TEMP%\tags.py` 在 `claim` 之前 `git fetch` 读了
`origin/main` 那份表，当场拒掉 0.1.306。可它**不在仓库里**——换台机器、换个人、清一次临时目录，
这四道校验就没了，撞号又只能靠 push 冲突暴露。

判据的形状：**一个保护只要不随仓库走，它保护的就是「这台机器的这个临时目录」，不是这个项目。**
同样的道理也适用于文档（写进 `AGENTS.md` 的嘱咐）——嘱咐靠人记得执行，代码靠被调用执行。

交付：`scripts/claim_version.mjs`（`claim` / `release` 两个子命令）

| 判据 | 拦什么 |
|---|---|
| 远端 `claimed` 非空且不是本次版本 | 远端还有号没 release，先把那一轮收掉 |
| 远端 `claimed` 等于本次版本、线名不是本线 | 撞号（本轮真撞过的那一种） |
| 远端 `next` 不是本次版本 | 号过期：远端已推进到更新的号 |
| 本次版本不高于远端已用表最大版本 | 号已经发过 |
| 本地 `claimed` 非空且不是本次版本 | 一条线同时只占一个号 |
| 本地 `next` 不是本次版本 | 没读 next 就占号 |
| `--offline` 未给且拿不到远端 | 不许把「没核」当「核过了」 |

- `release` 按版本号降序插入。旧临时脚本拿 `| 0.1.298 |` 当锚点，新版本总落在表中间，
  RT-1 每轮都要人再跑一把脚本重排，**工具自己该做的事不该交给下一道门去发现**。
- 自检 15 条纯函数断言：七种 claim 判据（含 `noop` 幂等）、三种插入位置、重复登记拒、四键写入；
  `mixingProbes: [['claim','0.1.999']]`。
- `import` 安全：`isMain` 守卫。台账里那条 major（「唯一不可 import 的门：顶层 await main()」）
  就是因为忘了这一点——谁想复用它的判据函数，就得顺带跑一次发布检查。
- 接线：进 `TOOL_SELF_TESTS`（`check_release_ready` 核它「有没有自检 / 文档写没写 / CI 跑没跑」）、
  `docs/ci.md` 表格行、`ci.yml` 的 `Release metadata` 步骤、`docs/release-tags.md` 的操作四步。

接线时撞出的第二个缺陷：`check_release_ready` 的自检把 `inv.tools?.count === 1` **写死**，
加第二个工具立刻 `inventoryOk=false`、整门 rc=1——**清单的长度被写死在自检里**，
于是「加一个工具」这件正常的事必须先改自检才不会误报。改成对 `TOOL_SELF_TESTS.length` 取长度。

本轮第一次用新工具走完整条发版链：`claim 0.1.308`（`remoteChecked: true`）→ 门禁 → bump →
`release 0.1.308 0.1.309 --row`。**工具的第一次真实使用，就是它自己的验收。**

### S69 零批评测与空维 `log_softmax` 反向（0.1.306，已完成）

原计划的 S69 要去覆盖 `ops/conv.mbt:39`、`ops/conv.mbt:205`、`ops/pool.mbt:33` 三条窗口拒绝；开工前先对
`docs/limits.md` 查重，三条都已按保留守卫在册（`conv2d` 与两个池化的输出尺寸下界），原计划作废。重新按
「src 线写域里未登记、且不是 `#cfg(not(target="native"))` 的未覆盖行」筛，只剩两条：

- `ops/activation.mbt:203`：`log_softmax` 零宽维度早退分支里 `tracked_output` 的梯度闭包。前向早退有形状 /
  numel 断言，空维 `softmax` 也有反向用例，但 `log_softmax` 的反向从没跑过。
- `train/evaluate.mbt:91`：`visited == 0` 的 `InvalidArgument("evaluate visited no samples")`。入参校验拦的是
  rank、目标数、非正 `batch_size`；空数据集与 `drop_last=true` 且批大于数据集都过得了前三关，最终落到这条守卫上。

交付（3 条新增测试，不改库代码）：

| 文件 | 用例 | 断言 |
|---|---|---|
| `ops/empty_norm_wbtest.mbt` | 空维 `log_softmax` 反向 | `sum(log_softmax(zeros([3,0], requires_grad=true)))` 损失 `0.0`；`backward()` 后梯度缓冲长度 0（`None` 则 `fail`） |
| `train/evaluate_guards_sprint69_wbtest.mbt` | 空数据集 | `evaluate(m, zeros([0,2]), zeros([0], I32))` 报 `InvalidArgument: evaluate visited no samples` |
| 同上 | `drop_last` 丢光 | 4 行、`batch_size=8`、`drop_last=true` 报同一文案；同数据 `drop_last=false` 得 `samples()=4`、`batches()=1` |

- 退出：测试 `1216` → `1222`（含同一版本里 S68q 的 3 条）；全仓 `7190/8698 = 82.66%` → `7194/8698 = 82.71%`；
  仅库包 `7137/7257 = 98.35%` → `7141/7257 = 98.40%`。`ops/` 与 `train/` 剩余未覆盖行全部是 `docs/limits.md`
  已登记行或非 native 的 `#cfg` 内核。
- 备注：本轮按 `docs/release-tags.md` 占号流程，先提交占号（只改该表）再跑门禁；占号 `0.1.306`（src 线）。
  同一版本号下 S68q 的三条回归测试也进了 0.1.306，计数按合并后的全量重算。

### S68q 「靠缓冲为空兜住」不是空批语义（0.1.306，已完成）

`batch_norm` 的 `per_channel = N*H*W` 为 0 时，`sum / per_channel` 是 `0/0`，`mean_v` / `var_v`
都成了 NaN。它当时看起来没问题，**只因为输出缓冲本身是空的**：第二个循环 `while ni < n` 一次都不执行，
没有任何元素被写成 NaN。

- 这一轮先按「修缺陷」动手：在 `per_channel == 0` 处提前返回空张量。写三条测试后才发现——
  **三条测试在旧代码上全部通过**。输出形状对、`gamma`/`beta` 梯度为 0、`input` 梯度为空，
  修复前后行为没有一处可观测差异。
- 于是撤回代码改动，只留一段注释把依赖写明，并用三条测试把当前的**正确行为**钉成回归
  （`N=0` / `H=0` / `W=0` 三形状 + 空批梯度 + 非空批不受影响）。这是特征测试，不是缺陷修复。
- 记这条的理由：**「改了就只是把无可测差异的代码写进历史」**。SKILL 第 125 条要求红灯先行；
  做不到红灯，说明这条 issue 描述的是设计可读性，不是错误结果——处置方式应该是
  「确认行为正确 + 钉回归 + 就地注释」，而不是造一个改完也不可测的分支。
- 同时处置 7 条存量 open（全部有取证）：`docs/errors.md` 混合换行（实测 crlf=0 / lf=92）、
  `.csiv` LF 化（`.gitattributes` + EC-4）、复盘报告 CRLF（`事后复盘.py` 4 处 `newline="\n"`）、
  `tags.py` 锚点（RT-1 兜住）、`load_table` 只比形状（S88 dtype 守卫 + 用例）、
  同形状写入点绕过 `cast_value`（dtype 守卫已排除非浮点，f16/bf16 在 f32 精确）、
  空批 NaN（本节）。
- 退出：`moon test --target all` **1219/1219**（wasm / wasm-gc / js / native 四目标实测，
  原 1216 + 3 条新测试）。

### S68p 「CI 里跑」这句话，没人核（0.1.305，已完成）

`quality_gate.ps1` 的 `$skip` 表豁免四道门，每道都写着「CI 里跑」。这四个字是**承诺**，而 0.1.304 之前
没有任何判据核它。

- R1 只回答「每个门要么在镜像清单里、要么在 `$skip` 表里」。把一门从镜像挪进 `$skip` 就合法了。
  若 CI 里那一步后来被删（或从来没加），它就从**所有**执行路径上消失。
- 消失时谁会红？R1 不红（它在 `$skip` 里）；R6 不红（镜像确实调了 `quality_gate.ps1`）；
  `check_release_ready` 的六道证据不红（门存在、接了 argv、有 `--self-test`、写进了 `ci.md`）。
  **四道门查的都是「门存在」，没有一条查「谁在跑它」。**
- R10 的判据：`$skip` 每道门在某个工作流（剥注释后）里有一行 `scripts/<门>.mjs` 且不含 `--self-test`。
  只有自检不算——自检证明「门自己能红」，不证明「有人拿真实产物跑过它」。
- 负向验证：删掉 `ci.yml` 里 `check_bench.mjs bench-wasm-1.txt` 两行 → rc=1，
  `skippedNeverRuns: [{gate:"check_bench", selfTestOnlyIn:["ci.yml"]}]`，文案「从所有执行路径上消失了」。
- 退出：`check_local_mirror` 自检 30 条；`quality_gate -QualityOnly` **27/27**（步数不变，同一门内加判据）。

### S68o 两条线唯一的契约，没人核（0.1.304，已完成）

`docs/release-tags.md` 决定「谁占号、`next` 是多少、上一版发了什么」。两条执行线靠它互斥。而 0.1.303 之前：

```
$ grep -l release-tags scripts/*.mjs
scripts/check_eol.mjs      # 只出现在一条注释里
```

没有一道门读它。表写错、顺序乱、`next` 忘了推进、`moon.mod` 与表不一致，全绿。

- 这不是假想风险。S148 实际踩了两次：`tags.py release` 的锚点硬编码 `0.1.298`，0.1.303 被插到表中间；
  同一命令误跑两次又插进一条占位行 `x`。两次都靠人眼看出来——因为没有任何判据看这张表。
- 新门 `check_release_tags`，六条：RT-0 小节与四键齐全 · RT-1 严格降序无重复 · RT-2 `next` 推进 ·
  RT-3 占号三字段成套 · RT-4 内容不许写空话 · RT-5 表与 `moon.mod` 一致。
- RT-1 的理由不是排版：人从上往下读，第一个数据行就是「上一版」，插一行就让人读错。**门的判据必须对应读者
  怎么用这份文件**，否则它只是在替某个脚本的实现状态背书。
- RT-5 关的是两侧门之间那一格：`--tag` 核 tag 与 `moon.mod`，这一条核表与 `moon.mod`。
  「发了版忘了登记」不会让任何门红，却会让另一条线照着旧 `next` 再发同一个号。
- 负向验证三条（顺序 / `next` / `moon.mod`）在临时副本上真跑，各自命中对应判据；还原后复验绿。
- 退出：`quality_gate -QualityOnly` **27/27**（PS 5.1）；`check_release_tags` 自检 16 条；
  `check_release_ready` 的 `missingDoc` / `missingCiSelfTest` 皆空（新门自动被六道证据纳入）。

### S68n 换行口径不能落在「这台机器」上（0.1.303，已完成）

上一轮的门只看索引（`i/`），而且仓库没有 `.gitattributes`。两件事叠在一起：检出语义由每台机器的
`core.autocrlf` 决定，门却只核索引——**工作区那份没人看，而脚本读的恰恰是工作区。**

- 活证据：本仓 `.gitignore` / `docs/ci.md` / `docs/perf-commitment.md` 三个文件工作区混合换行，
  上一轮的门判绿（`checked: 555, problems: [], ok: true`）。
- 根因不是这三个文件，是 `.gitattributes` 缺席。Windows 默认 `autocrlf=true`，检出全 CRLF；仓库里所有
  按 `"\n"` 拼旧串的脚本（发布、台账、`check_eol --fix` 自己）在全 CRLF 文件上一行也匹配不到且不报错。
- 修法：`.gitattributes` 写 `* text=auto eol=lf`（一条规则、没有例外），`git add --renormalize` 后
  4 份 `.csiv/` 历史存档转 LF——`git diff --ignore-cr-at-eol` 为空，正文一字节未动。豁免取消。
- 判据：EC-3 判 `w/mixed`（不判工作区全 CRLF，那是 git 的正常检出）；EC-4 核 `.gitattributes` 里的
  `eol=lf` 在不在。**规则与判据分开**：规则是「明天换一台机器还对不对」，需要人写；门只能核「这句话还在不在」。
- 新门抓出新门自己的缺陷（第二次了）：`parseEolListing` 的正则 `attr\/(\S*)[ ]*\t` 只认空属性。
  仓库一有 `.gitattributes`，记录变成 `attr/text eol=lf`，**全部匹配失败、被 `filter(Boolean)` 静默丢掉**，
  实测输出 `checked: 0, ok: true`——一整个仓库被当成没有文件。这类缺陷的形状是「门的输入被截断，
  于是干净等于没看见」，所以补了 EC-5：`total ≠ parsed` 即红。
- 第三个缺陷：`quality_gate.ps1` / `sync_s61.ps1` 无 BOM，PS 5.1 按 GBK 解码中文注释，尾字节吃掉后续 `"`
  → parse error（pwsh 7 下正常，所以只有 5.1 用户撞上）。补 BOM，EC-6 核它。
- 记录：`.gitattributes` 落地后 `git checkout -- .` 会按新属性重写工作区，而它同时抹掉未提交改动——
  本轮实际踩到：`check_eol.mjs` 的解析修复被抹掉，随后 `checked: 0` 又出现一次。**别用 `git checkout`
  恢复，用 `shutil.copyfile` 备份**（S145 已记过一次，同一坑第二次）。
- 退出：`quality_gate -QualityOnly` 在 PS 5.1 与 pwsh 7 下均 25/25；`check_eol` 556 文件 0 问题；自检 43 条。

### S68m 混合换行是故障源，不是排版问题（0.1.302，已完成）

`docs/errors.md` 在索引里就是混合换行（CRLF 71 / 裸 LF 21）。混着的时候，任何「按行替换」的脚本都得先选一个
换行串去拼旧串——总有一半行匹配不到，而且匹配不到的时候脚本通常什么也不说。

- 事实：`git ls-files --eol` 报 `i/mixed` 的文件只有两个：`docs/errors.md` 与 `.csiv/iterations.jsonl`。
- 判据（新门 `check_eol`）：EC-1 索引里混合即红；EC-2 `.csiv/` 外的文件在索引里必须 LF；`.csiv/` 历史存档只受 EC-1 约束。
- 坑一：第一版读工作区，当场把 40 多个正常检出成 CRLF 的文件判红——`core.autocrlf=true` 下工作区 CRLF 是 git 的正常行为，
  判据必须读索引（`git ls-files --eol` 的 `i/`）。
- 坑二：`--fix` 后拿索引复查永远红（索引要 `git add` 才变），复查要用字节判据。
- 坑三（新门顺手抓出的真缺陷）：`rejectSelfTestMixing` 不看「这次跑不跑自检」，`check_eol --fix` 被误判成混用。
  六个旧门都在 `if (selfTest)` 里调用它，隐含前提从没被验证——补齐前置判断后判据才自足。
- 退出：`quality_gate -QualityOnly` 25/25；第七道把新门自动纳入（删其声明 → `mixingUndeclared` 命中）。
### S68l 声明的边界要跟清单的边界对齐（0.1.301，已完成）

0.1.300 加了第七道证据，但只扫 `scripts/check_*.mjs`。`bump_version.mjs` 在自检里声明了 `mixingProbes`，
没有任何代码读它——声明成了装饰，而 `mixingDeclared` 少算一个也看不出来。

- 事实：加完声明当轮就能看出来（`mixingDeclared: 13` 而声明处共 14 处），当时记进了 deferred 就该当轮修。
- 修法：第七道的对象集合改成「门 ∪ 工具」，工具自检 stdout 收进同一张 `toolSelfStdout` 表。
- 判据：干净树 `mixingDeclared: 14`；把工具声明改成 `[['--nope']]` → `mixingRejected` 命中；删掉声明 → `mixingUndeclared` 命中。
- 备注：这轮的缺陷不是「别人留下的」，是上一轮自己留的口子。**同一轮里能看见的不一致，不要写进 deferred 交给下一轮**——
  deferred 的语义是「现在做不了」，不是「现在懒得做」。
### S68k 混用拒绝：从人工巡查变成第七道证据（0.1.300，已完成）

S141 补位置参数与取值参数、S144 补每道门自己的旗标——两次都靠人工按 SPEC 枚举。这一轮把这件事变成判据：
门自报混用面（`mixingProbes`），清单照它试一次。

- 事实：`check_release_ready --verify-gates` 原先把「门在不在 / 接没接 argv / 有没有自检 / 文档与 CI / 自检自报姓名」
  六道都核了，唯独没人核「混用会不会拒」；而这条正是 S141-S144 四轮反复出事的同一处。
- 判据分两半：声明缺失（`mixingUndeclared`）与「声明了却拒不住」（`mixingRejected`）各自判红；
  「拒了」要求 rc≠0 **且** 文案含 `--self-test 不接受`——只看退出码会把「参数拼错/文件不存在」当成功。
- 为什么不用形状判据：grep 门里有没有 `rejectSelfTestMixing` 会把实现钉成模板，改名换位就失效。
  自报 + 立刻验证是行为层面的契约，且与第六道（自检自报姓名）同一层次。
- 交付：`readMixingProbes` / `judgeMixingProbe` 两个纯函数 + `inspectGates` 第七道；13 门与 `bump_version` 各加声明；
  `docs/ci.md` 从「六道证据」改为「七道证据」并写清两条通路怎么红的。
- 备注：`check_convbench` 的 `ok` 是 `every(v === true)`，新加的声明数组会把自检判红——**给自检输出加字段前先看 `ok` 怎么算**。
### S68j 每道门自己的旗标，逐个核过才算铺完（0.1.299，已完成）

S141 修「位置参数与取值参数被自检吃掉」，S143 修工具侧。但每道门**自己的旗标**一直没逐个核过——而旗标恰恰是「做一件事」的开关：`--build` 是编译、`--online` 是联网核对、`--record` 是重写基线。

- 事实：`check_formal --build --self-test`、`check_scope --online --self-test`、`check_perf_commit --record --self-test` 三门全 rc=0。前两个让「编译」与「联网核对」没发生；第三个最贵——`--record` 会重写 `docs/perf-baseline.json`，而自检不写盘，用户以为基线重录完成。
- 为什么前两轮扫不到：S141 扫的是位置参数（`--self-test a`），S143 扫的是工具（`bump_version`），两次都对着「已经出过事的那一类」在扫。这一轮换了个枚举法——**把每道门的 SPEC 拉出来，凡 `flags`/`values` 多于 `['self-test']` 的就逐个跑一次混用**，三门当场现形。
- 交付：三门各接 `rejectSelfTestMixing`；`resolveOptions` 把 `parseArgs` 产物一并交出（审计要看 flags / values / positional 三处）；三门各加一条带护栏的子进程断言。
- 判据：三个混用 rc≠0 且文案含 `--self-test 不接受`；三门纯 `--self-test` 仍 rc=0、`ok:true`；`check_perf_commit` 的 `argvStatus.mixedRecord` 为 1。
- 退出：三门自检全绿；`quality_gate -QualityOnly` 通过；`docs/ci.md` 的口径从「十三门全部接入」改成「凡有 self-test 又有能力参数的门全部接入」。
- 备注：覆盖边界写清了——只认 `--self-test` 的门没有混用面，`check_release_ready` 自 S105 起自拒。**边界的写法比覆盖数更省事**：说「十三门」下一个人会去数门，说「凡有 A 又有 B 的」下一个人会去查条件。

### S68i `bump_version` 的参数契约：`--dryrun` 曾是真写盘（0.1.298，已完成）

上一轮把 `--self-test` 与输入参数互斥铺到十三道门上，但**工具**那一侧没扫：`TOOL_SELF_TESTS` 里唯一的 `bump_version.mjs` 根本没走 `lib/argv.mjs`。

- 事实：它只取「第一个不以 `--` 开头的参数」当版本号，其余一概不看。于是 `0.1.300 --dryrun`（少一个连字符）按 dry-run 未开启执行，四个文件的版本号被真改，rc=0；`0.1.999 --self-test` 自检跑完 rc=0，那个号一个字节都没核过。
- 为什么这条比门禁那几处更贵：门禁错了是「少判一次」，工具错了是**写盘**。一个拼写错误触发批量改写，是这个仓库里唯一一处「输入拼错 → 文件被改」的通路。
- 交付：改走 `parseArgs`（位置参数恰好一个、只认 `--dry-run` / `--self-test`），未知参数退出 1；`--self-test` 与版本号/`--dry-run` 混用由 `rejectSelfTestMixing` 拒绝。
- 判据：`1.0.2 --dryrun` 必须 rc≠0 且报 `unknown argument --dryrun`；`1.0.2 --self-test` 必须 rc≠0 且含 `--self-test 不接受`；`--dry-run 1.0.2` 与纯 `--self-test` 必须 rc=0。四个都实测过，前两个进自检的 `argvOk`。
- 退出：`bump_version.mjs --self-test` 全绿（`argvOk:true`，schema 仍是 `bump-version-selftest@1`，`check_release_ready` 的第六道证据要求因此不变）；`quality_gate -QualityOnly` 通过。
- 备注：`--dry-run` 与 `--self-test` 现在**二选一**（混用被拒）。理由不是保守——自检不读仓库，`--dry-run` 只在读仓库时才有意义，两者一起给必然是调用方搞错了一个。

### S68h 基线里多出来的后端键，一条判据都读不到（0.1.297，已完成）

上一轮结尾留的 open nit 说「`cross_backend_items` 的措辞在两个后端变三个时不清楚」。查下来措辞不是问题，**判据的枚举范围**才是：性能门能判的后端写死在四处循环里，名单外的键不会被任何一条判据读到。

- 事实：后端名单散在四处字面量里（PC-1 的 ratio 绑定、PC-3 的逐项循环、漂移门槛、按后端分组）。给基线 `reference` 加一个 `cuda` 键、给 `noise` 加一个 `cuda`、给 `reference_drift_max_ratio` 加一个 `cuda: 1.9`，三种情形都是 `ok: true` 且报告里一次都没出现 `cuda`（实测）。
- 后果不是脏数据：基线若真的录了第三个后端，那个后端的回归**整体不被判**，而 `ok` 是「所有 check 都过」，报告一路绿。读者会以为三个后端都核过了。
- 交付：名单收敛为 `KNOWN_TARGETS` 常量并由 PC-3、漂移门槛、按后端分组三处共同使用；新增 PC-0 在其余判据之前审计 `reference` / `noise` / `reference_drift_max_ratio` 的键，名单内与 `default` 之外判红并点名。
- 判据边界：只判「多」不判「少」。缺键是另一件事，由 PC-2 的 `missing` 与 PC-3 的逐项缺口点名——合并成一条会让「基线录多了」和「本轮没测到」长得一样。
- 退出：`check_perf_commit --self-test` 全绿（新增 `backendKeysAudited` 四组）；真实基线 `reference` / `noise` 键集均为 `wasm, native`、未设 `reference_drift_max_ratio`，PC-0 判绿；`quality_gate -QualityOnly` 通过。
- 备注：`default` 必须放行。它是 `reference_drift_max_ratio` 对象里的兜底档（S138 三档），不是后端名——把它判成未知后端，等于把上一轮刚做的三档定性整体作废。

### S68g `--self-test` 与其它参数是两种模式，不能混（0.1.296，已完成）

自检是「用合成样本验证门自己」，跑起来不读输入、不写文件、不比基线。于是它和任何输入参数
一起出现时，那些参数**一个都不会生效**，而退出码仍是 0。

- 事实（`--self-test` + 一个位置参数、逐门实测）：十三门里有六门曾 rc=0——`check_convbench`（两份输入一份没读）、`check_readme_sync`（`--fix` 被吃掉、磁盘没动）、`check_coverage`（报默认门槛）、`check_errors`（`--no-reverse` 被吃掉）、`check_bench`、`check_release_evidence`。`check_release_ready` 早在 S105 就以同一口径拒绝混用，是有现成模板的。
- 交付：`lib/argv.mjs` 导出 `rejectSelfTestMixing(tool, args, extra=[])`，把 `args.flags` / `args.values` / `args.positional` 一并查，命中即 `rejectArgs`，文案写清「请分两次运行」。六门各在 self-test 分支首行调用，并各加一条子进程断言（`*_SELFTEST_CHILD` 护栏，防自检递归）。
- 判据：混用必须 rc=1 且文案含 `--self-test 不接受`；纯 `--self-test` 必须仍 rc=0、`ok:true`。两组都逐门跑过。
- 退出：十三门 `--self-test a` 全部 rc=1；六门 `--self-test` 全绿；`quality_gate -QualityOnly` 通过。
- 备注：为什么不能靠输出日志区分——自检的输出长得和正常跑一模一样，混用的痕迹只存在于「本该被读的文件没被读」，那在日志里没有位置。只能靠退出码拦。

### S68f 反向门的中间一档：有两段、但都不够长（0.1.295，已完成）

上轮收尾时点了 `reverse.hidden` 这条盲区：新增消息若所有静态片段都短于 12 字符，只能人工核对，而门禁只印一个总数。

- 事实：全仓 629 条 `raise` 消息里，单锚点可判 579 条、**两段够长但各自不足 12 字符 10 条**、真不可核对 40 条。中间那 10 条一条都没被核对过——它们不是「短到没价值」，而是「短到单段不够、两段合起来够」。
- 交付：`scanAddedLines` 三档产出（`anchors` / `joint` / `hidden`）；`jointVerdict` 要求「最长两段（各 ≥4 字符）都出现在 `docs/errors.md`」；`hiddenItems` 逐条带 `longest` / `need`，stderr 从「N 条未核对」变成逐条「最长 11 字符，差 1 个字符就能进自动核对」。
- 另一个更糟的口子：无插值的短消息（`"plain short"`）以前既无 12 字符锚点、又因不含 `\{` 而不算 hidden——两条路都不进，彻底不可见。现在进 `hiddenItems`。
- 判据：`MIN_FRAGMENT = 4`，低于 4 字符的片段（`got`、`op`）在任何一页文档里都能撞上，拿它检索等于恒真。
- 退出：`check_errors --self-test` 全绿（新增 `jointOk` / `jointVerdictOk` / `hiddenCoversOk`）；正式跑 `messages:59`、`problems:[]`、`joint:0`、`hidden:0`（本轮无新增 raise）；`quality_gate -QualityOnly` 23/23。
- 备注：`midScan` 那三条样本的期望随之改了一条——`op \{a} expects …` 从 hidden 移到 joint，这正是本轮要挪的那一档。

### S68e 速查表里那七行从来没被校验（0.1.294，已完成）

perf/gate 线自查清单里的 open nit「`check_errors` 不接受族级省略写法」。查下来根因不是省略号，是**表格解析**。

- 事实：`docs/errors.md` 有 59 行表格行，`rows()` 只解析出 52 行。丢的 7 行分两类——条件列写转义竖线（`t < 0 \|\| t > 1`，4 行，裸 `|` 切列把第 4 列切成 `\`），实现位置写多个文件（3 行，旧正则只认单个路径）。两类都被 `.filter()` 静默丢掉，既不进校验也不进计数。
- 交付：`scripts/check_errors.mjs` 的 `splitRow` 先换占位符再切列；`rows()` 返回 `paths[]`（保留 `path` 兼容）；新增 `checkRow` 定型「首项必须逐字包含，其余位置只要求存在并列进 `sameJudge`」；新增 `unparsedRows`，解析不出的行直接判红。
- 判据（为什么不写省略号）：省略号会让下一个人以为这里收敛成了同一条；而读者是照消息原文搜索的，`got …` 搜不到任何东西。
- 立刻抓出的两条真错（已改）：`needs \{N} elements` 的 N 在源码是小写 `\{n}`；`bce_loss … got …` 应为 `got \{t}`。
- 退出：`check_errors --self-test` 全绿（新增 `escapedPipeOk` / `multiPathOk` / `checkRowOk` / `unparsedOk`）；`check_errors` 正式跑 `messages: 59`、`problems: []`、`sameJudge` 3 条；`quality_gate -QualityOnly` 23/23。
- 备注：`docs/errors.md` 是混合换行（59 CRLF + 21 LF → 65 + 21），两次改动都按字节替换以保住既有换行，`git diff` 干净到行。

## Phase 7：输入上限与判据落点（0.1.310–0.1.329）

从这一段起，排期单位变成「一次真实缺陷一次发版」：没有预定主题，只有台账（`.csiv/`）里
「这一版修的是哪一个能被第三方复核的错」。下面按**族**分组——族内几版是同一个形状的不同面孔，
族与族之间是判据位置的迁移。

### 族 A：形状算术在 `Int32` 里算，算完直接进 `Array::make`（0.1.310–0.1.314）

共同的形状：入口相信调用方给的尺寸，`Int32` 乘法回绕出一个**看起来合法**的小数字，
`Array::make` 顺利返回，坐标按真实量级展开，于是在下标处 `PanicError`——它不可捕获，
调用方的 `try` 救不了，库把宿主进程带走。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.310 | `arange` 的长度先按 `Float` 算、在转 `Int32` **之前**判上限（`numel_cap()` 成为上限的单一出处）；此前 `4e9` 回绕成负数被「空区间」吞掉。 |
| 0.1.311 | `cat` 的首轴和改走 `Int64` 并判上限：四个 `[2^30, 0]` 加起来是 `2^32`，回绕成 0 后与 `numel_of([0,0])` 互相印证，静默返回空张量。 |
| 0.1.312 | `pad` / `conv2d` 的尺寸算术抬到 `Int64`，且 `conv2d` 要防**判据自己**溢出（`out_h` 单独就能到 `2^33`，四因子连乘会回绕成负数让 `> cap` 为假）。 |
| 0.1.313 | `concat` 是 `cat` 的另一份实现（`ops/index.mbt`）：报错没错但诊断错了——用户看到「负维度」，会去查自己写的形状。改成 `concat result needs … above the limit`。 |
| 0.1.314 | 契约轮：八个入口（broadcast / pad 单轴多轴 / cat / concat / conv2d 两个极值 / stack）各喂一个越限输入，要求落在「正常返回」或「`TorchError`」两种结局里。**这一版没有新缺陷，产出是把偶然的干净变成可回归的属性。** |

### 族 B：判据的单一出处，与「本地全绿」这件事本身（0.1.315–0.1.321）

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.315 | 13 条 `deprecated_syntax` 清空并变成第 16 道门：警告不影响退出码、不影响测试、不影响格式化，所以三条判据全绿而它一条不少——「现在能编、将来不能」不该靠人记。 |
| 0.1.316 | `ops/util.mbt::numel_of` 跟上 `core.numel`：静默回绕的伤害不是「算错了」（下游会拒），是**它给出的那个小数字是一个看起来合法的缓冲长度**。判据顺序同时修一处——`0` 轴必须先短路，否则空张量会被判成越界。 |
| 0.1.317 | `conv2d` 的负 `padding` 在参数那一行拒。此前它撞的是 `kernel larger than padded input`——**用户读到的意思是他 kernel 写大了**。判据的价值不只在「挡住了」，还在指对了地方。 |
| 0.1.318 | `check_deprecated_syntax` 的 self-test 缺 `mixingProbes`，CI 连红六次而本地八轮发版一次没看见：`check_release_ready` 的三项混用字段只在 `--verify-gates` 时有值，不带参数时是三个 `null`，被读成了「没问题」。修法是把 `quality_gate.ps1` 真正用起来。 |
| 0.1.319 | `null` 不能再长得像「没问题」：新增 `mixingChecked` / `mixingHint` 两个显式字段；同时补上第二处判据不对称——本地跑 `moon check --target native` 不带 `--deny-warn`，而 CI 带，13 条警告在 CI 是 13 个错误。 |
| 0.1.320 | 第三份 `numel_of`（`tensor/view.mbt`，私有）让 `zeros([0]).reshape([65536,65536])` 通过长度校验。0.1.311 钉的是「下游会拒」，那是容忍现状；这一版让 `reshape` 自己拒。顺带删掉 `permute_data` 那次不必要的乘法。 |
| 0.1.321 | 收敛时发现三份 `numel` 是**三份不同的规矩**：`@core.numel` 拒负轴，两份手写版本一路算到 `-4` 并原样返回，调用方拿它去 `Array::make(-4)`。结论改成「它们不是冗余，是分叉」，两份手写实现都改成 `@core.numel` 的入口。 |

### 族 C：体检轮——把逐入口手写探针换成扫描器（0.1.322）

前九轮修的每个 blocker 都是同一个形状，逐个入口手写探针是 O(n) 的，漏一个就重演一次。
`ops/shape_sweep_sprint166_wbtest.mbt` 用固定种子 LCG 生成 60 组形状（rank 0–4、含 0 轴与长度 1），
把 55 个 ops 入口全喂一遍，判据只有「正常返回」或「`TorchError`」——**文件跑完本身就是结论**，
一次 panic 会让进程退出。同一轮还把 `OpKind` 的四个分类函数与 `model_from_json_string`
的拒绝面钉住：`moon coverage analyze` 显示 `is_elementwise` 两行**从没被执行过**（`pub`、零调用、零测试）。
两台扫描器零命中，说明前面九轮的修法在「讨厌输入」下没有残留的 panic 面。

### 族 D：`to_int` 的两种失真——饱和与截断（0.1.323–0.1.324）

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.323 | `gather` / `embedding_gather` 把索引判据搬到 `Double` 域：原写法先 `raw.to_int()` 再判范围，**测的是饱和器不是索引**，消息报的也是转换后的值（用户写 `4294967296`，被告知「index 2147483647 越界」）。同轮删掉循环后那份重复的范围检查——同一条规则写两遍，是两遍开始分叉的方式。 |
| 0.1.324 | 同一条饱和路径在 `ir/exec.mbt` 还有二十余处 `attr(...).to_int()`（轴、stride、kernel、`k`）。当时的安慰是「`ints_of` 在读图时判过」，但那只覆盖**从文档读进来的**图，程序直接 `add_node` 构造的图不经过它。新增 `int_attr_value` / `attr_int`，消息点名属性并原样回引。 |

### 族 E：判据拒得对，话说的是另一个参数（0.1.325–0.1.329）

这一族没有一处「没挡住」，全都是**挡住了但归错了责**，而错误的消息比没有消息更贵：
它把人引去检查一个本来就对的参数。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.325 | `accum` 一族只有 `micro_batch` 的判据、`batch_size` 没有，于是 `batch_size = 0` 的调用者看到「micro_batch 8 exceeds batch_size 0」——8 是默认值，真正越界的是 `batch_size`。三处补上并**排在 `micro_batch` 之前**：两个参数同时错时，先说话的是真正错的那个。 |
| 0.1.326 | 占权重的层一个都不查尺寸（`Conv2d::new(1, 1, 0)` 能建、能跑、梯度全 0，输出还比输入大一圈）；这一类不靠下游兜底，因为 **0 是合法的张量形状**。五条判据补在 `Conv2d::new`，两条在 `Linear::new`，一条在 `BatchNorm2d::new`。 |
| 0.1.327 | 「包着别的层的层」把归责转错了方向：`TransformerBlock::new(0, 2)` 报的是 ffn 宽度（而 `ffn_dim` 是调用者留在默认值的那个），`BatchNorm1d::new(0)` 报的是 `BatchNorm2d`。委托该转的是算术，不是归责。 |
| 0.1.328 | `SGD::new` 判 `lr`、判 `momentum`、判 `nesterov` 组合，**不判 `weight_decay`**：负系数不是「少正则一点」，是把权重推向增长（`lr=1.0, wd=-0.5` 走一步 1.0 → 1.5），`NaN` 则第一步就把每个参数写成 `NaN`。 |
| 0.1.329 | 学习率是全文件里唯一**允许**被改的超参（scheduler 每步都在改），于是恢复路径成了唯一没有判据的地方。`state_lr` 判 `>= 0 && < +inf`（**0 合法**，cosine 的 `min_lr = 0` 是真实发生过的状态）；构造侧七处 `!(lr > 0.0)` 一并改成正向写法，`+inf` 不再被接受。 |


## Phase 8：半条判据，与「它必须是一个整的个数」（0.1.330–0.1.336）

六个版本修的是同一句话的两种残缺：**判据只写了半边**（`x < 0.0` 放过 `+inf` 与一切越界有限值），
以及**没说它必须是整数**（`1.9` 有限、非负、远小于 `2^31`，三条全过，然后静默变成 `1`）。
危害的形状也一致：训练看着在跑，学习率曲线或调度已经死了，事后无法从检查点看出是什么时候走岔的。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.330 | 优化器 `steps` 与二阶矩：`"v":[[-1.0]]` 被接受，一步后参数写成 `NaN`；`"steps": 1e999` 被接受并饱和成 `2147483647`，之后 Adam 的偏差修正恒为 1。`check_second_moment` 让 `v` 与 `square_avg` 共用一条判据；**只判符号、不判有限性**是刻意画的线（发散后的 moment 是唯一记录，`nonfinite_state` 钉着另一半）。 |
| 0.1.331 | 训练文档的 `step` / `epoch` 同一个形状：`0 <= x < 2^31`，负数沿用原句。这是 0.1.330 的同一处判据写在另一个文件里——上一轮只修了其中一个。 |
| 0.1.332 | `ReduceLROnPlateau` 的四个计数器第三次出现同一形状（`bad` 饱和就一路降到 `min_lr`，`cooldown_left` 饱和则永不降档）。判据抽成 `core.count_fits_int32`，这是给「第四个读者」的东西——`to_int()` 饱和而不报错此前只在三处注释里各写一遍。 |
| 0.1.333 | 上一版刚抽出的 `count_fits_int32` 自己漏了整数性：`"steps": 1.9` 被接受、读回第 1 步。补成三段（`>= 0`、`<= numel_limit`、`== floor`），三个读取点一行不用改；**一条新消息都没加**，读报错的人不必再学一句话。 |
| 0.1.334 | 沿着同一个 `to_int()` 往上问：还有谁在从文档读一个必须是整数的东西？答案是张量文档的 `shape`，而它是所有文档的底。`{"shape":[2.5],"data":[1,2]}` 装载成功——截断后的 `[2]` 与 `data.length()` 正好吻合，`checksum` 又只对 `data` 求和，两条防线都看不见。 |
| 0.1.335 | 下一层是 `dtype` 与 `data` 不一致：`i32 [1.5, -1.5]` 装载成 `[1, -1]`，截断前后和都是 0。判据用存储精度的唯一执行点 `dtype.cast_value(n) != n`，一句话同时挡住 `i32`/`i64` 的小数与 `bool` 收到 `2`；**浮点 dtype 刻意不判**，那会把一个既有用法变成错误。 |
| 0.1.336 | 同一堵墙的第三种：**凡是保住总和的失真，`checksum` 都测不到**（重排 `[1,2]→[2,1]`、等和的 `[0,3]`）。修法不是改 `checksum` 的含义，而是追加一个位置加权和 `fingerprint`，且**只在字段存在时校验**——0.1.335 及之前写出的文档仍然可读，这条兼容路径由测试钉住。 |


## Phase 9：不可达分支的三类处置（0.1.337–0.1.348）

这一段的主线是「零覆盖的那一行到底是什么」：覆盖率为零有四种完全不同的原因，处置也各不相同——
**欠测试**（补用例）、**死守卫**（删掉，并写下为什么它恒假）、**结构上不可达但该保留**（写明理由，
不删不补）、**从未被产生过的失败路径**（拆入口让它可测）。把这四类混成一句「不可达」，
下一个人就会照着它去补一个永远补不上的测试。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.337 | 九条拒绝（`conv2d` 四条、`avg_pool2d` 五条）零覆盖——不是「少写了检查」，是「写了检查但没有东西守着它」，把任一条比较改反全部测试仍绿。九条**先实测再写下**，钉的是已证实的行为而不是提出的期望；同轮还标出三处故意不可达的分支。 |
| 0.1.338 | 上一版标成「故意不可达」的三处，这一版**删掉了**：`conv2d` / `max_pool2d` / `avg_pool2d` 各自先判一次越界、再在算出输出后判一次，两处 `raise` 的是同一句消息，后一处算术上恒假。留着的代价不是两行，是**审计读到的是错的信息**。 |
| 0.1.339 | 删掉一条并行的第二套文档解析器：`model.mbt` 自己解析一遍 `graph.inputs`，自带四句消息，而用户永远看到的是 `serialize.mbt` 那四句——左列四句只出现在源码、覆盖率清单与「`docs/errors.md` 的缺席处」。不是删死代码，是把两份读同一字段的解析器并成一份。 |
| 0.1.340 | 自己的代码验了上一版的结论：0.1.336 加的重排检测有一个分支被**一个字符串**关掉了（`"fingerprint":"x"` → 重排装载成功、无任何提示）。`checksum` 的同类宽松保留（那是 v0.1.32 之前的兼容窗口），`fingerprint` 没有旧文档需要兼容，所以收回。剩下的「字段整个被删掉」这条边界写进 `docs/errors.md`，不留给下一个人自己发现。 |
| 0.1.341 | 0.1.338 删死守卫时只看了 `ops/`，同样的守卫在 `ir/shape_infer.mbt` 还有两份——它是从 `ops/` 抄过去的，连**已被删掉的第二道守卫**一起抄了。同轮分类出「不可达但该保留」那一类：`values[idx]` 需要索引安全，删掉之后越界会变成 panic 而不是一条消息。 |
| 0.1.342 | 「一句话只写了一次、也确实只有一个出口，但没有任何测试阻止它被改坏」——`einsum` 的六条拒绝是本轮对象。改坏一条的症状不是崩，是**把用户的错拼当成合法**（对角判断反过来，`"ij,jj->i"` 会被当收缩接受）。断言按实测的**顺序**写：尺寸检查先于对角检查。 |
| 0.1.343 | `nn.Module` 是 `pub` 而不是 `pub(open)`，「自带模块」这条路一直关着（`Cannot implement trait … because it is readonly`）。门一开就露出 `confusion_matrix` 的静默错位：`classes` 每批无条件覆盖，前批的预测被放到一张它不存在时还不存在的网格上——3×3 矩阵、4 个样本、无报错。首批定宽，后续不一致即拒。 |
| 0.1.344 | 同一规则铺到另外三个 trait（`Optimizer` / `OptimizerState` / `LrSchedule`）。**这一版真正的价值是「走通」不是「打开」**：解锁一个扩展点却不驱动它，等于换一种方式关门，所以写了 `S188Opt` + `S188Plan` 交给 `fit` 跑通，四条断言各挡一种「测试假装通过」——第四条（参数真的变了）是差点漏掉的，第一版 fixture 用 `Linear(2,1)` + 全 0 目标，`steps`/`seen` 都对而参数分毫未变。 |
| 0.1.345 | S185 定的规矩「删一处守卫后用同一算术 grep 全仓」**执行了，但搜法错**：搜的是那句话和那个标识符，而拷贝把标识符从 `od` 改成了 `out_dim`。第三份在 `core/shape.mbt` 的 `reduce_grad_to_shape` 里。规矩对，搜法错——所以结论改成「删守卫之前先按算术搜」。 |
| 0.1.346 | `batch_size` 判据的第三份（`fit_validated_accum`）：S45 测过它另外五条，恰好跳过这三条，因为「和上面那个函数是同一件事」——**「显然一样」正是前两份长期零覆盖的原因**。顺带钉住判据顺序：两者都错时，报的是先判的那条。 |
| 0.1.347 | 校验器的失败路径从来没有被产生过一次：`assert_ops_check()` 只能配合全过的 `ops_check()` 使用，于是「失败时说什么」这段代码从未执行——而它恰恰是这东西存在的理由。拆出 `assert_op_checks(rows)`，失败行可注入，调用方也能只断言一个子集。 |
| 0.1.348 | 被当成「刻意取舍」钉在测试里的东西，其实只是实现的副作用：`seed % 100000000` 的折叠唯一的可观察后果是丢掉 `Int32` 高位，让相差一亿的两个种子共享同一条流。**一个静默忽略高位参数的 `seed` 比没有 `seed` 更糟**。删掉折叠、写整个 `Int32`（单射且仍定长），测试从「钉住碰撞」改写成「钉住折叠本该买到的性质」。 |


## Phase 10：随机性的独立性、账本与门禁自己（0.1.349–0.1.358）

最后这一段的三条主线互相咬合：
（1）**「每实例一条流」这个承诺只在部分层兑现**，四次修的是同一个派生算术；
（2）**账本（`docs/limits.md`）开始撒谎**，于是「已消除」被做成有约束的标记；
（3）**门禁自己也需要被门禁看着**，新门接入要改三处，三处由元门禁逐一核对。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.349 | 两层 dropout 丢的是同一批位置：`chacha8()` 不带种子让每个实例从同一起点出发，**per forward 独立做到了、per layer 独立没做**——正则化退化成「一层，跑两遍」。派生键取 `-1 - fresh_id()` 落在负半轴，永不与调用方显式 `seed >= 0` 撞流。 |
| 0.1.350 | S193 之后 `fit(seed=)` 不再保证权重可复现——这**不是回归**，是把一直存在的边界暴露出来：`seed` 只决定批序，从不进模型；以前「看起来可复现」是因为所有 `Dropout` 共享同一条固定流。这一版不改行为，只**说清楚**（`fit` 文档、`usage.md`、`limits.md` 三处同步），并把边界本身写成用例（无种子两次分叉）。 |
| 0.1.351 | 账本开始撒谎：`broadcast_index_map` 的零 stride 分支在 0.1.345 已删而账本仍写「保留为除零防护」；`clip_grad_norm_per_param` 的同一处被两个 sprint 各登记一次。没有新增自动判据——试过「把账本里的代码片段拿去源码里搜」，89 行里 20 行搜不到且多为描述，误报率让门禁变成噪声；改定「每轮人工核 3 条」。 |
| 0.1.352 | 又三条腐化，外加一条面向用户的文案缺陷：`equal_mask` 用 `catch { _ => raise @core.InvalidArgument("unreachable") }` 表达「这一支走不到」——那句话里有三个空缺（哪个函数、多少元素、原始原因），而且它不在 `docs/errors.md` 里。 |
| 0.1.353 | 「不可达」写成「还在」，于是把「已消除」做成有约束的标记（`limits-gate@2`）：标了「（已消除）」的行必须写清是哪个版本删的，否则门禁失败。理由是「已消除」是一个承诺——没有版本号，这个标记只是「我听说了」。 |
| 0.1.354 | `seed = Int32::max` 时权重跟着种子、偏置不跟：`seed + 1` 回绕成负数，偏置落进「不复现」哨兵。**一半参数可复现、另一半是固定流，比整层都不复现更难发现**。新增 `nn/seed.mbt::bias_seed_of`，派生在 `Int64` 里做。 |
| 0.1.355 | 两个默认的注意力层是同一个层复制两遍：`MultiheadAttention` 用常数 `211`、`TransformerBlock` 用 `307`，把「默认每实例一条新流」换成了「全世界同一个初始化」，`seed = 211` 还成了默认值的隐藏别名。收进 `sub_layer_anchor` / `sub_layer_seed`，且**不能用负数派生**——`chacha8()` 对任何负 seed 都是同一条固定流，这正是原作者要用常数绕开的原因。 |
| 0.1.356 | 同一行写法在四个文件里出现四次，S199 修了两个，这一轮把剩下两个（`GRUCell` 401 / `LSTMCell` 407）换掉。**真正的产出是把「扫一族」变成门禁**：`seed-defaults-gate@1` 扫 395 个 `.mbt` 抓 `if seed < 0 { 整数 }`。首次接入被三条元门禁拦下（脚本表 / `ci.yml` self-test / `mixingProbes`），据此在 `docs/ci.md` 写下「新增一道门要改三处」。 |
| 0.1.357 | 一个测试在仓库里躺了十三个版本、从来没有通过或失败过：`train/probe_s188_control_wbtest.mbt` 只 `println` 零断言，把测试总数抬高 1。删掉它是零成本，真问题是它凭什么能留那么久，于是有 `probe-tests-gate@1`——判据刻意取「打印 + 无断言」，只判「无断言」会误伤 14 处正当写法。 |
| 0.1.358 | `NaN` 在排序里既不算大也不算小：`topk` 的插入排序把它推到中间（两个不同输入都给出 `indices [2,1,0]`），而账本写成「按索引顺序退化」——**一行文档在描述一个不存在的保证，比没有这一行更糟**。`row_topk` 是另一套实现、坏法相反（NaN 只在第 0 列赢）。两处统一成「`NaN` 是最大值」，与 `max` / `argmax` 同口径。 |

### 这一段的数字

- 版本跨度 0.1.310 → 0.1.358（49 版），测试 1239（0.1.314 实测）→ **1353**。
- 门禁在这一段里从「几条 shell 检查」长成一张有元门禁的清单：`check_deprecated_syntax`（0.1.315 立起第 16 道门；0.1.358 时 `quality_gate.ps1` 共 33 步，自检与正式分别计步）、
  `check_local_mirror` 的 R1/R6/R7、`limits-gate@2`（0.1.353）、`seed-defaults-gate@1`（0.1.356）、
  `probe-tests-gate@1`（0.1.357），以及「新增一道门要改三处」这条元规则（0.1.356 立、0.1.357 首次一次通过）。
- 教训收敛成一句：**规则写在复盘里对下一轮的自己零作用**，只有写成可机读的约束（门禁、阈值、带版本号的标记）才会被执行。



## Phase 11：文档账本也要有门（0.1.359）

这一段只有一版，但它补的是上一段结尾那句教训漏掉的一半。

Phase 7–10 的结论是「规则写在复盘里对下一轮的自己零作用，只有写成可机读的约束才会被执行」。
可当我把这句话用在 roadmap 自己身上时，才发现它从来没被用在自己身上过：`limits.md` 有门、
`errors.md` 有门，**roadmap 一行校验都没有**。它是全仓唯一一份「只靠人记得去写」的账本，
于是它停在最后一轮有人记得的那个版本——0.1.299，停了 59 个版本。

补完 145 个版本的出处之后立刻上锁，而不是等下一次腐化：

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.359 | 第十四、十五道门 `roadmap-versions-gate@1`：V1「CHANGELOG 有块而 roadmap 无出处」逐版点名；V2「顶部版本号不等于最新 CHANGELOG 块」直接红。**V2 是本轮真实的腐化方式**，比缺版本更隐蔽——数字在，只是旧。自检验三条（缺版本抓得到 / `0.1.40` 不被 `0.1.400` 满足 / 头部过期报得出），负向验证两条都按实测记下。门禁 33 → 35 步。闸门的边界也写清了：不要求每版一节、不核示例版本号。 |

### 这一版的边界

`0.1.1–0.1.51` 没有 CHANGELOG 块（0.1.52 才开始记录），因此不在 V1 的核对范围里。
这一段的设计过程**没有被补**，也没有被编——roadmap 里写明「这一段的历史只剩 `git log`」。
一个门只能守住「有记录的版本不丢」，守不住「从来没记过的版本是哪些」，后者要靠人认出缺口。

## Phase 12：判据只写一次，写两遍就分叉（0.1.360）

这一段只有一版，它是 Phase 7–10 那条主线在**同一个判据上第二次**被抓住，而这次抓错的地方
正是「两套实现」本身。

0.1.324 把执行路径上二十余处 `attr(...).to_int()` 收进 `int_attr_value`：先判整数、再判
`Int32` 范围、最后才转。当时那次修复被认为是收口了，因为**执行侧确实再没有裸转换**。
可形状推断那一侧是另一张表：`ir/shape_infer.mbt` 里九处属性读取仍是裸 `to_int()`，
于是同一张手搭的图两条路两个结论——`infer_shapes` 接受 `max_pool2d kernel = 2.5` 并按
`k = 2` 推出 `[1, 1, 2, 2]`，`execute` 拒它。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.360 | 判据从 `ir/exec.mbt` 挪到 `ir/attr.mbt`，成为执行与推断共用的唯一一份；`shape_infer.mbt` 九处全部改走它（`dim_of` 加 `what`）。`what` 标签与执行侧逐字相同，`mean_dim` / `sum_dim`、`topk` / `topk index` 按算子分叉。`permute` 的判定次序也对齐：两侧都先数轴、再判整数。`keepdim` 与 `largest` 是布尔语义，刻意不动。测试不写两份期望，只断言两侧是同一句话。 |

### 这一版的边界

这次的教训不是「又漏了一处」，而是「修好一处之后，**凭什么知道那是唯一的一处**」。
0.1.324 的修复有测试、有 CHANGELOG，唯独没有一个去找出「还有谁在读同一个属性」的扫描。
所以下一轮要补的不是又一条用例，而是一道能回答「`ir/` 下还有没有裸 `to_int()` 读属性」的检查器——
判据的单一出处，得由机器来守。

## Phase 13：判据的单一出处由机器来守（0.1.361）

上一段结尾把下一轮该做的事写成了文字。这一段把它做完——**文字写在复盘里对下一轮零作用**，
这条教训 Phase 7–11 已经付过三次学费（roadmap 腐化 145 版、`limits.md` 三处腐化、错误表位置过期）。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.361 | 第十六道门 `attr-int-reads-gate@1`：R1 判 `ir/` 生产代码里的 `attr(...).to_int()` 与 `attrs[...].to_int()`（逐处点名行号与原文），R2 判共享家 `ir/attr.mbt` 三个函数齐不齐。**刻意不判「所有 `to_int()`」**——`keepdim` 与 `largest` 是布尔语义，判宽了会逼人改语义去过门。自检喂 7 条样本、要求恰好抓 3 条；注释先剥再判，否则上一版写下的「旧写法已废弃」会把自己判红。负向验证实测：改回一处裸读 → 红并点名 `ir/shape_infer.mbt:254`，还原即绿。门禁 35 → 37 步。 |

### 这一版的边界

这道门只守 `ir/` 一个包。`ops/` 的索引张量（0.1.323 的 `gather`）、`tensor/format.mbt` 的文档字段
（0.1.334）各自有各自的整数判据，形态不同、证据也不同，**没有理由塞进同一道门**：
一个门只能有一个判据，判据一多，红线就说不清是哪条。

## Phase 14：上一个参数的判据，下一张表还没收到（0.1.362）

Phase 12 与 13 讲的是「一份判据、一个扫描」。这一段是同一族缺陷的第三种形态，
也是最难自己发现的一种：**判据确实只有一份，但表有两张，这轮只把其中一张换了。**

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.362 | `conv2d` 的拒绝面在推断与执行两侧统一：补 `padding < 0` 判据（此前 `padding = -1` 让装载校验算出合法的 `oh = 2`、放行，第一次执行才拒）；输出尺寸算术抬到 `Int64` 并复制「逐步乘、越限即停」（`padding = 2^30` 原先把原因掉包成 `window larger than padded input`）；四句文案与错误类型对齐执行侧（`stride must be positive`、`kernel larger than padded input` 由 `ShapeMismatch` 改 `InvalidArgument`、`channel mismatch: a vs b`、`output needs … above the … limit`）。测试仍只断言「两侧同一句话」，三条既有用例按新文案更新。1359/1359。 |

### 这一版的边界

这一版**没有**新增门。`conv2d` 的这一族（参数符号、尺寸算术、错误类型、文案）能不能被机器守，
取决于「两条路对同一张图的结论是否可比」——这需要一个把坏图喂给两侧再比字符串的检查器，
而它的成本远高于 `attr-int-reads`（后者只读文本，前者要跑编译后的代码）。
在拿准它的形状之前，先把缺陷修掉、把判据的写法固定下来；
**修一次不写锁是欠账，但写一把说不清判据的锁是负债。**

## Phase 15：负数尺寸不是形状，是回绕的痕迹（0.1.363）

Phase 14 的结尾写着「这族需要一个跨路比对的检查器，先修后锁」。这一版是同一族的下一处，
但它的表现比 `conv2d` 更坏一层：**`conv2d` 只是「接受」，`pad` 是「接受并给出一个负的形状」。**

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.363 | `Pad` 的单轴上限在推断侧补齐：`out[axis] + left + right` 的 `Int32` 加法抬到 `Int64`，越 `numel_cap` 即拒，文案取执行侧原句 `pad result needs {N} elements on axis {k}, above the {cap} limit`。此前 `pad([1,1,1], [2^31-1, 0])` 让推断侧返回 `[1, 1, -2147483648]`：装载校验通过、`numel` 为负、随后的 `ShapeMismatch` 与真实原因无关。多轴乘积越限仍由执行侧 `tracked_output` 拒（与 `ops/pad.mbt` 同一口径）。新用例三例 + 合法对照，1362/1362。 |

### 这一版的边界

**只挡「单个轴自己就装不下」。** 多轴乘积越限（每个轴都合法、乘积超上限）仍只有执行侧在判：
构造那样一张图需要真实分配接近 2^31 个元素的输入，测试成本高于它能证明的事。
这条边界写在 `ops/pad.mbt` 的注释里，本轮把它复制到推断侧，是为了两条路说同一句话，
而不是宣称乘积也上了锁。

## Phase 16：两侧一起错，跨路比对就看不见（0.1.364）

Phase 14 与 15 的判据都是「两条路说同一句话」。这一版把这个判据本身撞出边界：
**当两条路抄的是同一句错，它们当然说同一句话。**

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.364 | `narrow` 的上界 `start + length` 在 `Int32` 里回绕：`start = 2^31 - 1`、`length = 1` 时上界成 `-2^31`，判据通过，随后 `xdata[start * dim_stride]` 是越界读——`PanicError` 而不是 `TorchError`，调用方的 `try` 救不了。`ops/index.mbt` 与 `ir/shape_infer.mbt` 写的是同一句，所以两侧同时放行。修法：两侧都把上界算在 `Int64` 里，消息仍写 `[{start}, {end})`，但 `{end}` 是真值 `2147483648`。`ir` 205/205、`ops` 258/258、全仓 1365/1365。 |

### 这一版的边界与收获

**「一致」是可检的，「正确」不可由一致推出。** 前两版靠「两侧同一句话」抓缺陷，
这一版证明它只能抓「分裂」，抓不到「共错」。共错只能靠另一类证据：参数极端值下
**进程是否活得下来**（这一版是越界读）或**消息里的数字是否可解释**（`-2^31` 显然不是窗口上界）。
下次再遇到同族，先问「这句判据的边界值是什么」，而不是「另一条路说的一样吗」。

另一个收获写在 CHANGELOG 的「记一笔」里：`check_errors.mjs` 的反向核对只扫新增的 `raise` 行，
消息字面量改动而 `raise` 行没动时它 `checked = 0`（本轮实测）。**门看起来绿，是因为它没看。**
这东西要单独一轮去补，不塞进本版。

## Phase 17：门是绿的，是因为它没看（0.1.365）

Phase 16 的「记一笔」在这一版被处理掉。缺陷不在产品代码里，在**判据选错了对象**：
`check_errors` 的反向核对以「行」为单位，而消息属于「语句」。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.365 | `check_errors` 反向核对改为按 `raise` 语句判：语句可从上下文行开始，按括号平衡收集到闭合，语句内有任一新增行即核对。括号平衡**先剥字符串**（消息里的 `)` 不能截断语句）；diff 取 `--unified=3`（`--unified=0` 没有上下文行，语句头就永远找不到）。自检新增三条探针（上下文头 + 新增消息 → 必须抓到；上下文头 + 删除消息 → 不该进；带 `)` 的跨行消息 → 后半句锚点必须在），负向验证打真文件：删掉 `docs/errors.md` 的 `narrow [` 行即红并点名锚点与源文件。门禁仍 37/37，测试基线不变（改的是门禁自身）。 |

### 这一版的判断

三处改动**缺一条洞就还在**，这一点是本轮最贵的收获：

- 只做「按语句收集」而不带上下文 → `raise` 永远不出现（`--unified=0`），`checked` 仍 0；
- 只做上下文而不剥字符串 → 消息里的 `)` 让语句提前闭合，后半句丢失；
- 只剥字符串而不按语句 → 回到原点。

也就是说：**一个洞的补法常常是三条互相依赖的判断，先做到两条时门仍然是绿的。**
绿不等于看过，这一点在门禁自身比在业务代码里更容易骗人——业务代码至少有测试盯着。

## Phase 18：判据是对的，测试却分不出它（0.1.366）

Phase 17 修的是「门没看」，这一版修的是「测试没分辨」。同一个形状：绿是绿的，
但它绿的**原因**不唯一。区别在于证据来源——不是覆盖率（那两行的覆盖率一直是 100%），
是变异测试：把 `core/shape.mbt` 的累加器判据 `n <= numel_limit` 改成 `<`，全套
1368 条一条不红。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.366 | `core/numel_cap_edge_sprint211_wbtest.mbt`：上限本身合法（`[2147483647]`、`[2147483647, 1]`、`[1, 2147483647]` 返回 `2147483647`），部分积**恰好**落在上限后还得继续乘（`[2147483647, 2]`、`[2147483647, 1, 1, 2]` 报 `needs 4294967294 elements`），0 轴仍优先（`[2147483647, 2, 0]` 是 `0`）。库代码零改动：判据本来就是对的。负向见证是定向破坏（`<` 后新用例红并显示得到空串），同 seed 变异复跑 `MS 0.875 → 1.0`。 |

### 这一版的判断

`[65536, 65536]` 与 `[46341, 46341]` 在**第一个轴就**越限，`<` 与 `<=` 给出同一结果，
所以 S68 那批用例再多也不会碰到这条边界。只有「部分积恰好等于 2147483647、其后还有
轴 > 1」能把两个比较分开——`[2147483647, 2]` 就是那一例。变异测试找到的 survivor
必须逐个判「等价还是漏测」：这一条是漏测（`<` 会让形状要两倍元素数却返回一半），
不是等价变异体。

**一条边界被两边夹住，才叫钉住。** 「刚好合法」与「刚好越界」是同一次判断的两侧，
只写一侧时，把 `<=` 改成 `<` 的人不会看到任何红。

## Phase 19：同一个文件两个 MS（0.1.367）

Phase 18 钉的是「测试分不出判据」，这一版钉的是「你读的那个数字属于谁」。
`变异.py` 的 `MS` 只在它跑过的那批用例上成立：同一个 `tensor/view.mbt:277`，
`-p tensor` 报 `0.875`（survivor 的两条断言其实在 ops 包），`-p ops` 报 `0.625`
（survivor 全落在 tensor 包内部的路径）。两个都不是这个文件的 `MS`。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.367 | `ops/cat_grad_rows_sprint212_wbtest.mbt`：两个行数不同的块（`[2, 2]` 与 `[1, 2]`）走 `cat` 反向，权重逐元素不同；此前的 cat 反向用例块首轴都是 1 或 1 维，按行切与按尾宽切算出同一个长度。库代码零改动；真正落到工具上的是技能 1.49.0 的 `scope` 段（`package` / `consumers` / `restricted` / `hint`）与规则 12 ⑥。 |

### 这一版的判断

统计型判据（`MS`、覆盖率、`checked` 数）都是**口径的函数**，所以报告里必须写清
「跑了谁」。这次最容易犯的错不是没找到缺陷，而是把口径产物当成缺陷证据：
`-p tensor` 下的 survivor 看着像「这一行没人盯」，真相是盯它的断言在隔壁包里。

## Phase 20：第 0 步的 1 ulp（0.1.368）

Phase 19 学会了问「这个数字是谁的」，这一版回到断言本身：`epoch <= 0` 的早退是把
「第 0 步不衰减」写成代码，而这句话此前只活在注释里。变异把它变成可断言的事——
`CosineAnnealingLR` 在 `epoch < 0` 下会走公式，`min_lr + (base - min_lr)` 在部分
参数上比 `base` 差 1 ulp。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.368 | `optim/scheduler_epoch_zero_sprint213_wbtest.mbt`：两组实测 1-ulp 对（一偏大、一偏小）断言 `lr(0)` 逐位等于 `base`，负 epoch 同口径，另加「过了 0 必须真的衰减」防止「永远返回 base」冒充通过。`ExponentialLR` 同一变异是等价变异体（`pow(g, 0) == 1.0`），文件头写明不指望它被杀。定向破坏后红且打出 `0.11990451093250681 != 0.1199045109325068`；`MS 0.75 → 0.875`。库代码零改动。 |

### 这一版的判断

等价变异体也要写下来：判「等价」和判「漏测」用的是同一份证据（公式在边界上的取值），
但结论相反，不写清下一次还会有人重新怀疑第 85 行。区分它们的成本很低——`pow(x, 0)` 是
IEEE 754 规定值，而 `min_lr + (base - min_lr)` 没有这种保证。

## Phase 21：判据落在闭区间的下界上（0.1.369）

Phase 20 之后变异测试开始扫 `nn/`。`nn/dropout.mbt` 的 key 选择是
`if seed >= 0 { seed } else { -1 - fresh_id() }`，把 `>=` 改成 `>` 后整套 191 条
nn 用例仍绿：三条既有的种子用例分别用 `seed=3` / `4` / `9`，下界 `0` 一次都没被构造过。
一个「闭区间」写在注释里、写在文档里，却没有任何用例站在那个端点上。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.369 | `nn/dropout_seed_zero_sprint215_wbtest.mbt`：`seed=0` 两次构造必须逐位复现（64 元素 / `p=0.5`，偶然相同的概率 2^-64），并断言遮罩非全空；再加「`seed=0` 与无种子十次里至少九次不同」，防止 `0` 被当成「没给种子」。定向破坏后红并打出「seed=0 没有复现」，还原 `SHA256` 一致；`MS 0.6 → 0.8`，第 56 行判等价变异体。库代码零改动。 |

### 这一版的判断

下界比中间值更容易漏：`seed=3` 能证明「显式种子会复现」，`seed=0` 才能证明
「`0` 也算显式种子」。同一份证据在两端得出相反结论的事，前面已经发生过一次
（`optim/scheduler` 的第 0 个 epoch 差 1 ulp）。判据要落在端点上，因为实现的分支
正是按端点切的。

## Phase 22：门序是一条契约，而它没有数值判据（0.1.370）

Phase 21 之后继续扫 `nn/`。`LSTMCell` 把 `i / f / g / o` 四个门摞进同一个
`4 * hidden` 的投影，切片靠 `2 * hidden` 与 `3 * hidden`。把这两处换成整数除
（`2 / hidden`），首跑 `MS 0.5`——既有的 LSTM 用例只断言形状、`c` 会动、`h'`
的 tanh 上界、四个参数都拿到梯度；四条一起通过时，门可能已经摆错了位置。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.370 | `nn/lstm_gate_layout_sprint216_wbtest.mbt`：不做 golden 输出，而是把权重清零后只在一行上放 `100`（g 门常数）与 `200`（单门探针），用 `sigmoid(200) == 1.0`、`tanh(100) == 1.0` 让四个分支的 `(c', h')` 两两可分（`prev_c = 2`）；第二条用例把同样的探针放到 `h_proj` 与 `prev_h = 1` 上，因为第一版里 `gh` 的切片（104、110）仍存活。四处定向破坏逐个变红，`MS 0.5 → 0.75 → 1.0`。库代码零改动。 |

### 这一版的判断

「有断言」不等于「判据盯住了这一行」。第一版用例只走输入通路，`MS` 只走到 0.75：
同一个错误在另一条通路上原样存在，而 0.75 看起来已经「大部分被杀」。补第二条通路
不是加覆盖率——是被杀的数字里指出「还有 2/8 没被任何断言看见」。

## Phase 23：判据藏在「没人传过的那个参数」后面（0.1.371）

Phase 22 之后继续扫 `nn/`。`Conv2d::new` 算 `fan_in` 与 `fan_out` 递给初始化策略；
把 `fan_out` 换成整数除，全套用例仍绿。原因是默认初始化 `Init::default()` 的界是
`1/√fan_in`——`fan_out` 只在 `xavier_uniform` / `xavier_normal` 的
`√(6/(fan_in+fan_out))` 里出场，而 **Conv2d 的用例从来没有传过 `init~`**。
同批扫过的 `nn/transformer.mbt`（2 个有效变异）与 `nn/attention.mbt`（6 个）都是 `MS 1.0`。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.371 | `nn/conv_fans_sprint217_wbtest.mbt`：不做分布统计（`max/min` 只是逼近边界，会抖），而是同种子、同形状下把「层传进初始化的两个数」钉死——一条 `Init::xavier_uniform()` 建层，另一条 `tensor(..., fan_in=in*k*k, fan_out=out*k*k)` 显式构造，两份权重逐位相同；再加 `fan_out=0` 的非零对照。`fan_in` / `fan_out` 两处定向破坏都变红，`MS 0.5 → 1.0`（该文件只有 2 个有效变异，`smallSample`）。库代码零改动。 |

### 这一版的判断

「参数有人传才算被测」是个陷阱：`init~` 是公开参数，写了默认值之后就没人在用例里传过，
于是它后面那条路径上的判据等于不存在。补用例时要挑**能穿过那个默认值**的输入，
而不是把默认路径再跑一遍——默认路径已经被 191 条用例跑过很多次了。

## Phase 24：区间的两端也是契约（0.1.372）

Phase 23 之后把扫描面从 `nn/` 推到 `ops/`，并且把采样上限从 8 提到 40 把候选看全。
`ops/einsum.mbt` 33 个候选里只剩第 74 行存活：`einsum_is_label` 的两段字母区间
（`'A'..'Z'`、`'a'..'z'`）四个端点从未被任何 spec 用过，于是把任一端改成严格不等都
不会变红。合法 spec 因为用了 `'A'`/`'Z'`/`'a'`/`'z'` 被判「不是 ASCII 字母」，而
这四个字符正是「按字母表给维度起名」最自然的头尾。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.372 | `ops/einsum_label_boundary_sprint219_wbtest.mbt`：两侧都钉——四角必须可用（`"AZ,Zq->Aq"` / `"za,aq->zq"` / 大小写混用，都与 `"ij,jk->ik"` 逐元素相等），四个邻居必须仍被拒（`@` 64、`[` 91、`` ` `` 96、`{` 123，消息点名具体字符）。只钉一侧会分别让区间悄悄变宽 / 变窄。五处定向破坏（四端各改严格不等 + 起点放宽）逐个变红，`MS 0.97 → 1.0`（33 个候选全部采样）。库代码零改动，`ops` 259 → 261，全仓 1377/1377。 |

### 这一版的判断

「区间内部的输入都测了」不等于「区间被钉住了」：判据的强度取决于**端点**是否被走过，
而端点恰好是最不常用的输入。补这类用例必须两侧同时钉，否则只有一半的错法会变红——
一个只会拒得太多的闸门和一个什么样的字符都放行的闸门，都能在同一套「正常输入全绿」
的用例下并存。

## Phase 25：索引守卫的上界要按「恰好越界」去试（0.1.373）

Phase 24 之后把「端点」这条思路推到索引域。`scatter_add` 的守卫是
`idx < 0 || idx >= last`，既有拒绝用例传 `5` 而 `last = 3`——证明「有东西被拒」，
不证明边界就在 `last`。把 `>=` 改成 `>` 全套仍绿，而 `idx == last` 恰好是最危险的
输入：写入落到 `row * last + last`，也就是**下一行的第一个元素**——形状全对、不抛
异常、一行更新悄悄进了另一行。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.373 | `ops/scatter_index_bounds_sprint220_wbtest.mbt`：三侧都钉——`idx == last` 被拒且消息点名索引与 `[0, last)`；`idx == -1` 被拒且拒绝后两个输入逐元素未变；`idx == last - 1` 合法并落在每行最后一列（`[2,3]` 全指列 2 → `[0,0,6, 0,0,15]`，同时钉住 `row * last + idx` 的行内步长）。三处定向破坏全红（放宽那处直接把测试进程带崩，`rc=4294967295`），`MS 0.875 → 1.0`。库代码零改动，`ops` 261 → 263，全仓 1379/1379。 |

### 这一版的判断

「远远越界被拒」是最弱的越界判据：它和「恰好越界被拒」差着一次比较，而这一次比较
正好决定越界写是崩溃还是**静默串行**。守卫类代码要按四个点试——`-1`、`0`、
`last - 1`、`last`——少一个点，就少挡住一种错法。

## Phase 26：判据的沉默多半来自「输入挑得太好」（0.1.374）

Phase 24/25 一直在 ops 层找边界。这一版换层：`ir/shape_infer.mbt` 是 shape 契约唯一的
静态判据（565 行里 93 行含比较），却从没进过变异扫描。68 个候选里 4 个存活，四个的
共同点不是「守卫写错了」，而是**既有用例把输入挑得太好**：方形操作数让 stack 的轴插入
位置不可见、只加宽被 gather 的那根轴让 `k != d` 这个过滤条件不可见、输出装得进 cap 让
连乘变成除法也不可见、越界轴一律用 `7` 这种远值让 `d == rank` 这个边界不可见。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.374 | `ir/shape_infer_gaps_sprint221_wbtest.mbt` 四条：stack 用非方形操作数断三个插入位置；gather 两侧都断（合法侧 + 拒绝侧，因为变异是把守卫**反向**，只断一侧漏一半）；conv2d 用 `2*2*32768*32768 = 2^32` 只让连乘能看见；`dim == rank` 按名字被拒、负端 `-rank` 合法。四处定向破坏各点名一条新用例，其中 `d >= rank → >` 是 **PanicError**（守卫放到 `>` 就是越界读）。库代码零改动，`ir` 205 → 209，全仓 1379 → 1383。 |

### 这一版的判断

变异存活要分三类看：**等价变异**（改法不改变可观察行为，别记成待办）、**不可达变异**
（`ir/shape_infer.mbt:533` 那种索引安全边界，公开 API 构造不出非法图——不补后门用例，
写清为什么不可达）、**判据缺口**（本版这四条）。只有第三类值得写用例；前两类写进证据，
免得下一轮把同一个 survivor 再「发现」一次。另一个构造坑：想测的守卫如果被更早一道门
（`add_node` 的 numel 检查）挡在前面，测试会红在错误的判据上——声明一个装得下的假形状、
直接调 `infer_shapes`，才能测到连乘那一层。

## Phase 27：加减一个 epsilon 的差别，藏在「范数远大于 epsilon」的用例后面（0.1.375）

Phase 26 换了层，这一版换包：`optim/` 整个包从没进过扫描。19 + 20 个候选里 4 个存活，
但**只有 2 个是真缺口**——`scheduler` 的 `epoch <= 0 → <` 是数值等价（`pow(gamma, 0)` 恒为
`1.0`，负数 epoch 的整数除法向零截断也得 0），`sgd` 的 `norm + 1e-6 → -` 则能在
`max_norm < norm < 1e-6` 这片区域把梯度反向放大、在 `norm == 1e-6` 处除以 0。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.375 | `optim/clip_epsilon_sprint222_wbtest.mbt` 三条：判据写在契约层（方向 / 有限 / 不超预算），不钉 `max_norm/(norm+eps)` 算式（等价重构 `norm.max(1e-6)` 应当仍然通过）；只钉零点会漏掉整片「变负」区间。`scheduler` 两条按等价放行并写明 `revisit_if`。定向破坏两处各点名新用例，修后 `optim/sgd.mbt` 20/20 MS 1.0。库代码零改动，`optim` 160 → 163，全仓 1383 → 1386。 |

### 这一版的判断

同一个 survivor 名单里可以同时躺着两种东西：**真缺口**和**数值等价**。区分它们的成本不高
（一个是 IEEE 恒等式 + 整数截断，一个是取值范围），但把等价当缺口补，会换来一条「钉实现分支」
的假判据；把缺口当等价放过，就会留下「裁剪把梯度反向放大」这种与机制目的相反的行为。

## Phase 28：12 个 survivor 只钉住一个坐标（0.1.376）

Phase 26 与 27 各换了一层，这一版换的是**维度**：`ops/conv.mbt` 的 91 个候选里有 12 个存活，
**全部只在一个坐标取 0 时才与正确值重合**——输入通道数、输出通道数、样本数、窗口行、窗口列。
既有 conv 梯度用例是 `[1,1,4,4]` 对 `[1,1,3,3]`，示例是 `1→4` 通道，于是「权重梯度写进相邻
通道」「样本 1 的梯度写进样本 0」「NaN 兜底扫描去看隔壁窗口」这三种错，形状对、元素数对、
不报错。

另一个可复用的判据是**抽样比例**：同一份文件，采 20/91 报 MS 0.85 与 3 个 survivor，
全采 91 个是 12 个与 0.8681。22 % 的抽样不能回答「判据够不够」，只能回答「这 20 个够不够」。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.376 | `ops/conv_channel_bookkeeping_sprint223_wbtest.mbt` 三条：`1x1` 核把通道维度与窗口几何分开，判据是精确整数（`dL/dx[c] = Σ_o w[o][c]`、`dL/dw[o][c] = Σ_pos x[c]`），不钉 `oo * c * kh * kw` 算式；batch 与通道必须**同时**大于 1 才看得见 `in_n` 的乘号；NaN 冷路径要先把窗口挪离原点（`4x4` + 核 2 + stride 2）。修后 87/91、MS 0.956，剩 4 个逐条论证为等价。库代码零改动，`ops` 263 → 266，全仓 1386 → 1389。 |

### 这一版的判断

「形状对、不报错」是最难被发现的缺口形态：变异存活率高的文件不一定是实现错，而是**用例的
输入坐标只有一个取值**。通道、样本、窗口行列是同一件事的五个轴，任何一个轴钉死在 0（或 1），
乘号与除号、加号与减号就在那条路径上同义。补判据的成本也很低：`1x1` 核把窗口几何压掉之后，
期望值全是整数，可以逐元素 `assert_eq` 而不是靠容差。

## Phase 29：一句守卫守两个轴，用例只占一个格子（0.1.377）

四块没进过扫描的判据面一共 80 个候选：`tensor/view.mbt` 35、`ops/reduce.mbt` 16、
`ops/elementwise.mbt` 18、`tensor/create.mbt` 11。后三块一次全 killed（MS 1.0）——
它们早被空集、NaN、上界那几轮磨过。`view.mbt` 剩 1 个：`transpose` 的
`a0 < 0 || a0 >= rank || a1 < 0 || a1 >= rank` 里，既有两条用例分别落在 `a0 < 0`
与 `a1 >= rank`，**`a0 == rank` 是空的**。

这一格的重要程度不在文案：放宽一个字符，`transpose(2, 0)` 就从「报 InvalidArgument」
变成「越界读成 PanicError」，调用方捕不到。判据没错，验的位置不全 —— 与 Phase 28 的
「多通道 / batch」是同一种形状，只是那里的坐标是 `c/o/n`，这里是 `a0/a1`。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.377 | `tensor/view_transpose_axis_boundary_sprint224_wbtest.mbt`：`(2,0)`、`(0,2)`、`(2,2)` 报同一句文案（把两个轴钉在同一份判据上，将来拆成两句守卫只改一句也红），另加 `transpose(-2,-1)` 合法且数据真的交换。修后 `view.mbt` 35/35、MS 1.0。库代码零改动，`tensor` 121 → 122，全仓 1389 → 1390。 |

### 这一版的判断

`||` 链里的每个边界是同一件事的几个坐标，任何一个坐标没有自己的一条用例，那个字就可能被
改成等号、或者被放宽一格而不被发现。可查的写法是：**数 `||` 链里的边界条数，再数用例
把其中几个单独置真**——两者相等，这条守卫才算被验过。

## Phase 30：共用一段布局代码，不等于共用一份验收（0.1.378）

`ops/matmul.mbt` 85 个候选里 3 个 survivor，全部是「四路展开的最后一块退给尾循环」——
数学对象不变、只换累加顺序，按契约等价放行。`ops/activation.mbt` 53 个里 4 个才是真缺口，
分成两句完全不同的话：

1. **`softmax` 验过 `dim=0` 不等于 `log_softmax` 验过。** 两者共用
   `outer = numel/(dim_size*inner)` 与 `base = o*dim_size*inner + i`，但所有
   `log_softmax` 用例都走 `dim=1`（`inner == 1`），于是 `i` 恒为 0。验收要按**函数**数算，
   不能按代码行数算。
2. **容差是按「正常输入下的噪声」定的，缺陷藏在「比噪声大、比容差小」的那一段。**
   `gelu` 的奇次项符号反向只让 `gelu'(1)` 变 0.37 %，而 `gradcheck` 的容差是 5e-2。

附带一条工程事实：仓库只有 f32 系列 dtype（`core.DType` 无 `F64`），所以中心差分
不能取 `h = 1e-5` —— 量化噪声会被除以 `2h` 放大到比缺陷更大（实测 0.17 % vs 缺陷 0.37 %，
两者同量级）。`h = 1e-3` 才把两者分开。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.378 | `ops/activation_axis_and_gelu_sprint225_wbtest.mbt` 两条：`log_softmax(dim=0)` 的 `[2,3]` 三列取**互不相同**的输入差 3/4/8（同差的三列会让「丢掉 i」的错版自我一致）；`gelu` 的 backward 用 `h=1e-3` 的中心差分在 `x=1.0`/`-1.5` 处对齐。修后 `activation` 53/53 MS 1.0，`matmul` 保持 82/85。库代码零改动，`ops` 266 → 268，全仓 1390 → 1392。 |

### 这一版的判断

两个 survivor 组的区别是「谁在替判据挡枪」：`matmul` 那三条挡枪的是**容差与求和顺序的
不可分辨性**（合法），`activation` 这四条挡枪的是**用例挑的轴**与**容差的宽度**（不合法）。
同一个 MS 数字后面可以是完全不同的两种东西，所以每一轮都得把 survivor 逐条读成一句话，
而不是读成一个比例。

## Phase 31：算子进过 gradcheck，不等于它的参数梯度被验过（0.1.379）

`ops/norm.mbt` 41 个候选里 3 个 survivor 全在 `batch_norm`：前向的 `+ beta` 与手写累加器
`gg[ch] += dy*xhat`、`gb[ch] += dy`。三个都指向同一件事——**这份算子的 `beta` 从没非零过，
参数梯度从没被读过**。

拆成两句可查的话：

1. **`row_vjp` 只对输入做差分**（`check_vjp(f, x, cotangent)`）。`y` 对 `gamma`/`beta`
   是仿射的，仿射系数错号只改变 `dL/dgamma`、`dL/dbeta`，不改变 `dL/dx` —— 所以
   「这个算子进了 gradcheck 表」不能推出「它的参数梯度对」。手写参数累加器的算子必须
   另有一条读 `**.grad` 的用例。
2. **`beta` 全 0 的用例不会因为「有值断言」就变强**。`+0` 与 `-0` 同值，前向断言照样过。

两个会让人白写用例的几何事实也记在这里：`xhat` 的和天然为 0（中心化的定义），
所以 `dy` 全 1 时 `sum(dy*xhat)` 恒为 0；`[1,C,1,1]` 单像素时 `xhat` 恒为 0。
两条里任意一条踩中，`gg` 的错号两边完全一样，用例变成同义反复。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.379 | `ops/batch_norm_affine_and_param_grad_sprint226_wbtest.mbt` 两条：前向用 `gamma=[2,-0.5]`、`beta=[0.5,1.25]` 对手算值；参数梯度用**非均匀** cotangent `[1,-2,0.5|3,0.25,-1]` 断言 `gamma.grad`/`beta.grad`。`loss.mbt` 33/33 一次 1.0（记录）。修后 `norm.mbt` 41/41。库代码零改动，`ops` 268 → 270，全仓 1392 → 1394。 |

### 这一版的判断

前三轮（S223 conv 的通道、S224 transpose 的轴、S225 log_softmax 的轴与 gelu 的容差）都在
「用例挑的坐标不全」上；这一轮换成了**「用例挑的张量不全」**：同一个算子，输入被验过，
参数没有。判据的覆盖面有两个维度，坐标和输入；漏一个都算漏。

## Phase 32：同一个公式写两遍，一份用例只杀得掉一份（0.1.380）

`topk` 里「这一行从哪里开始」的五行坐标反解在前向与反向各写了一遍。变异把 `size == 0`
改成 `size != 0`（等于除法永远除 1、`rest` 不递减）之后，**两处同时存活** —— 因为它俩
在 rank 2 上都不生效：只剩一次除法，而 `o < shape[0]` 恒成立，`rest / size` 永远是 0。
仓库里唯一的多行用例正好是 rank 2（`[2,3]` 转置成 `[3,2]`）。

一句话版本：**重复的实现需要同一个形状同时走到两份**，rank 2 走不到，rank 3 走得到。

同批扫的另外三块：`pool.mbt` 26 个里 1 个 survivor 是等价（`s == 0` 不可达，
`stride == 0` 时 `s = kernel > 0`，与 `conv.mbt:226` 同一个约定的两处）；`gather.mbt` 9/9、
`bce.mbt` 14/14 一次 1.0。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.380 | `ops/topk_rank3_line_base_sprint227_wbtest.mbt` 两条：`[2,3,3]` 六条线、argmax 位置互不相同（排除「都取最后一个」的错版），前向钉 6 个值 + `largest=false` 的 12 个值，反向钉六条线各自的槽位 `1,5,6,10,12,16`。`:65` 破坏让两条同时红、`:129` 只让梯度那条红（两份反解各管一段）。修后 `topk` 30/30。库代码零改动，`ops` 270 → 272，全仓 1394 → 1396。 |

### 这一版的判断

S223–S226 四轮缺的都是「坐标挑得不全」（通道数、轴、张量），这一轮的形状不同：
**实现自己重复了**。重复让变异体有了两个落点，而用例只有一个形状 —— 于是两边都活着。
判据写法的补充：看到逐字重复的坐标反解，先找「让它俩同时被走到」的形状，再谈覆盖。

## Phase 33：让被测符号消失的输入，是同一形状的第三例（0.1.381）

`l2_distance` 的 `self[i] - other[i]` 改成 `+` 之后，全仓库唯一的值断言照样过 ——
因为它拿零向量当一边（`0-3` 与 `0+3` 平方后一样）。这是同一形状的第三例：

| 版本 | 被消掉的项 | 为什么消失 |
|---|---|---|
| 0.1.378 | `log_softmax` 的 `+ i` | 所有用例走 `dim=1`，`inner==1`，`i` 恒 0 |
| 0.1.379 | `batch_norm` 的 `+ beta` | 每一份用例的 `beta` 都是 `[0, 0]` |
| 0.1.381 | `l2_distance` 的 `-` | 唯一的值断言一边是零向量 |

一句可执行的检查：**读变异体落在哪个算符上，再看用例里让这个算符「退化成无操作」的
那个取值是不是唯一的取值**。是，就说明这条判据只是碰巧过。

同批的 `bmm` / `attention` / `scatter` 三个小核 4/4、7/7、8/8 一次全杀，写进记录而不是
写成结论：它们的实现是「切 batch 复用 `matmul`/`softmax`」与「窗口累加」，变异射程内的
算符本来就少，1.0 的分母只有 4、7、8。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.381 | `tensor/l2_distance_nonzero_sprint228_wbtest.mbt` 一条四断言：两边非零（`sqrt(20)`）、对称、自身距离 0、单坐标差 1。修后 `tensor/tensor.mbt` 16/16。库代码零改动，`tensor` 122 → 123，全仓 1396 → 1397。 |

### 这一版的判断

前三例都在「零」上：`i = 0`、`beta = 0`、`a = 0`。零是加法的单位元，也是「符号消失」的
最省事写法，而写用例的人天然喜欢零（好算、好对）。判据里出现零向量 / 零参数 / 零下标时，
先问一句：**这个零是不是正好把这个算符抹掉了？**

## Phase 34：不是抹掉符号，是端点从未被构造（0.1.382）

`optim/adam.mbt:36`（Adam）与 `:74`（AdamW）是同一句守卫，守半开区间 `[0, 1)`：

```text
if !(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0) { ... }
```

把两处的 `beta1 >= 0.0` 改成 `> 0.0`（同句 `beta2` 一起），**两个 survivor 同时存活**。
既有用例 `optim/ctor_guard_wbtest.mbt:61` 只压了区间的上端（`beta1 = 1.0`、`beta2 = 1.5`
必须被拒）与 `lr` 两个方向；全部用例里 `beta = 0` 一次都没出现，而 `beta1 = 0` 正是
「完全不要动量」这个合法端点。守卫把端点拒掉，用例全绿。

与 Phase 33 的三例形状不同，值得单独成节：

| 形状 | 例子 | 变异体为什么活 |
|---|---|---|
| 零把符号抹掉 | `log_softmax + i`、`batch_norm + beta`、`l2_distance -` | 零是加法单位元，被测算符退化成无操作 |
| **端点从未被构造** | `adam beta1 >= 0.0` | 区间与文案都对、拒绝路径也验过，**应当接受的那一端没有用例站上去** |

一句可执行的检查：**守卫是半开区间时，两个端点都要有一条用例，而不是只压「坏值被拒」**。
「拒绝得对」与「接受得对」是两条判据；只写前者，收紧方向（`>=` → `>`）与放宽方向
（`>=` → `>` 的反面）里总有一个方向是无人看守的。

同批两块小面写成记录而不是结论：`ir/serialize.mbt` 只有 2 个候选（正文几乎全是字符串
拼接与错误文案，变异射程内没有算符落点），`optim/plateau.mbt` 8/8。分母小的 1.0 不是
「这块很干净」的证明。

`tensor/format.mbt:174` 的 `<=` → `<` 判为**等价**：容差 `1e-3·(1+|stored|)` 非二进制小数，
`stored` 与 `computed` 都是 f32 定量后的二进制数，二者永不可能精确相等，`<` 与 `<=` 在
所有可达输入上同值。`revisit_if`：容差若改成 `2^-10` 这类二进制常量，边界立刻可达。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.382 | `optim/adam_zero_beta_sprint229_wbtest.mbt` 两条：`beta1 = beta2 = 0`、`eps = 0.5` 时手算一步 `0.05`、两步同量（同时钉住 `1 - beta^t`），AdamW 同值 + `beta1 = -0.1` 仍被拒。修后 `optim/adam.mbt` 16/16、MS 1.0。库代码零改动，`optim` 163 → 165，全仓 1397 → 1399。 |

## Phase 35：边界不是「越界」，是那一格（0.1.383）

`ir/graph.mbt` 三条上界守卫（`:51` `node()`、`:80` `add_node` 的输入、`:112` `set_outputs`）
的 `>=` 改成 `>` 后同时存活。既有用例喂的是输出 `99`、输入 `9`、`node(0)` ——
**远远越界**与**负号**都试过了，唯独 `idx == limit` 这一格没有。

这是 Phase 34 那条结论的推广，而通用形式更刺眼：

| 判据 | 实际压到的东西 | 漏掉的那一格 |
|---|---|---|
| 「非法 id 被拒」 | `99`、`9`（远远越界） | `limit`（一格之外）与 `limit - 1`（最后一格合法） |
| 「非法 beta 被拒」 | `1.0`、`1.5`（远远越界） | `0`（合法端点） |

两句可执行的检查：

1. **写「被拒」的用例时，取 `limit` 本身，不要取 `99`。** 越界值越离谱，越只能证明
   「某个地方会拒绝」，证明不了「这一格属于哪一侧」。
2. **同一条守卫的两个相邻格里，至少各站一条用例。** 只有拒绝面时，把守卫放宽
   （`>=` → `>`）与收紧（`>=` → `> limit`）里总有一个方向无人看守。

同批两块判**等价**并写清理由（不是「没测出来」）：`tensor/autograd.mbt:166` 的
`while i >= 0 → i > 0`（后序首元素无父节点，带 `grad_fn` 的节点必有父节点，跳过下标 0 恒为无操作）、
`ir/planner.mbt:148` 的 `prior >= 1.0e30 → >`（哨兵路径永远进不了严格的 `<` 比较）。
两条都带 `revisit_if`：前者在出现「零输入的 grad_fn」算子时失效，后者在把哨兵换成
非哨兵的大数时失效。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.383 | `ir/graph_boundary_sprint230_wbtest.mbt` 三条，每条钉守卫两侧（`limit` 被拒 + `limit - 1` 被接受）。定向破坏三点名 `sprint230:48`（PanicError）/`:60`/`:75`，修后 `ir/graph.mbt` 10 个有效候选 10 killed、MS 1.0。库代码零改动，`ir` 209 → 212，全仓 1399 → 1402。 |

## Phase 36：跨后端一致 ≠ 跨版本可复现（0.1.384）

`train/batching.mbt:17` 的 LCG 步进 `+` → `-` 后全套 1402 条全绿。三类既有断言逐条看过去，
每一类都成立、每一类都抓不到它：

| 断言 | 覆盖到的性质 | 漏掉的性质 |
|---|---|---|
| 同种子两次调用相同 | 确定性 | 哪个确定性 |
| 结果是 `0 .. n-1` 的排列 | 正确性（同构） | 具体排列 |
| native / wasm / js 同值 | **同一份代码**的跨后端一致 | **跨版本**一致 |

第三行是最容易误读的一格：`examples/parity.mbt` 与 `train/regress_parity_wbtest.mbt` 比的是
「同一棵树编译到两个后端」的结果，它对「改了常数之后旧报告还能不能复现」没有任何发言权。
而模块文档承诺的正是后者（「报告过的一次训练跑不出来」指的是已经发出去的版本）。

判据写法：**凡是「可复现」的承诺，至少要有一条钉住取值本身的用例**（golden vector），
否则「确定性」这一类断言可以被任何另一个确定性实现满足。golden 值的来源要写清：
本轮按 Fisher-Yates 独立算参考值（`j = state % (i+1)`、`state` 按 `mod 2^31`），
与实现对齐的是算法而不是当时的输出。

顺带的一次破坏值得记：`:47` 的 `state % (i + 1)` → `% (i)` 不在 survivor 表里，
杀它的正是同一条 golden —— 它改变分布但不破坏「是排列」，性质类断言对它无效。
这说明本轮钉的是**取值**，不是**性质**。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.384 | `train/shuffle_golden_sprint231_wbtest.mbt` 三条：三个具体排列（`(10,42)`/`(16,2026)`/`(3,7)`）、`seed=0` 回退 12345 与负种子取正、`epoch_batches` 逐批同排列 + `drop_last` 只裁尾。破坏 `:17`/`:47` 各 3 红并点名，修后 `train/batching.mbt` 10/10。库代码零改动，`train` 261 → 264，全仓 1402 → 1405。 |

## Phase 37：越界被读成邻居，与「同句不同入口」（0.1.385）

S230 那条「边界不是越界，是那一格」在这一轮又出现四次，但多出两个新的子形状：

**子形状一：越界不崩，读到邻居。** `train/confusion.mbt:30` 的 `predicted >= classes`
被绕过后，`truth*classes + predicted` 在 `truth = 0` 上恰好等于 `classes` —— 也就是第 1 行第 0 列。
它返回一个**合法的、别处的**计数。同一个函数里 `:27`（行越界）表现为越界取址崩，
`:30`（列越界）表现为读错邻居：**只写「会崩」的用例只能盖住前者**。判据要能说清
「这条越界之后应当发生什么」，而「不崩」不是一种应当。

**子形状二：同句不同入口，一处有判据一处没有。** `validate.mbt:139` 的
`every <= 1` 与 `accum_validated.mbt:38` 是同一句守卫，后者有判据
（`accum_validated_guard_sprint45:74`），前者没有 —— 于是 `every < 1` 这个变异体在
`fit_validated` 上活了。覆盖率看不见它，因为被覆盖的是另一份代码。

检查清单（本轮新增两条）：

1. **守卫被绕过之后是崩、是错值、还是读邻居？** 三种都要一条用例；「会崩」最容易被写、
   也最容易漏掉另外两种。
2. **同一句守卫出现在几个入口？** 每个入口各一条用例，别拿一个入口的判据去代表另一个。

同批写进记录的还有一个分母：`train/training_state.mbt` 12.6 KB 只有 2 个候选 ——
文件大小不是判据数量的代理，它的正文是文档字段键名与文案拼装，射程内没有算符。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.385 | `train/boundary_sprint232_wbtest.mbt` 三条：`count` 两轴边界（先压最后一格合法值）、`confusion_matrix` 目标类 `== classes` + `3`、`fit_validated` 的 `every=1`/`every=0` 必须给参数诊断文案。破坏四条（两条 PanicError、两条断言红）全点名，修后 `confusion` 28/28、`validate` 7/7。库代码零改动，`train` 264 → 267，全仓 1405 → 1408。另记一次返工：`moon test` 绿但 `moon check --deny-warn` 报未使用变量 —— 两者是不同的门。 |

## Phase 38：参数诊断的「层」也是判据（0.1.386）

这一轮的三处缺口里两处不是算错，而是**把拒绝交给了下一层**：拒绝发生了，参数指错了层。
判据要问的不是「有没有报错」，而是「报错说的是我传的那个参数吗」。

**子形状一：一句话只出现在源码里，就是这个入口的空白。** `evaluate` 的三句文案
（`:54` rank、`:60` 目标数、`:65` `batch_size`）在 `git grep` 里唯一的匹配就是它们自己 ——
没有任何用例比过。`batch_size = 0` 被 `:65` 放过之后，`epoch_batches` 用
`"epoch_batches: batch_size must be positive"` 拒掉了它。**拒绝的位置也是对外行为的一部分**：
调用者拿到的是「你的 `evaluate` 参数错了」还是「`epoch_batches` 的参数错了」，决定他去看哪一层。

**子形状二：纯语义翻转不经过任何文案。** `regress_validated.mbt:187` 的 `i % every == 0` 改成 `!=`
把训练集与验证集互换。既不崩、也不改措辞，只是两条曲线的含义对调；既有用例问的是「曲线下降、
best 恢复、早停触发」，互换后依然成立。照住它的观测面是 **`epochs = 0`**：一步都不走时，
收尾的两条 MSE 退化成「按哪个 split 量的」，于是 split 方向第一次成为可断言的对象。
「不训练的调用」本身就是一个观测面，不只是「省时间的写法」。

**子形状三：只换符号的存活，多半是「看不到表达式本身」。** `seed = base + index` 改成
`base - index` 只换每个 epoch 的洗牌种子；下游可见的只有损失曲线，而曲线对种子只是一阶敏感，
既有断言又只问方向。要钉它必须有「前一个 epoch 不动权重」的对照，本轮两条最便宜的路都被封死
（`SGD::new(params, 0.0)` 与空参数表都被构造器拒绝），于是记 `insufficient-observation`
而不是伪造一条过不了的用例 —— **判不了就写判不了，并且写清重开条件**。

检查清单（本轮新增三条）：

1. **这条拒绝是在哪一层发生的？** 同一条参数在两处守卫、两层文案时，比对字符串只能证明
   「有一层接住了」，不能证明「上层有判据」。
2. **这个符号翻转，下游有什么东西一定跟着变？** 如果只有曲线形状，那不是判据；要找
   「退化到只剩它」的调用（如 `epochs = 0`）。
3. **判不了的时候，重开条件是什么？** 写清需要什么构造（零梯度批次 / 跨 target golden 向量），
   别把 `insufficient-observation` 写成 `equivalent`。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.386 | `train/evaluate_guards_sprint233_wbtest.mbt` 三条（rank=1、目标数、`batch_size=0/-4`，各带正面对照）+ `train/regress_split_and_seed_sprint233_wbtest.mbt` 两条（`epochs=0` 的 split 方向探针、`every=1/0` 文案）。破坏五条全点名，修后 `evaluate` 7/7、`regress_validated` 6/7。判等价一处（`accum_validated.mbt:52` 与 `accum.mbt:170` 同文案）、判不了一处（`seed = base + index`，issue 保持 open）。库代码零改动，`train` 267 → 272，全仓 1408 → 1413。 |

## Phase 39：边界不一定是「一格」（0.1.387）

S230–S232 把「边界不是越界，是那一格」钉了三轮，那些边界都是**索引**：能靠构造
`limit` 本身钉住，`PanicError` 或「读到邻居」会替我们把话说清。这一轮的边界不是索引，
是 `core/tolerance.mbt:81` 的**容差预算**：

```text
diff <= atol + rtol * |expected|
```

它是一条闭区间承诺，而它的「那一格」不是数组里的一格，是实数平面上的一整条等值线 ——
`diff` 恰好等于预算的所有点。构造它不需要新 API，只需要**选数**：`rtol=1, atol=0`、
`expected=1, actual=2` 的漂移恰好是 1.0，两个数都在二进制里精确。

**症状是「两头都有用例、中间那一格没有」。** `±inf` 与 `NaN` 覆盖了极端（S65 专门做过），
`1e-9` 覆盖了日常；`diff == 预算` 落在两者中间，于是 `<= → <` 活着。这不是谁的疏漏，
是「正常输入下噪声很大、极端输入下噪声为零」这两种用例天然都会绕开中间。

**闭区间的断言天生只写真的那一侧。** `allows(1.0, 2.0) == true` 可以被「永远返回 true」满足，
所以每条都得再压一格「越界必须是假」，并且再压一条「预算按 `expected` 算、不按 `actual` 算」
（`expected = 0` 时 `rtol` 再大也只剩 `atol`）。

检查清单（本轮新增两条）：

1. **这个边界是索引还是等值线？** 索引边界要构造 `limit` 本身；等值线边界要**选数**让量恰好相等，
   并且选二进制精确可表示的那组，别用容差去测容差。
2. **闭区间的断言反面写了吗？** 每个 `<=` 的用例都要配一条「刚好越界」和一条「预算怎么算的」。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.387 | `core/tolerance_boundary_sprint234_wbtest.mbt` 三条：预算等值点（两侧 + 负号 + 第二格）、越界一格、只走 `atol`、两项相加、预算按 `expected` 算、先决判断未受影响。破坏 `:81` 两红并点名（`:24`/`:40`），修后 9/9。`ops/exp_kernel.mbt` 零候选判 `insufficient-data`。库代码零改动，`core` 42 → 45，全仓 1413 → 1416。 |

## Phase 40：断言没落到数值上，也是一种「符号消失」（0.1.388）

前几轮的「让被测符号消失」都是**输入**造成的：`i = 0` 让 `+ i` 恒等，`beta = 0` 让仿射退化，
`a = 0` 让 `l2_distance` 的正负无关。这一轮不同 —— 输入没有任何问题，
是**断言本身没落到数值上**。

`nn/rnn.mbt` 的 GRU 前向把三个门排成 `[z | r | n]` 三段，候选门的切片起点是 `2 * hidden`。
改成 `2 / hidden`（`hidden = 4` 时从 `8` 变成 `0`）之后测试仍然全绿，因为既有用例问的是
形状、输出「动过没有」、`state=None` 与全零等价、四个参数都有梯度、`name()` 字符串。
这五条合起来仍然可以**完全不知道前向算的是什么**：

- 形状对 —— 任何保形状的改动都满足；
- 「动过」—— 任何非恒等改动都满足；
- 零状态等价 —— `None` 与全零走同一条分支，与门切片无关；
- 有梯度 —— 任何可导的改动都满足。

判据要能回答的是「它算的是这个式子吗」。于是判据写成**参考实现**：从 `parameters()`
取四个张量，按文档公式手写一遍，逐元素比。这比 golden 数值更稳 ——
golden 对的是「历史输出」，四个 target 的浮点末位不敢保证一致；参考实现对的是「定义」，
跨后端稳定，而且任何挪位立刻失配。第二条用例再把「三段是三条不同的切片」单独钉一次，
免得第一条只在「整体不离谱」的层面上成立。

同批还重写了一条旧结论：`ops/conv.mbt` 的四个 survivor 早前只记「不可达」三个字。
**结论不是论证**：同一批 survivor 隔几轮会再浮上来，每次都要能一眼看出它为什么等价、
以及什么改动会让它不再等价。这一轮把它们改写成四条可复核的论证，并给出
`revisit_if`（累加器一旦被读数值，其中两条立刻变成真缺陷）。

检查清单（本轮新增两条）：

1. **这条断言读数值了吗？** 形状 / 变了 / 有梯度 / 能等价，四条都不读数值；
   要说明「算的是这个式子」，只能靠参考实现或 golden。
2. **等价要写理由，不要写「不可达」。** 理由要能被别人重算一遍，并带 `revisit_if`。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.388 | `nn/gru_reference_sprint235_wbtest.mbt` 两条：手写参考实现逐元素对（漂移 `1e-6`、失败打印 `worst`）+ 三段切片互不相同。破坏 `:89`/`:90` 各一点名 `:22`，修后 `nn/rnn.mbt` 6/6。`ops/conv.mbt` 四条等价论证重写（不新增用例，`revisit_if` 记入）。`nn/sequential.mbt` 零候选判 `insufficient-data`。库代码零改动，`nn` 194 → 196，全仓 1416 → 1418。 |

## Phase 41：「第一个节点」是同一个格子的第六次出现（0.1.389）

这一轮九个 survivor 落成三族，三族是同一句话的三个面：**边界不是越界，是那一格**。

- `ir/prune.mbt` 六条（`:29` `:31` `:60` `:78` `:104` `:106`）都在问：输出 / 边来源 / 根
  **恰好是第 0 个节点**。既有夹具的输出指向 `add`（id 3），第一个节点永远只是被消费的一方。
- `ir/model.mbt:43` 问 `slot == input_count`；`ir/audit.mbt:45` 问 `id == n_inputs + n_nodes`。
  两条都被改成 `>` 之后存活 —— 与 S230 的 `graph.mbt:51/:80/:112`、S234 的容差预算等值线
  同一个形状。远越界（`99`）与负号（`-1`）都试过，**恰好一格**没有。

`model.mbt:112` 另有一个方向：单输入模型里 `taken = taken + 1` 的加减**没人读**。
`taken` 只被写一次就退出循环 —— 这是「加法单位元」族的反面：不是零让符号恒等，
而是**这个量根本没有第二个读者**。补一条两输入的求和用例之后它立刻死。

两个 survivor 判等价，理由是本轮新写下的结构性恒等式：

> 被保留的第 0 个节点，重映射后的 id 恒等于 `input_count`。

`prune` 按定义顺序升序压实，`remap[0] == input_count`；若第 0 个节点没被保留，
则没有任何保留节点引用它、也没有输出指向它（引用即保留）。两条合起来，
`push(remap[..])` 与 `push(src)` 在 `src == input_count` 时是同一个数。

检查清单（本轮新增两条）：

1. **这个量有几个读者？** 只有一个写者的变量，加减乘除都等价；要杀它得先造第二个读者。
2. **等价要落在不变量上。** 「不可达」是猜测，「升序压实 + 引用即保留」是能被人重算的论证；
   论证的每一步都要能被推翻，所以 `revisit_if` 写「压实不再保序」而不是「以后再说」。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.389 | 三个新文件六条用例：`ir/prune_first_node_sprint236_wbtest.mbt`（输出就是第一个节点 / 尾巴被剪但仍指向它）、`ir/model_inputs_sprint236_wbtest.mbt`（两输入升序取用 / 权重槽 `== input_count` 与 `-1` 各拒一次、`0` 作对照）、`ir/audit_node_boundary_sprint236_wbtest.mbt`（`id == n_inputs + n_nodes` 一条问题 / 最后一个真节点零问题）。九个 survivor：七个杀掉（四次定向破坏 `sha_ok` 全真），`prune:60` `:78` 判等价并写 `revisit_if`。库代码零改动，`ir` 212 → 218，全仓 1418 → 1424。 |

## Phase 42：哨兵与合法值之间只隔一格（0.1.390）

这一轮十五块新面 71 个候选，四个真缺口分成两类，同一句话的两头：

- **字母表的端点**：`einsum_is_label` 的 `>= 65` / `<= 90` / `>= 97` / `<= 122`。
  既有 spec 全是小写中间字母，`'A'` `'Z'` `'a'` `'z'` 一个没出现 —— `>=` 改成 `>` 存活。
  这是「集合的边界由端点定义，而用例只测中间」。
- **哨兵与合法值只隔一格**：`dims` 用 `-1` 表示未绑定，合法维度从 `0` 起步。
  于是 `>= 0` 与 `> 0` 之间隔着**一个合法值**（维度 0），不是隔着越界。
  前几轮记的是「边界不是越界，是那一格」；这一轮补上它的对偶：
  **哨兵贴着合法值域时，那一格是合法的极端值，不是非法的第一个值。**

第三类是断言口径的老问题换了衣服：`sub_layer_seed` 是闭式 `(anchor + offset) % (2^31-1)`，
而既有用例只问「不同 / 可复现 / 非负」——`anchor - offset` 全部满足。
关系对了、式错了，只能靠闭式判据。这一条与 S235 的「断言没落到数值上」是同一族，
但方向相反：S235 是根本没读数值，这一轮是**读了关系、没读式**。

第五个 survivor（`dropout:56` 的 `rand >= p`）判等价，理由写成一个可核的事件：
两式只在 `rand == p` 恰好相等时分叉，而 `p ∈ [0,1)`、流是 chacha8 的 53 位格点、
RNG 不可定位也不可查表 —— 差异只存在于测度为零的事件上。`revisit_if` 写 RNG 可注入
或接受显式 mask。

检查清单（本轮新增两条）：

1. **端点被测到了吗？** 字母表、枚举、区间三种边界的端点是独立坐标，只测中间等于没测。
2. **哨兵贴着谁？** `-1` 与 `0` 相邻时，`>= 0` / `> 0` 差的是一个**合法**输入；
   要杀它得构造那个合法极端值（零维张量、空标签、`min` 端点），不是构造越界。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.390 | 两个新文件三条用例：`ir/einsum_labels_sprint237_wbtest.mbt`（`AZ,ZA->AZ` / `az,za->az` 往返与推断，`a_,_a->a` 对照；`ii,j->j` 配 `[0,0]`、`ij,jj->i` 配 `[2,0]/[0,0]` 两条对角形拒绝，零维合法收缩 `[2,0]x[0,3]->[2,3]` 对照）、`nn/sub_layer_seed_sprint237_wbtest.mbt`（闭式五点 + 区间扫描）。四处定向破坏全 killed 并点名；`dropout:56` 判等价（测度为零）。复扫 `ir/einsum` 23/23、`nn/seed` 3/3、`nn/dropout` 4/5。五面零候选记 `insufficient-data`。库代码零改动，`ir` 218 → 220、`nn` 196 → 197，全仓 1424 → 1427。 |

## Phase 43：折角的对称点，与「这个包没人写过用例」（0.1.391）

十六块面 16 个候选，四个真缺口分成两种全新的形状：

- **对称点上的折角不可判**：`fastmath` 的 `residual >= 0.5` 折进下一个八分圆。这一格
  不是没构造到 —— 既有 `i/400` 密扫里 `t = 0.0625` 精确给出 `residual = 0.5`；
  它活下来是因为八分圆方案的折角是 `sin` 的对称点，折与不折是同一个角的两种展开，
  只差在两个截断多项式各自的 `~1e-12` 尾部，而容差是 `1e-9`。前几轮的等价都落在
  「不可达 / 恒等式 / 测度零」上，这一轮多一种：**可构造、可执行、值相等**。
- **`eps` 的符号被量级掩掉**：`rmsprop` 的 `sqrt(avg) + eps` 改成 `-` 存活，因为既有
  断言都在做「`g` 约掉」的推理（步长与梯度尺度无关、稳定后每步走 `lr`），`eps = 1e-8`
  的符号对它们只是一格抖动。要判它必须**改变量级**：把 `eps` 调到与 `sqrt(avg)` 可比，
  闭式才分得开 `1 - 1/1.5` 与 `-1`。
- **整面零用例**：`sysinfo` 只支持 native，此前一条用例都没有，两个变异全活、
  MS = 0。这是扫描口径里最容易漏的一种：面不为空、候选有两条、但没有任何断言在跑。
  新面入册时应该先问「这包有没有测试目标」，没有就先补一条**输出契约**（`format_bytes`
  的全部输出就是它的契约）。

守则（本轮新增两条）：

1. **折角落在对称点上时，判据是数值精度而不是分支。** 先算「折与不折差多少」，再决定
   这条 survivor 是缺口还是等价；差在截断误差以内就把 `revisit_if` 写成容差。
2. **`eps` 这类量级的守卫，测试必须把量级调到可比。** 只验证「`g` 约掉之后的性质」，
   对分母里的加号与减号是盲的。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.391 | 两个新文件三条用例：`optim/rmsprop_boundary_sprint238_wbtest.mbt`（`alpha = 0` 合法下界 + `alpha = 1` / `-0.1` 被拒；`eps` 加法项闭式，`g = 1` 与 `g = 2` 两组，并显式对照减法版本到 `-1`）、`sysinfo/format_bytes_boundary_sprint238_wbtest.mbt`（1 MiB 等号两侧、倍数、小数、零、负数）。四处定向破坏全 killed 并点名；`fastmath:113` `:142` 判等价（对称点、差在截断误差内）。复扫 `numerics/fastmath` 38/40、`optim/rmsprop` 13/13、`sysinfo` 2/2。两面零候选记 `insufficient-data`。库代码零改动，`optim` 165 → 167、`sysinfo` 0 → 1，全仓 1427 → 1430（native；另三个 target 1429，sysinfo 仅 native）。 |

## Phase 44：没人调用的函数、预算的等号、合成量的观察方式（0.1.392）

十二块面 70 个候选，五处真缺口分成三种形状，第三种是本轮最贵的一条：

- **没人调用的函数**：`format_latency` 在同包用例里一次都没出现，于是它内部三个
  变异全活。这与 S238 的「整包零用例」是同一个病的两种规模：那里是包没有测试目标，
  这里是**文件在包有测试的情况下被漏掉了**。新面入册时要看的是「这一面有没有被执行
  到」，不是「这个包有没有用例」。
- **预算的等号那一侧**：`worst_abs <= atol + rtol`，既有用例全在两侧远处。这一格
  现在用**自校准**构造：先用 `atol = 0` 测量，再把测量值当预算 —— 同一次计算、
  同一组位，等号精确成立。比「猜一个数让差恰好等于预算」可靠得多。
- **合成量的观察方式**：`seed=base + index` 是驱动合成出来喂给下一层的量，没有任何
  断言读它的去向（S233 因此判 `insufficient-observation`）。本轮改的不是判据强度而是
  **观察点**：把驱动拆开手动重跑一遍，用输出层的 loss 等式把这个合成量钉住。
  一条此前「观察不到」的 survivor，可以在不引入新接口的前提下变得可观察。

守则（本轮新增两条）：

1. **「有测试的包」不等于「有测试的文件」。** 扫面之前先确认这一面的符号被调用过；
   调用计数为零时，任何变异都会活。
2. **观察不到的量，先找观察点，再判 `insufficient-observation`。** 拆开驱动重跑、
   用输出等式对齐，是比注入探针更便宜的观察方式；真找不到时再记 `insufficient`。

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.392 | 三个新文件四条用例：`cmd/bench/metrics_format_sprint239_wbtest.mbt`（两条分支的量级与位数、1 ms 等值点见证、0）、`gradcheck/tolerance_endpoint_sprint239_wbtest.mbt`（`check` 自校准等号 + 预算减半对照；`compare_gradients` 绝对与相对两支）、`train/fit_plateau_seed_sprint239_wbtest.mbt`（驱动 vs 手动三轮逐轮 loss 相等 + 末态参数零差）。五处定向破坏全 killed 并点名；`cmd/bench/metrics:108` `:111` `:120` 判等价。复扫 `cmd/bench/metrics` 16/19、`gradcheck` 8/8 valid 与 6/6、`fit_plateau_accum` 2/2。`optim/schedule_trait` 零候选记 `insufficient-data`。库代码零改动，全仓 1430 → 1434（native；另三个 target 1433）。 |

## Phase 45：两份逐字重复的 DFS，与「两个函数必须给出同一个答案」（0.1.393）

`ir/prune.mbt` 里 `prune` 与 `dead_node_count` 是两份逐字重复的可达性遍历（28 行，只差后者多数了一个
`live`）。S236 的扫描里六个 survivor 全部成对出现，根子就是这条重复：**改一处必须双写**。本轮做两件事：
把遍历抽成一份，并把两个函数钉在同一条等式上。

- 库侧：抽出私有 `Graph::live_nodes` —— 根标记 + 栈遍历只有一份；`prune` 拿它做重编号，
  `dead_node_count` 拿它数 `true`。语义逐字不变，库包行数 7403 → 7389。
- 判据侧：新增 `ir/prune_dead_count_agrees_sprint240_wbtest.mbt`（2 条），断言
  `dead_node_count() == size() - prune().size()`、修剪后 `dead_node_count() == 0`、二次修剪 size 不变。
  六种形状：空图、未设 outputs（末节点是输出）、outputs 只点名输入（全死）、重复 outputs、菱形全活、
  菱形只留一臂。
- 为什么等式本身就是增量：两份实现没有交叉判据。只改一处（或只在一处加守卫）时，两个对外函数会在
  同一张图上给出互相矛盾的答案，而既有用例各自只看自己那一半。**「A 与 B 一致」是需要单独一条用例的命题，
  它不属于 A 的用例，也不属于 B 的用例。**
- 退出：`ir` 220 → 222；全仓 1434 → 1436（native）；覆盖率全仓 83.45%（7369/8830）、库包 98.92%（7309/7389）；
  `prune`/`dead_node_count` 旧用例全绿，`ir/prune.mbt` 无未覆盖行。

## Phase 69 — 门禁看不见的地方，就是会漂的地方（0.1.418 / S264，嵌套模块门禁补齐）

0.1.416 把 mtest 外部套件放进嵌套模块 `testing/` 时，文档里记下几条「根目录门禁看不见它」：
`bump_version.mjs` 只改四处、`check_release_ready.mjs` 不核它的版本钉、根目录
`moon fmt --check` 不扫嵌套模块、`check_probe_tests.mjs` 的目录表里没有 `testing`。
当时把 fmt 写成「开发流程里手工执行」。一轮之后这些备注就兑现成一次真实漂移：0.1.417
发布后 `testing/moon.mod` 留在 `walkzzz/torch@0.1.416`，主模块已经是 0.1.417。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 版本钉第五处 | `bump_version.mjs 0.1.418` 的 `changed` 含 `testing/moon.mod`；自检 `allFive` + `testingOk`（torch 钉跟着走、mtest 钉不动） | 完成 |
| 过期钉判红 | 在 0.1.417 树上跑 `check_release_ready.mjs`：`testing/moon.mod 钉的 walkzzz/torch@0.1.416 与 moon.mod 0.1.417 不一致`，rc=1；对齐后 rc=0 | 完成 |
| 缺钉也判红 | `testingPinProblem` 自检缺钉分支报 `缺少 walkzzz/torch@x.y.z 依赖钉` | 完成 |
| 发布包跳过 | 读不到 `testing/moon.mod` 时 `facts.testingPin = { present: false }`，不把「没有嵌套模块」判成「钉错了」 | 完成 |
| 过期钉不被 bump 猜着改 | 钉仍是 0.1.416 时 `bump_version.mjs 0.1.418 --dry-run` 记为 `unmoved`、rc=1，不静默跳过 | 完成 |
| 嵌套模块格式化进 CI | `mtest` 作业在 `testing/` 下单列 `moon fmt --check`（`working-directory: testing`） | 完成 |
| 探针门扫描范围 | `check_probe_tests.mjs` 的 `DIRS` 加 `testing`；实测 481 文件 / 1545 条 `test` / `problems: []` | 完成 |
| 文档同步 | `docs/ci.md`（作业图、判据表、`bump_version` / `check_release_ready` / `check_probe_tests` 三行）、`docs/mtest.md`（版本钉与 fmt 两步） | 完成 |

三条方法论记录：

- **「手工执行」不是约束。** 0.1.416 把 `testing/` 的 fmt 写成「开发流程里手工执行」，
  下一轮就没人执行了；0.1.417 的版本钉也一样——文档里写了「bump 后需同步改」，下一条
  并行线没有读到。能被忘掉的步骤只能搬进脚本或 CI 步骤，写进文档不算完成。
- **漂移的报错要能直接照做。** 消息里同时点名文件（`testing/moon.mod`）、钉的版本
  （`0.1.416`）、期望版本（`0.1.417`）与修复命令（`node scripts/bump_version.mjs x.y.z`），
  读的人不用再去比对两份 `moon.mod`。
- **「没有这个文件」与「钉错了」分开判。** 发布包里不含 `testing/`，把「读不到文件」
  判红会让正常的发布验证挂掉；记 `present:false`，让「跳过」在报告里是看得见的事实。

**退出**：bump 前 quality-only 37/37；`check_probe_tests` 481 文件 / 1545 条用例；本版不动
主模块源码，只动工具（`bump_version` / `check_release_ready` / `check_probe_tests`）、
CI `mtest` 作业、`testing/moon.mod` 版本钉与文档。

## Phase 81 — 单行 `matvec` 同样去掉内层越界检查，修回 PC-1 缩放带（0.1.431 / S276，src）

0.1.430 的 tiled 内层提速让 wasm 上 `128×128` 快了约 3 倍，但 CI Bench 作业的 PC-1
`scaling matmul, 8x flops (wasm)` 拿 `64×64`（`m <= 64`，走逐行 `matvec`）作分母、`128×128`
（tiled）作分子，比值从约 8 掉到 2.77、跌出承诺带 `[4, 12.5]`。本版不放宽基线，而是把
`matvec_into` 八行块与余数循环的读、以及 `out[o_off + j]` 的读改写也改成 `unsafe_get` /
`unsafe_set`（索引由 `p + 8 <= kk`、`p < kk`、`j < n` 与调用方偏移保证），让两条路同步受益。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 修复 0.1.430 的 wasm 缩放带违约 | PC-1 `scaling matmul, 8x flops` wasm：2.77 → 4.64（同会话 A/B），native 10.57；承诺带 [4,12.5] 不改 | 完成 |
| 单行与逐行路去掉越界检查 | wasm `[64,64]` 436.5 → 244.6 µs、`[1,768]@[768,768]` 712.5 → 428.0 µs；native 后者 336.4 → 167.8 µs | 完成 |
| 结果逐位不变 | 新用例 `[1,19]@[19,5]`、`[1,7]@[7,3]` 与手写 `p` 升序和逐位相同；批量 `[2,1,3]@[3,4]` 与多行 `[3,5]@[5,2]` 偏移正确 | 完成 |

方法论记录：**性能门禁的缩放比可能是跨内核的**——`matmul` 小、大形状因 `m <= 64` 路由走不同
内核，只提速其中一条会把复杂度比值拽出承诺带；修法是让两条路都去掉同一类开销，而不是调低下界。
已发布 tag `v0.1.430` 的 Release 已成功（mooncakes build success），tag 不重写，本版向前修。

## Phase 80 — tiled 内核去掉内层越界检查（0.1.430 / S275，src）

0.1.429 / S274 已经把「加高 tile（8×4）」量成没有普适解并发布。本版把 5×4 / 6×4 / 8×4 放进
同一进程交替 A/B 复核（结论同向：加高不留），同时找到同一段循环里真正能拿的收益：
`matmul_kernel_into` 的 4×4 内核每一步 8 次读、每块 16 次写都带越界检查。保留 4×4，把这部分换成
`unsafe_get` / `unsafe_set`，索引由 `i + 4 <= m`、`j + 4 <= n`、`p < k`（以及 `ld >= k`）保证，
数学与累加顺序不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 加高分块复核不留 | 同进程交替测 4×4 / 5×4 / 6×4 / 8×4 与 `p` 展开 2 / 4 倍，相对 4×4 无稳定收益或更慢；与 0.1.429 的 8×4 探针同向 | 完成（否决） |
| 去掉内层越界检查 | 内核级同进程 A/B 3.36–4.84 → 5.22–6.90 GFLOP/s；完整 `matmul` 六形状 1.08–2.21× | 完成 |
| 整块结果逐位不变 | 新用例 `m = 68, k = 5, n = 8`（m > 64 走 tiled），与按 `p` 升序手写的参考和逐位相同 | 完成 |
| 余数与边界不越界 | 新用例 `m = 66, k = 1, n = 6`（余行、余列）容差 `1e-12` | 完成 |
| 反向与批量落在自己的偏移 | 新用例 `[68,5] @ [5,8]` 反向 `dA`/`dB` 对显式求和、`[2,68,5] @ [5,8]` 两批输出不同 | 完成 |

两条方法论记录：

- **无检查访问的证明义务是循环条件。** 没有引入新索引算术，只是把已有的循环条件当不变式写下来，
  并配四条分别覆盖整块、余数、反向与批量的边界用例。
- **口径修正：** 0.1.429 把 4.1–6.6 GFLOP/s 记为「标量核算术上限」，本版证明那是**带越界检查**
  的上限；同一批形状去掉检查后到 5.2–6.9 GFLOP/s，`docs/limits.md` §4 已改写。

## Phase 117 — `sum_dim` / `norm` 的坐标分解退出热点：输出偏移里程表（0.1.468 / S314，src）

0.1.455–0.465 的里程表系列（`gather` / `pad` / `stack` / `nonzero` / `index_select` /
`topk` / `transpose` / `einsum`）之后，归约线上还有两处生产热点对每个输入元素调
`coords_of(flat, shape, strides)`：每个元素分配一个 `rank` 长的坐标数组、每条轴做一次
除法与取模，再按 `keepdim` 与否把坐标乘 `out_strides` 加权求和得到输出槽位 `o`。
Tensor 的 `strides` 恒为 `contiguous_strides(shape)`、`data` 恒连续，所以这串计算等价于
标准行主序的行槽位，可以增量维护：先算 `delta[k] = 0`（归约轴 `k == d`）或
`out_strides[ok]`（其余轴，`keepdim` 时 `ok = k`、否则 `k < d ? k : k - 1`），`coords`
全零起走里程表，逐元素把 `o` 写入 `out_map`，进位 `o += delta[k]`、回绕
`o -= (shape[k] - 1) * delta[k]`。累加顺序仍是升序 `flat`，因此前向与梯度逐位不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `sum_dim` 槽位逐位对拍与梯度 | `[5]`、`[3,4]`、`[2,3,4]`、`[2,3,2,4]`、`[2,2,3,2,2]`、`[1,3,1,4]`、`[3,0,4]`、`[0]`、`[2,0]` 全部合法轴 × `keepdim` 真假：输出与 `coords_of` 旧映射参考逐位相同；非均匀上游权重下 `g[flat] == weights[out_map[flat]]`（`ops/reduce_odometer_sprint314_wbtest.mbt`） | 完成 |
| `norm` 前向与梯度逐位对拍 | 3 组形状 × 4 种数据（一般值 / 含 NaN / 造全零行 / `p = inf` 并列）× 全部轴 × `keepdim` 真假 × `p ∈ {1, 2, 3, inf}`：输出与带权叶子梯度同 `coords_of` 旧映射参考逐位相同（NaN 同槽位两边都是 NaN 计相同）；三重手写循环钉住 `[2,3,4] dim=1` 的行主序槽位与 `keepdim=true` 同槽值 | 完成 |
| 性能 A/B | `cmd/reducebench` 同进程旧 `coords_of` 路由 vs 新实现，native release 连续 3 次 8 组配置每次 `mismatches=0`：`sum_dim` 19.80–33.36×、`norm(p=2)` 14.07–20.46×；`[512,768] dim=1` 的 `sum_dim` 34.73–36.11 → 1.55–1.71 ms、`norm` 33.30–37.61 → 2.23–2.63 ms（`docs/benchmarks.md`） | 完成 |

定向破坏 2 处 2 杀：`delta[k] = out_strides[ok]` 改成 `1`（`sum_dim` 与 `norm` 各一次）→ 各 2 条红，回滚后 `ops` 620/620 绿。
## Phase 116 — 4-D 注意力的掩码按 KV 组共享（0.1.467 / S313，src）

0.1.466 把 4-D 掩码的 batch 轴与 head 轴放开到 `1` 或实际长度，但 GQA（`H_kv < H`）里
head 轴仍只有 `1` 或 `H` 两档：想让每个 KV 组共享一块掩码，`[B, H_kv, T, S]` 还是被
`ShapeMismatch` 拒，调用方得先 `repeat` 出 `H` 份。这一版把 head 轴再放开到 `H_kv`，
映射与 KV 切片一致（查询头 `h` 读 KV 头 `h / (H / H_kv)` 的块）；`H_kv == H` 时这一档就是
`H`、`H_kv == 1` 时就是 `1`，两种配置的接受集合与 0.1.466 逐项相同。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 三段前向逐位对拍 | `[1, H_kv, T, S]` / `[B, H_kv, T, S]` × BOOL / F64 / F32 偏置 × `causal` 真假（`H = 4, H_kv = 2`）：组合路（带梯度）、prefill 融合路（`T > 1`）与 decode 融合路（`T = 1`）与展开后的 `[B, H, T, S]` 掩码逐位相同；`H_kv == H` 的 MHA 对照仍逐头（`ops/attention_mask_kv_group_sprint313_wbtest.mbt`） | 完成 |
| 梯度按组累加 | `[1, H_kv, T, S]` F64 偏置掩码带 `requires_grad`：`mask.grad` 长度 `H_kv · T · S`，每元素等于物化掩码梯度沿 batch 与该组 `H / H_kv` 个查询头求和（差 `< 1e-11`） | 完成 |
| 拒绝文案 | GQA 下 head 轴给 `3`（`H = 4, H_kv = 2`）、batch 给 `3`、`T` 少 1 被 `must be [T, S] or [B or 1, H or H_kv or 1, T, S]` 拒绝；`H_kv == H` 与 `H_kv == 1` 时文案仍只列 `H or 1`（同一句里不再出现重复档） | 完成 |
| 整行屏蔽 | `[1, 2, 3, 4]` BOOL 的 KV 组 1 第 1 行全零：组合路与 prefill 融合路报 `attention mask leaves query row 1 with no key`；decode 形状下组 1 全零报 row 0；放开该行的对照组三条路逐位相同 | 完成 |

实现：新增 `sdpa_4d_mask_head_source(m_heads, h, heads, kv_heads)`（`1 → 0`、`H → h`、
`H_kv → h / (H / H_kv)`），`sdpa_4d_mask_block_offset` 与组合路的 `narrow` 下标都改调它，
decode / prefill 融合路把 `heads, kv_heads` 传进偏移函数；校验 `head_ok` 加入
`m.shape[1] == kv_heads`。0.1.466 的 S312 拒绝用例 `[1, 2, 3, 4]` 在本配置下成为合法 KV 组
掩码，换成 `[1, 3, 3, 4]` 并把四条文案的 head 槽同步为 `4 or 2 or 1`。

定向破坏 4 处 4 杀（组映射退化成查询头号 → 4 条红；改成交错取模 `h % kv_heads` → 3 条红；
校验拿掉 `H_kv` → 4 条红；组合路退回旧的 `i % heads` → 4 条红）。公开签名未变，
`ops` 612→617、全仓 native 1868→1873。`.csiv/evidence/s313-sdpa-kv-mask.md` 记录实现口径、
对拍与破坏记录。

## Phase 115 — 4-D 注意力的掩码沿 batch / head 轴广播（0.1.466 / S312，src）

入站 issue #16（N-G18）的下游硬限制：`scaled_dot_product_attention_4d` 的 `mask` 必须恰好是
`[B, H, T, S]`，传 `[1, 1, 16, 16]` 直接 `ShapeMismatch: ... must be [1, 8, 16, 16]`，而
`reshape` 不能广播扩容——调用方想给一份共享掩码，只能先物化 `H` 份（8× 内存 + 8× 拷贝）。
这一版把 4-D 掩码的 batch 轴与 head 轴都变成可广播：各自取 `1` 或取实际长度，取 `1` 的轴
复用偏移 0。

做法是一条共用规则 `sdpa_4d_mask_block_offset`，按掩码**自身**的 head 轴长度做步长
（`(b_src * shape[1] + h_src) * T * S`）：组合路按广播后的下标 `narrow` 取块，decode 融合路
（`T = 1`）与 prefill 融合路（`T > 1`）按块基址直接读数据。第一版把步长写成了 query 的
`heads`，`[B, 1, T, S]` 的融合路立刻在逐位对拍里对不上——用例里不同 batch / head 的掩码块
本来就不同，广播轴取错就会暴露，而不是靠「对个大概」放行。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 前向逐位对拍 | 4 种形状 `[1,1,T,S]`/`[B,1,T,S]`/`[1,H,T,S]`/`[B,H,T,S]` × BOOL/F64/F32 偏置 × `causal` 真假，组合路（带梯度）、prefill 融合路（GQA，`T > 1`）与 decode 融合路（`T = 1`）与物化后的全长掩码逐位相同（`ops/attention_mask_broadcast_sprint312_wbtest.mbt`） | 完成 |
| 梯度累加 | 浮点偏置掩码 `[1,1,T,S]` 带 `requires_grad`：`mask.grad` 形状 `[1·1·T·S]`，逐元素等于物化掩码梯度沿 batch/head 求和（差 `< 1e-11`） | 完成 |
| 拒绝文案 | batch 轴给 `3`（`B = 2`）、head 轴给 `2`（`H = 4`）、`T` 少 1、`S` 多 1 四组在组合路与无梯度路都报 `attention mask shape [...] must be [T, S] or [B or 1, H or 1, T, S]`；秩 3 的 `attention mask must be [T, S] or [B, H, T, S], got rank 3` 不变 | 完成 |
| 整行屏蔽 | 广播 BOOL 掩码第 1 行全零：组合路与 prefill 融合路都报 `attention mask leaves query row 1 with no key`；decode（`T = 1`）全零掩码报 row 0 | 完成 |

公开签名未变。`ops` 607→612、全仓 native 1863→1868。`.csiv/evidence/s312-sdpa-mask-broadcast.md`
记录实现口径、对拍与 issue #16 另一半（端到端 prefill）的本仓核对。

## Phase 114 — `einsum` 的坐标分解退出热点：里程表接手（0.1.465 / S310，src）

采纳 PR #12。`einsum` 之前是「每算一个输出位置分解一次坐标、每算一个收缩项再分解一次、
每个标签线性扫一遍位置」：一次 8.4k MAC 的注意力收缩要付上万次小数组分配与几十万次字符
比较。算术只有 0.1 MFLOP，所以差额全在坐标上——这正是 0.1.455–0.1.464 那一串（`gather`、
`pad`、`stack`、`nonzero`、`index_select`、`topk`、`transpose`）的同一种病，只不过这处
落在最热的两个桶上。

换法是把「每个标签在两个操作数里的步长」一次性算好，之后只做进位；收缩轴只有一个时走
定步长内层循环并 `unsafe_get`/`unsafe_set` 去掉越界检查，多轴才进位。刻意保住的是**加法顺序**
（输出位置升序、收缩项升序），于是新走法与旧实现逐位相同，`atol=0` 的对拍就能当判据，
不需要靠容差放行。

实测（同一台机器，native）：`bgrtd,bgsd->bgrts` 9572 → 330 us（29.0x），
`bgrts,bgsd->bgrtd` 12002 → 391 us（30.7x）；按 8 层折算 `scores`+`attn@v` 两个桶
172.6 → 5.77 ms/token。PR 原文写的是 16~23x，那是它自己基线上的数；本线以 0.1.464 为基线
重测，数字更大是因为 0.1.433→0.1.464 之间 `einsum` 本身没有变快。

判据：`ops` 544/544、全仓 1862/1862 与 1863/1863；定向破坏 5 处先 4 杀 1 存（「单收缩轴
步长写死成 1」存活，因为用例里 a 的收缩轴全是末轴），补两条 `jk,jk->k` / `jk,kj->k` 后 5/5。

## Phase 113 — `gather` 非末轴分支改全秩坐标里程表（0.1.464 / S309，src）

0.1.455–0.1.457、0.1.459、0.1.460、0.1.462 把广播族、索引拷贝类、`pad`、`stack`/`index_select`/`topk`/`transpose`、`nonzero` 的逐元素逐轴除法清掉之后，`ops` 与 `tensor` 生产代码里仍在逐元素逐轴做 `flat / out_stride % out_dim` 的只剩 `ops/gather.mbt::gather` 的非末轴分支（`dim != rank - 1`）。0.1.457 的基准把这条分支记为「未改、与参照持平」——那是拿同一条未改的路由自己比自己，并没有测过里程表版本；本版补上真正的 A/B。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 全秩对拍 | rank 1–5 覆盖各非末轴（含 rank 5 进位、size-1 轴 `[1,4,1,3]`、负 `dim`、零长索引 `[0,4]` 与零长输入轴 `[2,0,3]`、重复下标），前向值/形状/dtype 与叶子梯度逐位等于旧逐轴除法路由（`ops/gather_odometer_sprint309_wbtest.mbt`） | 完成 |
| 直接位置与拒绝顺序 | 手算行主序位置 `[2,2,2]` dim1 与 `[3,2]` dim0、含回绕进位用例；多条非法下标同时存在时报行主序第一个（`flat` 升序不变），零长 `dim`、标量/秩/宽度/坏轴拒绝文案不变 | 完成 |
| 同进程 A/B | `cmd/gatherbench` 连续 3 次：九组配置 1.14–2.00×，每次 `mismatches=0` | 完成 |

实现：删除每元素的轴循环与除法，`walk_coords = Array::make(rank, 0)`，`base` 维护除 `dim` 外所有轴的源偏移贡献；`k != d` 前进 `base += in_strides[k]`、回绕 `base -= (out_shape[k] - 1) * in_strides[k]` 并向左进位，`k == d` 前进/回绕都不动 `base`；源地址 `base + raw.to_int() * dim_stride`。校验逐元素内联、顺序不变；`offsets` 一次解析、反向仍复用同一张表升序 scatter-add。末轴 slab 路径未动。

新增 `ops/gather_odometer_sprint309_wbtest.mbt`（2 条）。全仓 native 实测 1862/1862（0.1.463 后 1860，本轮 +2）；`ops` 604→606。`.csiv/evidence/s309-gather-odometer.md` 记录实现口径、对拍与基准数据。

## Phase 112 — 值版本与掩码版本的分工：`ops.tril` / `ops.triu`（0.1.463 / S308，src）

`tril` 的第一版是融合内核：扁平下标按 `plane` 取模算 `(r, c)`、`Int64` 判界、手写 VJP。它跑得通，
7 处定向破坏也全杀，但它把 `j - i <= d` 又写了一遍——而这条判据已经在 `tril_mask` 里（0.1.407 起
供 `select` / `masked_fill` / `sdpa_4d` 消费）。这正是 0.1.461 刚处理过的失败模式：一条规则两个
主人，改一处忘另一处时两份都还绿。

所以值版本改成组合：`tril = select(tril_mask(t, d), t, zeros_like(t))`，
`triu = select(tril_mask(t, d - 1), zeros_like(t), t)`。反向不再手写，`select` 的 VJP 直接给出
「带外是结构零」；新增的只有两件原语不知道的事：错误文案里的名字（`tril` / `triu` 而非
`tril_mask`），以及值侧的 dtype 跟随。

`triu` 的 `d - 1` 是唯一的 `Int32` 陷阱：`Int32::min - 1` 回绕成语义相反的 `Int32::max`，
于是最小值保持原值，`triu(x, Int32::min)` 仍返回全部 `x`。用例把 `±2147483647` 与
`Int32::min` 都钉成了数字。

依赖反推出两处真缺陷：`tril_mask` 末轴为 0 时按 `numel / (rows * cols)` 算批数会除零 panic；
`rows * cols` 在 `[65536, 65536]` 上是 `Int32` 乘积、回绕成 0。改成扁平下标 + `Int64` 判界后，
空平面下循环不进，除数为零这件事从「守卫」变成「不需要」——首轮破坏里「去掉守卫」存活，
正是这句话的实测。

另一半是文案：`tril(x) + triu(x)` 不是 `x`（`j == i + d` 那条被两边都留），
`tril(x, d) + triu(x, d + 1)` 才是。两条都写成了数字断言，因为读文档的人默认前者成立。

判据：`ops` 541/541、全仓 1859/1859 与 1860/1860（两个 target）；定向破坏 7 处 7 杀。

## Phase 111 — `nonzero` 两趟扫描改坐标里程表（0.1.462 / S307，src）

0.1.455–0.1.457 清掉广播族与索引拷贝类的逐元素逐轴除法、0.1.459 清掉 `pad`、0.1.460 清掉 `stack` / `index_select` / `topk` / `transpose` 之后，`ops/nonzero.mbt::nonzero` 还在前向的两趟扫描（数数、填坐标）里对每个元素、每条轴重算 `flat / logical[k] % shape[k]`。本版把两趟都换成坐标里程表：源偏移按 `in_strides` 增量维护，坐标 `coords[k]` 同步进位，回绕时坐标归零、`src -= (dim - 1) * in_strides[k]` 并向左进位。`n == 0` 两趟均不执行、`count == 0` 第二趟不执行；`NaN` 计非零、`-0.0` 计零、形状 `[count, rank]` 与标量拒绝文案不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 全秩对拍 | rank 1–5 多形状（含 size-1 轴、零长 `[2,0,3]`/`[0]`/`[3,0]`/`[0,2,0]`）及全零/全非零/转置/`narrow`/`expand`，形状与数据逐位等于旧逐轴除法路由（`ops/nonzero_odometer_sprint307_wbtest.mbt`） | 完成 |
| 直接坐标期望 | `[2,3,4]` 的非零在 flat 0/7/23（含 `NaN`）→ 行 `(0,0,0)`、`(0,1,3)`、`(1,2,3)`；空掩码形状 `[0, rank]`；标量拒绝文案不变 | 完成 |
| 同进程 A/B | `cmd/nonzerobench` 连续 3 次：七组配置 1.51–2.22×，每次 `mismatches=0` | 完成 |

新增 `ops/nonzero_odometer_sprint307_wbtest.mbt`（2 条）。全仓 native 实测 1852/1852（0.1.461 后 1850，本轮 +2）；`ops` 594→596。
`.csiv/evidence/s307-nonzero-odometer.md` 记录实现口径、对拍与基准数据。
## Phase 109 — 索引映射改坐标里程表：`stack` / `index_select` / `topk` / `permute_data`（0.1.460 / S305，src）

0.1.455–0.1.457 清掉广播族与索引拷贝类的逐元素逐轴除法、0.1.459 清掉 `pad` 之后，`ops` 与 `tensor` 里仍在逐元素逐轴算 `flat / out_stride % out_dim` 的四个入口——`stack`（前向 + 反向闭包）、`index_select`、`topk` 的 `indices` 映射、`tensor/view.mbt::permute_data` 的 rank ≠ 2 回退（`Tensor::transpose` 走它）——本版一并换成坐标里程表。`stack` 反向顺带从「每个输入各全扫一遍输出」改为单趟写入各输入的梯度缓冲再逐个 `acc_grad`；`index_select` 的校验/解析仅在 `n > 0` 时先做、轴 `d` 的坐标变化按差值乘步长增量更新；rank 2 分块路径未动。前向值、叶子梯度、空/标量/负维/越界拒绝文案与旧路由逐位一致。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `stack` 前向/反向 | rank 0 标量、rank 1 dim 0/1/±、rank 2 全合法 dim 与负 dim、rank 3 含 size-1 轴、单张量、零长 `[0]/[2,0]/[0,3]`、4 条拒绝，前向与叶子梯度逐位等于旧除法路由（`ops/stack_index_select_topk_sprint305_wbtest.mbt`） | 完成 |
| `index_select` | rank 1 乱序/重复/负索引、rank 2 两轴与负 dim、rank 3/4、空 indices、零长 `[2,0]/[0,3]`、3 条拒绝（文案引 caller 原始数字） | 完成 |
| `topk` 索引映射 | rank 1/2/3/4 多 dim 与负 dim、`k=1`/`k=size`/`smallest`、并列与 NaN、`[0,3]` 空外轴、3 条拒绝（标量 / `k=0` / `k` 过大） | 完成 |
| rank ≠ 2 `transpose` | rank 1/2/3/4/5 各交换对（含负轴、size-1 轴、空 `[2,0,3]`/`[0,3]`）前向与叶子梯度逐位等于旧除法路由；rank 0 与越界轴拒绝文案不变（`tensor/transpose_odometer_sprint305_wbtest.mbt`） | 完成 |
| 同进程 A/B | `cmd/indexmapbench` 连续 3 次：`stack` 7.53–12.16×（前向）/14.76–26.37×（含反向）、`index_select` 1.36–1.81×、`transpose` 1.75–3.84×、`topk` 0.93–1.25×（噪声区间，不宣称加速），每次 `mismatches=0` | 完成 |

新增 `ops/stack_index_select_topk_sprint305_wbtest.mbt`（3 条）与 `tensor/transpose_odometer_sprint305_wbtest.mbt`（2 条）。全仓 native 实测 1845/1845（0.1.459 为 1840，本轮 +5）；`ops` 586→589、`tensor` 167→169。
`.csiv/evidence/s305-indexmap-odometer.md` 记录实现口径、对拍与基准数据。
## Phase 108 — `pad` 行游走：外轴里程表与末轴三段填充/拷贝（0.1.459 / S304，src）

0.1.455–0.1.457 清掉广播族与索引拷贝类的逐元素逐轴除法后，`ops/pad.mbt::pad` 仍在前向与反向两处对每个输出元素、每条轴算 `flat / out_stride % out_dim`。本版把输出按末轴切行：外轴走坐标里程表，每行进位只更新变化的轴，增量维护行源基址 `src_base` 与越界填充外轴计数 `bad`；每行只剩三段——前缀填充 `value`、输入内区间按 `in_strides[last]` 步进拷贝、后缀填充 `value`；`bad != 0` 的整行填 `value`。rank 0 直拷单元素，末轴输出长为 0 时 0 行。前向值、共享种子的叶子梯度、任意步长（转置、narrow 视图、expand 的 0 步长重复行）与 5 条拒绝文案逐位不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 行游走结果 | rank 1/2/3/4/5，内轴 / 外轴 / 全部轴填充、无填充、宽于输入、非零 `value`，前向与叶子梯度逐位等于旧除法路由（`ops/pad_rowwalk_sprint304_wbtest.mbt`） | 完成 |
| 任意步长 | 转置（rank 2/3/4）、`narrow` 视图、`expand` 0 步长（含反向重复行累加）逐位一致 | 完成 |
| 空与标量 | rank 0 标量、`pads=[]`、零长输入 `[0]`/`[2,0]`/`[0,3]`/`[0,0]`/`[2,3,0]` 一致 | 完成 |
| 拒绝文案 | 奇数 pads / 轴数超秩 / 负填充 / 逐轴上界 / 两段之和触上界共 5 条文案不变 | 完成 |
| 同进程 A/B | `cmd/padbench` 连续 3 次：2.01–3.88×，每次 `mismatches=0` | 完成 |

新增 `ops/pad_rowwalk_sprint304_wbtest.mbt`（4 条）。全仓 native 实测 1840/1840（0.1.458 实际 1836，本轮 +4）。
`.csiv/evidence/s304-pad-rowwalk.md` 记录实现口径、对拍与基准数据。
## Phase 110 — 组合型算子的融合路，以及「一条规则一个主人」（0.1.461 / S306，src）

`ops.rms_norm` 落地时把「是否需要梯度」拆成两条路：需要梯度走六步组合（反向交给自动微分），
不需要梯度走一趟扫描，并且要求逐位相同（`atol = 0` 的对拍用例钉住每一个取整点）。

真正被这版修掉的不是性能，而是**同一个取整序列有两份实现**：`nn/rmsnorm_fused.mbt` 与新增的
`ops.rms_norm` 各写一遍、各自声明「逐位等价」。改一处忘另一处，两份就会悄悄分开，而两份都有
用例、都绿。做法是把内核收到 `ops.rms_norm`，`RMSNorm::apply` 直接调用它。

第二件事是入口守卫的位置。两条路的「合法输入集合」必须相同，否则同一个调用会因为「要不要图」
而成功或失败。探针在合入前抓到三处分歧（非浮点输入、跨 dtype 权重、`[d, 1]` 形状的权重），
于是守卫从「融合路前置条件」变成「op 的入口条件」：`numel` 不再是判据，形状必须是 `[d]` 或
`[1, d]`。

判据：`ops` 524/524、`nn` 274/274、全仓 1840/1840；定向破坏 7 处 6 杀，M7 判等价变异
（`strides` 恒等于 `contiguous_strides(shape)`，`!is_contiguous()` 不可达）。

## Phase 107 — 索引类核去逐元素逐轴除法（`strided_offsets` 与末轴 slab）（0.1.457 / S302，src）

0.1.455–0.1.456 清掉广播族的逐元素除法映射之后，`permute`、`narrow`、`gather`、`take_rows`
仍在前向拷贝与反向散射两处各跑一遍 `flat / out_stride % out_dim`（`take_rows` 是每元素每条尾轴
`rest / stride` 与 `rest % stride`）。本版新增私有里程表 `ops/util.mbt::strided_offsets(out_shape, strides)`：
`permute`/`narrow` 前向与反向共用同一张偏移表（`narrow` 两侧加常量基址）；`gather` 在末轴按
`out_shape[d]` 长度的 slab 走前置轴里程表、非末轴保留原除法路径（实测持平）；`take_rows`
只为 `t.shape[1..]` 建 `row_size` 长度的行内表。前向值、梯度、空输出与全部拒绝文案逐位不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 偏移表判据 | `strided_offsets` 与旧除法公式 20 组形状×步长逐项一致（含 rank 0、空输出、零步长、乱序步长、rank 5） | 完成 |
| `permute` | rank 2/3 全 6 种排列/4（含负轴）/5、空输出、rank 0 前向逐位与叶子梯度一致；3 条拒绝文案不变 | 完成 |
| `narrow` | rank 1–4、正负轴、边界 `start` 与 `length = 0` 前向与梯度一致；4 条拒绝文案不变 | 完成 |
| `gather` | rank 1–4（末轴/非末轴/负轴/空索引）前向与梯度一致；8 条拒绝文案不变 | 完成 |
| `take_rows` | rank 1–4（size-1 尾轴、重复索引、空索引、零行源、零尾元素）前向与梯度一致；3 条拒绝文案不变 | 完成 |
| 同进程 A/B | `cmd/stridedbench` 连续 3 次：末轴/偏移表路径 1.09–1.71×，非末轴 `gather` 持平（同算法噪声），每次 `mismatches=0` | 完成 |
| 被否决写法留档 | 整表 `n` 长度再单趟（0.88–1.04×）与跨元素校验函数调用（0.48–0.79×）均不进代码，记入 benchmarks | 完成 |

新增 `ops/strided_offsets_sprint302_wbtest.mbt`（5 条）。全仓 native 1824 → 1829。
`.csiv/evidence/s302-strided-offsets.md` 记录实现口径、对拍与基准数据。
## Phase 106 — 同形操作数免恒等映射推广到掩码/极值/选择/填充/筛选（0.1.456 / S301，src）

0.1.455 只在 `binary_op` 里对与 `out_shape` 同形的操作数跳过恒等映射；`cmp_mask`、`extremum`、
`select`/`masked_fill`、`masked_select` 仍为每个操作数各建一张映射。本版把判据收进
`optional_broadcast_index_map(out_shape, target)`（同形返回 `None`，否则 `Some(map)`），
五个算子族前向与反向闭包共用 `k` 直接取下标；输出、梯度、NaN/并列半梯度、`no_grad`
与拒绝文案均与旧双映射路由逐位一致。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 判据边界 | `optional_broadcast_index_map` 仅形状逐项相等为 `None`（rank 0、空输出、仅前置 1 轴不同形仍为 `Some`），`Some` 值逐项等于旧除法映射 | 完成 |
| 比较掩码 | 5 种比较 × F32/I32 × 15 组形状前向与旧双映射路由逐位一致；`equal_mask(x, x)` 全 1、NaN 位 0 | 完成 |
| `maximum`/`minimum` | 13 组形状前向与双叶子梯度逐位一致；空输出保持为空 | 完成 |
| `select` | 14 组形状（含 BOOL/标量）前向与双叶子梯度一致，空输出前向一致 | 完成 |
| `masked_fill` / `masked_select` | 11/13 组形状前向（及可导路径梯度）一致，空输出前向与 `[0]` 一致 | 完成 |
| 特殊值与拒绝 | NaN 位置、并列半梯度、负值/NaN 条件为真、`no_grad` 下 `graph_size == 1`、dtype/bool 拒绝文案不变 | 完成 |
| 同进程 A/B | `cmd/identitybench` 11 配置连续 3 次：1.55–4.38×，每次 `mismatches=0` | 完成 |

新增 `ops/identity_map_sprint301_wbtest.mbt`（7 条）。全仓 native 1817 → 1824。
`.csiv/evidence/s301-identity-map-skip.md` 记录实现口径、对拍与基准数据。

## Phase 105 — 广播索引里程表与同形操作数免映射（0.1.455 / S300，src）

`ops.broadcast_index_map` 原先对每个输出元素逐轴做 `flat / stride % dim`；`ops.elementwise.binary_op`
的广播分支对两个操作数各建一张映射，连与输出同形的那个也分配一张 `0..n-1` 的恒等表。本版把
映射改为只追踪末尾 `target` 秩条轴的输出坐标里程表（均摊 O(1)），并让 `binary_op` 对同形操作数
直接以 `k` 取下标；映射内容、前向值与反向梯度与旧路由逐位一致，拒绝文案不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 映射逐项一致 | 26 组形状（尾随/前置/标量/多轴拉伸/空轴/rank-4 连续进位）与旧除法实现逐元素 `==` | 完成 |
| 前向逐位一致 | F32/F64/F16/BF16 × 4 种运算 × 13 组形状（双侧大小操作数互换、空轴）与旧双映射路由逐元素 `==`；I32 `add`/`mul` 同 | 完成 |
| 反向一致 | 4 种运算 × 10 组形状下双叶子梯度与旧路由逐位相等 | 完成 |
| 特殊值与拒绝 | NaN/±Inf/±0 位置与符号一致；`no_grad` 下 `graph_size == 1`；dtype 拒绝文案与超限形状拒绝不变 | 完成 |
| 同进程 A/B | `cmd/broadcastbench` 7 配置连续 3 次：1.55–2.58×，每次 `mismatches=0` | 完成 |

新增 `ops/broadcast_odometer_sprint300_wbtest.mbt`（5 条）。全仓 native 1812 → 1817。
`.csiv/evidence/s300-broadcast-odometer.md` 记录实现口径、对拍与基准数据。

## Phase 103 — KV cache 追加不再重拷历史：`slice_assign`（0.1.458 / S303，src）

增量解码每步都要把新的一行写进 `[B, n_kv, max_seq, hd]` 的缓存。0.1.457 之前只有一条路：
`concat(past, new, dim=2)`，每步分配并整块重拷历史（`S = 22`、`hd = 96` 时 16 次/步约 1.1 MB），
而真正新增的数据是 48 KB。`narrow` 给的是物化副本，`masked_fill` 只能填常数，`scatter_add`
按索引而非连续切片 —— 消费侧只能自己拿裸 `Array[Double]`，等于放弃张量与全部算子。

| 条目 | 判据（哪条用例会红） | 状态 |
|---|---|---|
| 就地写一段 | 预分配缓存 + `slice_assign` 逐步写入，与每步 `concat` 的结果逐步逐位相同（`ops/slice_assign_concat_wbtest.mbt`；两次追加后两行都在） | 完成 |
| 写入前判界 | 六条拒绝（越界 / 负 offset / 秩不同 / 非 dim 维不一致 / src 更宽 / dim 越界）各一条，且拒绝后 `dst` 逐元素仍是 0；`dim` 可负、dtype 不同时按 `dst` 取整 | 完成 |
| 不切断图 | 任一侧 `requires_grad` → `InvalidArgument`，不是静默断 tape（N-G12） | 完成 |
| 版本计数 | 写入推 `mark_modified`，`backward` 拒绝旧图 | 完成 |
| 实测 | `moon run cmd/slicebench --target native --release`：`hd=96, S=22` 0.266 ms → 0.0057 ms/步（46×）、`hd=64, S=12` 0.118 → 0.0042 ms/步（28×） | 完成 |

方法论记录：**倍数会说谎，字节不会。** 这条分支最初的登记数字是 12.59 ms → 0.0076 ms（1662×）。
在 0.1.457 上重测只有 0.266 ms → 0.0057 ms（46×）：`concat` 的绝对耗时在 0.1.444–0.1.457 的
索引/拷贝内核改动里降了一个量级，倍数随之压缩。两个数都能被「1.1 MB vs 48 KB」解释，而
12.59 ms 对应约 47× 的额外开销，只可能是旧构建的读数。发布前复核的意义就在这里：分支里写下
的数字不会自己更新。

**退出**：`moon test` 全仓 1835/1835；`moon check --deny-warn` 两 target 干净；门禁 37/37。

## Phase 104 — `expand` 里程表构建源映射（0.1.454 / S299，src）

`ops.expand` 原先经 `broadcast_index_map` 为每个输出元素逐轴做 `flat / stride % dim`
与 `coord % size` 并分配整张映射数组。本版改为输出坐标递增里程表：镜像轴按
`t.strides[d]` 步进，1 拉伸轴与前置轴不贡献偏移；`map`、输出值与反向升序累加和旧
实现逐位一致，拒绝文案不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 前向逐位一致 | F32/F64/F16/BF16/I32 × 10 组形状（含 rank-0、`-1` 保留轴、空源轴）与 `broadcast_index_map` 旧实现逐元素 `==` | 完成 |
| 反向一致 | 5 组形状下跟踪路径输出与输入梯度与旧实现逐位相等 | 完成 |
| `no_grad` 与特殊值 | `requires_grad` 输入在 `no_grad` 下输出为叶子（`graph_size == 1`）；NaN/±Inf/±0 位置与符号一致 | 完成 |
| 拒绝文案不变 | 降秩、非 1 拉伸 `2 → 3` 的文案逐字一致 | 完成 |
| 同进程 A/B | `cmd/expandbench` 6 配置连续 3 次：1.22–2.58×，每次 `mismatches=0` | 完成 |

新增 `ops/expand_fast_sprint299_wbtest.mbt`（4 条）。全仓 native 1808 → 1812（0.1.453 的 optim 用例把基线从 1795 推到 1808）。
`.csiv/evidence/s298-expand-odometer.md` 记录实现口径、对拍与基准数据。
## Phase 102 — `linear_transposed` 融合 bias（0.1.452 / S297，src）

`ops.linear_transposed` 有 bias 时原先先产出 `y` 再 `add(y, b)`，`add` 的广播路径为
`[rows, n] + [n]` 分配两张 `rows * n` 索引映射表与第二个输出缓冲。本版仅在结果不
进入计算图（`grad` 关闭或 `x`/`weight`/`bias` 均不需梯度）、`bias` 同 dtype/device
且非 `BOOL`、走行核或平铺核时，把 bias 直接并入本函数输出缓冲，逐元素复刻两次取整
`cast(cast(acc) + b[j])`；其余情形仍走原 `add` 路径，报错与文案不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 前向逐位一致 | F32/F64/F16/BF16 × rows 1/17/32/48/65 与 3-D 输入，融合路与 `linear_transposed(None)+add` 逐元素 `==` | 完成 |
| `no_grad` 叶子 | 输入带 `requires_grad=true` 在 `no_grad` 下输出 `requires_grad == false` 且 `graph_size == 1`，数值与旧两步逐位一致 | 完成 |
| 梯度不变 | 跟踪路径输出与 x/weight/bias 梯度与旧两步逐位一致；仅 bias 需要梯度时仍建图并得到 `rows` 的梯度 | 完成 |
| 拒绝与回退 | dtype 不匹配（含 `BOOL`）、bias 长度不匹配的报错文案与旧校验一致；`bias=None` 路径不变；`rows 33..64` 回退不变 | 完成 |
| 同进程 A/B | `cmd/linear_biasbench` 6 配置连续 3 次：rows 1/16/128 为 1.04–1.16×，大 prefill 与噪声重叠（0.96–1.05×），未改动路径对照 0.94–0.96×；每次 `mismatches=0` | 完成 |

新增 `ops/linear_bias_fused_sprint297_wbtest.mbt`（4 条）。全仓 native 1791 → 1795。
`.csiv/evidence/s297-linear-bias-fused.md` 记录实现口径、对拍与基准数据。
## Phase 101 — `repeat` 里程表构建源偏移（0.1.451 / S296，src）

`ops.repeat` 原先对每个元素、每个输出轴做 `flat / out_strides[k] % out_shape[k]`
与 `coord % size` 求源偏移。本版改为按输出坐标递增的里程表增量维护偏移 `s`，
`src` 数组与输出值逐槽一致，反向仍按原升序累加，拒绝文案不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 多维转发逐位一致 | rank-1/2/3/5、前置轴、F32/F64/F16/BF16/I32 新旧 `repeat` 逐元素 `==` | 完成 |
| 反向一致 | 三种 repeats 构型下梯度与旧实现逐元素相等，`no_grad` 叶子 `graph_size == 1` | 完成 |
| 空与特殊值 | 0 重复/空维形状数据一致；NaN/±Inf/±0 位置与符号一致 | 完成 |
| 拒绝文案不变 | 负 repeats、过短 repeats 文案逐字一致 | 完成 |
| 同进程 A/B | `cmd/repeatbench` 6 配置连续 3 次运行：多维 1.22–3.21×，1-D 大重复无显著增益（0.83–1.04×），每次 `mismatches=0` | 完成 |

新增 `ops/repeat_fast_sprint296_wbtest.mbt`（5 条）。全仓 native 1786 → 1791。
`.csiv/evidence/s296-repeat-odometer.md` 记录实现口径、对拍与基准数据。

## Phase 100 — `MultiheadAttention` 推理不再展开 KV 头（0.1.450 / S295，src）

`MultiheadAttention::apply` / `apply_cached` 此前在调用 4-D 注意力前用
`expand_kv_heads` 把 `[B, kv_heads, S, Dh]` 经 `repeat` 展开成 `[B, heads, S,
Dh]`。4-D 注意力本身支持 GQA 的 `kv_heads` 索引，因此仅需建图时保留显式展开，
推理调用直接交未展开 K/V，缓存仍只存 `kv_heads` 行；输出与梯度分别与旧路径逐位
一致。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 推理前向逐位一致 | `apply` 在无掩码/causal/BOOL/浮点掩码下与显式展开参照逐元素 `==` | 完成 |
| 缓存路径逐位一致 | `apply_cached` prefill + decode 多步与参照逐位一致，缓存形状 `[B, kv_heads, S, Dh]` | 完成 |
| padding 掩码 | `keep` 掩码下 prefill 与后续 decode 步骤逐位一致 | 完成 |
| 梯度路径不变 | `apply` 与 `apply_cached` 需梯度时输出、输入梯度、全部参数梯度与旧显式展开参照逐元素相等 | 完成 |
| 同进程 A/B | `cmd/gqabench` 5 配置连续 3 次运行 1.33–50.66×，每次 `mismatches=0` | 完成 |

新增 `nn/gqa_noexpand_sprint295_wbtest.mbt`（5 条）。全仓 native 1781 → 1786。
`.csiv/evidence/s295-gqa-noexpand.md` 记录实现口径、对拍与基准数据。

## Phase 100 — `Adagrad`：分母里是「全部历史」，不是「最近一段」（0.1.453 / S299，src）

这一版先否掉了一个性能方向，再补了一个接口。否掉的那条：把 4-D 解码注意力改成「按 KV 头分组、`n_rep`
个 query 头共享一次 K/V 读取」。内核级 A/B 只有 1.04–1.25×（`S = 1024` 甚至 0.92–0.97×），token 级 A/B
（4 层权重常驻、新旧交替计时）只有 1.01×（`S = 256`）/ 0.97×（`S = 1024`），且与旧内核不再逐位相同
（`mismatches = 768/1536`）。判据不成立，回滚，不发布——小规模 bench 里 K/V 只有 2–4 MB，旧实现那 3 次
重复读全被缓存吃掉，省下的字节在 bench 里看不见。

于是这一版收 `G15` 的另一半：`optim` 缺 `Adagrad`。更新是 `p -= lr_scale * clr * g / (sqrt(acc) + eps)`、
`acc += g * g`、`clr = lr / (1 + (step - 1) * lr_decay)`。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 语义对齐 PyTorch | 首步 `1.0 → 0.9`（`lr = 0.1`、`g = 1`）；三步后 `1 - 0.1 * (1 + 1/√2 + 1/√3)`；`lr_decay = 0.5` 使第二步步长减半 | 完成 |
| 累加器与豁免 | 同梯度逐步收缩；`weight_decay` 并进梯度且受 `exempt_rank` 豁免（`exempt_rank = 1` 时无衰减）；无梯度坐标 `data` 与累加器都不动 | 完成 |
| 状态可往返 | `state_json` / `load_state_json` 与 `&OptimizerState` 三处给同一份文档；带参数值恢复后续跑 3 步与原优化器逐位相等（`steps` / `sum_squares` / `lr` 全等） | 完成 |
| 坏档在门口拒 | `lr_decay` / `kind` / `sum_squares` 为负 / 条目数不符各一条；构造器拒 `lr = 0`、负 `lr_decay`、负 `weight_decay`、`eps = 0`、`NaN` | 完成 |

两条方法论记录：

- **小规模 bench 量不出缓存命中的差。** K/V 只有几 MB 时，三次重复读都在 L2/L3 里，省下来的字节
  在计时上几乎是零；判据要落在**真实形状的 token 级**，否则「省了一半内存流量」的说法无法被证伪。
- **状态文档是「可移动超参 + 缓冲」，不含参数值。** 往返用例第一版只恢复了优化器，`steps` 与 `acc`
  对了、参数还是初值，于是差别落在参数上（`0.736` vs `0.931`）。续训要同时恢复模块检查点与优化器，
  这条边界现在写进了用例注释。

**退出**：`optim` 180/180；`moon fmt` / `moon info` 无漂移；`moon check --deny-warn` 两 target 干净。

## Phase 99 — `mse_loss` no-grad 融合快路（0.1.449 / S294，src）

`ops.mse_loss` 此前由 `sub -> mul -> sum/mean` 组合：两张整元素中间张量再归约。
本版新增 `ops/mse_loss_fused.mbt::mse_loss_fused`，对无梯度、浮点、同形状、同
dtype/device 且非空的输入一趟重算 `cast(pred - target)` 与 `cast(diff * diff)` 并
写输出（`none`）或同时累加（`sum`/`mean`），逐取整点复刻组合路径；其余全部回退
组合路径，行为与拒绝文案不变。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 组合逐位一致 | F32 标量/1-D/2-D/3-D 与 F64/F16/BF16 在 mean/sum/none 下新旧逐元素 `==` | 完成 |
| NaN/±0 语义 | NaN 位置一致，非 NaN 值相等且 `1/x` 符号一致 | 完成 |
| 回退与拒绝文案不变 | 广播 `[2,3]` 对 `[3]`、空张量 mean 报错逐字一致、dtype 不匹配 `DTypeMismatch` 逐字一致、I32 非浮点逐位一致 | 完成 |
| 梯度建图不变 | `pred`/`target` 需梯度时三种归约梯度逐元素相等，`graph_size > 1`；`no_grad` 为叶子 `graph_size == 1` | 完成 |
| 同进程 A/B | `cmd/mselossbench` 5 配置连续 3 次运行 2.68–4.16×，每次 `mismatches=0` | 完成 |

新增 `ops/mse_loss_fused_sprint294_wbtest.mbt`（5 条）。全仓 native 1776 → 1781。
`.csiv/evidence/s294-mse-loss-fused.md` 记录实现口径、对拍与基准数据。

## Phase 98 — `bmm` 交给批量 `matmul` 内核（0.1.448 / S293，src）

`ops.bmm` 此前用 `narrow`/`reshape` 逐批切片、调用秩 2 `matmul` 再 `stack` 回叠，
而 `ops.matmul` 已具备批量路径（`M == 1`、`M <= 64` 走 `matvec_into`，`M > 64`
复用转置暂存走 `matmul_kernel_into`）。本版保留 `bmm` 自身四条约定检查后直接转交
`matmul(a, b)`，每批内核与累加顺序不变，省掉切片与回叠拷贝；反向往 `matmul` 的批量
反向，拒绝文案与顺序保持原样。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 三条内核分支逐位一致 | `M == 1`、`M <= 64`、`M > 64` 及 `M=64/65` 分界，同进程旧组合路径与新 `bmm` 逐元素 `==` | 完成 |
| dtype 与边角形状 | F32/F64/F16/BF16、批 1、K=1、N=1 逐位一致 | 完成 |
| 批量反向一致 | `a`/`b` 需梯度时梯度与旧组合路径逐元素相等，`graph_size > 1`；`no_grad` 为叶子 `graph_size == 1` | 完成 |
| NaN/±0 语义 | NaN 位置一致，非 NaN 值相等且 `1/x` 符号一致 | 完成 |
| 拒绝文案不变 | 秩不足、批维不等、内维不等、空批与 `DTypeMismatch` 的新旧文案逐字一致 | 完成 |
| 同进程 A/B | `cmd/bmmbench` 4 配置连续 3 次运行 2.66–45.3×，每次 `mismatches=0` | 完成 |

新增 `ops/bmm_batched_sprint293_wbtest.mbt`（5 条）。全仓 native 1771 → 1776。
`.csiv/evidence/s293-bmm-batched.md` 记录实现口径、对拍与基准数据。

## Phase 97 — `apply_rope` no-grad 融合快路（0.1.447 / S292，src）

`nn/rope.mbt::apply_rope` 此前纯由原语组合：`rope_table` 建两张 `[T, dim]` F32 表，
再依次 `mul(x, cos)`、旋转半转 `narrow`/`narrow`/`mul_scalar`/`concat`、
`mul(rot, sin)`、`add`，全程多张整张量中间分配。本版新增 `nn/rope_fused.mbt` 的
`apply_rope_fused`，在秩校验之后、建表之前仅对无梯度需求且输入为 F32 分流：按与
`rope_table` 相同的角度表达式与 F32 取整构建平铺 cos/sin 表，逐元素一趟写输出缓冲并
按组合路径取整点逐位复刻；有梯度、F64/F16/BF16/整型与其他拒绝情况仍走组合路径，保留
错误顺序、文案与自动微分建图。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| F32 组合逐位一致 | `[1,2,4]` 在 `offset=0/5`、`base=10000/500000` 下旧组合 vs `no_grad` 快路逐元素 `==`；rank-2 `[9,64]`、rank-4 `[2,3,5,16]` 多 offset 逐位 | 完成 |
| 解码与最小宽度 | `[1,4,1,32]`（`offset=0/37`）、`dim=2` 的 `[2,2]` 与 `[1,3,2]` 逐位一致 | 完成 |
| NaN/±Inf/±0 保持一致 | 特殊值输入下 NaN 位置一致、非 NaN 值相等且 `1/x` 符号一致 | 完成 |
| 空序列与叶子 | `T=0` 的 `[2,0,4]` 返回同形空张量、`requires_grad=false`、`graph_size == 1` | 完成 |
| 梯度路径不误入 | `x.requires_grad=true` 时 `graph_size > 1`，backward 后 `x` 梯度非零 | 完成 |
| 回退保留原拒绝 | 秩不足、奇数 `dim`、负 `offset` 文案不变；F64 输入保留 `DTypeMismatch` | 完成 |
| 同进程 A/B | `cmd/ropebench` 4 配置连续 3 次运行 7.01–13.4×，每次 `mismatches=0` | 完成 |

新增 `nn/rope_fused_sprint292_wbtest.mbt`（6 条）。全仓 native 1765 → 1771。
`.csiv/evidence/s292-rope-fused.md` 记录实现口径、对拍与基准数据。

## Phase 96 — `RMSNorm` no-grad 融合快路（0.1.446 / S291，src）

`nn` 的 `RMSNorm::apply` 此前纯由原语组合：`mul(x, x) -> mean_dim -> add_scalar ->
sqrt -> div -> mul(weight)`，每步分配与输入同形的中间张量并走一次广播索引映射。本版新增
`nn/rmsnorm_fused.mbt` 的 `rmsnorm_fused`，在秩与末维校验之后、组合之前分流：无梯度
需求、输入浮点、`weight` 与输入同 dtype/device 且形状恰为 `[dim]` 时按 `(row, j)`
一趟写最终缓冲，逐位复刻组合路径每个取整点与列升序累加；其余情况（需建图、非浮点、
dtype/device 不匹配、权重形状不是 `[dim]`）回退组合路径以保留错误顺序、文案与广播
语义。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| F32 组合逐位一致 | `[2,3,8]` 在 `eps=1e-6`/`0.0` 与 `[4,7]` 下，`requires_grad=true` 强制组合 vs `no_grad` 快路逐元素 `==` | 完成 |
| F64/F16/BF16 逐位一致 | `[5,7,96]` F64 与 `[3,9]` F16/BF16 逐元素 `==` | 完成 |
| 形状覆盖 | 秩 1 `[16]`、解码形状 `[1,1,768]`、`d=1` 的 `[4,1]` 与 `[2,2]` 逐位一致 | 完成 |
| 全零行 NaN 语义保持 | `eps=0` 时全零行快路与组合路径同位置为 NaN，非零行逐位相等 | 完成 |
| 无梯度叶子与梯度建图 | `no_grad` 调用输出 `requires_grad=false` 且 `graph_size == 1`；梯度路径 `graph_size > 1`，backward 后 `x`/`weight` 梯度非零 | 完成 |
| 回退保留原语义 | `[1,4]` 权重形状回退组合广播仍得 `[3,4]` 且逐位一致；F64 输入 + F32 权重抛 `DTypeMismatch`；权重宽度不匹配抛 `ShapeMismatch` | 完成 |
| 同进程 A/B | `cmd/rmsnormbench` 4 形状连续 3 次运行 16.6–22.9×，每次 `mismatches=0` | 完成 |

新增 `nn/rmsnorm_fused_sprint291_wbtest.mbt`（6 条）。全仓 native 1759 → 1765。
`.csiv/evidence/s291-rmsnorm-fused.md` 记录实现口径、对拍与基准数据。

## Phase 95 — `BatchNorm2d` eval no-grad 融合快路（0.1.445 / S290，src）

`BatchNorm2d::apply` 的 eval 分支此前纯由原语组合：`sub -> add_scalar -> sqrt ->
div -> mul -> add`，每个算子都分配与输入同形的中间张量并走一次广播索引映射。本版新增
`nn/batch_norm_eval_fused.mbt` 的 `batch_norm_eval_fused`，在 eval 模式、无梯度需求、
输入浮点且非空、四个参数/运行统计与输入同 dtype/device 且 `numel == C` 时一趟写最终
缓冲，按组合路径顺序复刻每步 `cast_value` 取整与 `sqrt` 负数转 NaN 规则；其余情况
（训练模式、需建图、空输入、非浮点、dtype/device/通道数不匹配）回退组合路径以保留
错误顺序、文案与自动微分建图。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| F32 组合逐位一致 | `[2,3,4,4]` 在 `eps=1e-5`/`0.0` 下，`requires_grad=true` 强制组合 vs `no_grad` 快路逐元素 `==` | 完成 |
| F64/F16/BF16 逐位一致 | `[2,4,3,5]` F64 与 `[1,4,2,3]` F16/BF16 逐元素 `==` | 完成 |
| 负方差 NaN 语义保持 | `running_var = -4`、`eps = 0` 时快路与组合路径同位置为 NaN | 完成 |
| 无梯度叶子与梯度建图 | `no_grad` 调用输出 `requires_grad=false` 且 `graph_size == 1`；默认 eval 路径 `graph_size > 1`，backward 后 `x`/`gamma`/`beta` 梯度非零 | 完成 |
| 回退保留错误语义 | `[2,3,0,4]` 空批同形空张量；F64 输入 + F32 参数抛 `DTypeMismatch`；通道数不匹配抛 `ShapeMismatch` | 完成 |
| 同进程 A/B | `cmd/batchnormbench` 4 形状连续 3 次运行 17.0–24.9×，每次 `mismatches=0` | 完成 |

新增 `nn/batch_norm_eval_fused_sprint290_wbtest.mbt`（6 条）。全仓 native 1753 → 1759。
`.csiv/evidence/s290-batch-norm-eval-fused.md` 记录实现口径、对拍与基准数据。

## Phase 94 — `group_norm` no-grad 融合快路（0.1.444 / S289，src）

`ops.group_norm` 此前与 `layer_norm` 一样纯组合：`reshape -> mean_dim -> sub -> mul ->
mean_dim -> add_scalar -> sqrt -> div -> reshape`，再按可选 `gamma`/`beta` reshape 广播
`mul`/`add`。本版新增 `ops/group_norm_fused.mbt` 的 `group_norm_fused`，在既有校验与
空集拒绝之后，仅当无梯度需求、输入浮点、可选 affine 与输入同 dtype/device 时走逐行
一趟写最终缓冲的快路，按通道映射读取 affine，逐位复刻组合路径取整点与升序累加；其余
情况回退组合路径以保留错误顺序、文案与任意 `numel == C` 的 affine reshape 语义。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| F32 四种 affine 组合逐位一致 | `[2,4]` G=2，有/无 `gamma`/`beta` 四种组合，输入需梯度强制组合 vs `no_grad` 快路逐元素 `==` | 完成 |
| rank-3 / rank-4 分组逐位一致 | `[2,6,5]` G=3 与 `[1,8,3,4]` G=4 逐位；affine 形状 `[2,4]`/`[4,2]` 亦逐位 | 完成 |
| F64 逐位一致 | `[2,4,7]` G=2 逐元素 `==`，快路叶子 `graph_size == 1` | 完成 |
| 单元素分组与空批 | `[2,2]` G=2 逐位；`[0,4,3]` G=2 返回空张量且为叶子 | 完成 |
| 梯度路径不误入 | `input/gamma/beta` 均 `requires_grad=true`，输出 `graph_size > 1`，backward 后三者梯度非零 | 完成 |
| affine dtype 不匹配拒绝保持 | 输入 F32 + gamma F64 抛 `DTypeMismatch: operands have different dtypes: f32 vs f64` | 完成 |
| 同进程 A/B | `cmd/groupnormbench` 4 形状连续 3 次运行 24.0–34.9×，每次 `mismatches=0` | 完成 |

新增 `ops/group_norm_fused_sprint289_wbtest.mbt`（6 条）。`moon test -p ops` 534 → 540，
全仓 native 1747 → 1753。`.csiv/evidence/s289-group-norm-fused.md` 记录实现口径、对拍
与基准数据。

## Phase 93 — `layer_norm` no-grad 融合快路（0.1.443 / S288，src）

`ops.layer_norm` 此前纯组合：`reshape -> mean_dim -> sub -> mul -> mean_dim ->
add_scalar -> sqrt -> div -> mul -> add -> reshape`，每次分配多个中间张量。本版新增
`ops/norm_fused.mbt` 的 `layer_norm_fused`，逐行一趟写最终缓冲，并在 `ops/norm.mbt`
入口仅在 `d > 0`、无梯度需求、浮点输入、`gamma`/`beta` 与输入同 dtype/device 且形状为
`[d]` 或 `[1,d]` 时分流；其余情况回退组合路径以保留错误顺序、文案与广播语义。融合路
按组合路径顺序复刻每个 `cast_value` 取整点与升序累加，返回无梯度叶子。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| F32 组合逐位一致 | `[2,3,8]`，输入 `requires_grad=true` 强制组合 vs `no_grad` 快路逐元素 `==`；`[d]`/`[1,d]` 混合 affine 形状各一组 | 完成 |
| F64 非平凡宽度逐位一致 | `[5,7,96]` 逐元素 `==`，快路叶子 `graph_size == 1` | 完成 |
| 解码形状逐位一致 | `[1,1,768]` F32 逐元素 `==` | 完成 |
| F16/BF16 逐位一致 | `[3,9]` F16、BF16 逐元素 `==` | 完成 |
| 边界与空批 | `d=1` 逐位一致；`[0,5]` 空批返回空张量且为叶子 | 完成 |
| 梯度路径不误入 | `input/gamma/beta` 均 `requires_grad=true`，输出 `graph_size > 1`，backward 后三者梯度非零 | 完成 |
| 非快路广播回退 | `[d,1]` affine 形状不进快路，仍按组合路径广播并得到正确数值 | 完成 |
| 同进程 A/B | `cmd/layernormbench` 4 形状连续 3 次运行 20.9–34.9×，每次 `mismatches=0` | 完成 |

新增 `ops/norm_fused_sprint288_wbtest.mbt`（7 条）。本轮 `moon test -p ops` 534/534，
全仓 native 1740 → 1747。`.csiv/evidence/s288-layer-norm-fused.md` 记录实现口径、对拍与
基准数据。

## Phase 92 — 3-D `scaled_dot_product_attention` no-grad 融合快路（0.1.442 / S287，src）

0.1.440/0.1.441 的融合快路只覆盖 4-D 入口；3-D 入口仍逐 batch `narrow`/`reshape`
拷贝 Q/K/V、转置 K、分配 score/probs 中间张量并最终 `concat`。本版把
`ops/attention_prefill_fused.mbt` 的主体抽成共享 `sdpa_fused_core`（输出形状、维度、
原始缓冲、mask/causal/scale 作为参数），4-D prefill 包装保持不变，新增 `sdpa_3d_fused`
以 `heads = 1`、`kv_heads = 1`、`mask = None`、`causal = false`、`dv = dh` 复用同一核心，
输出直接写 `[B,T,D]`。3-D 入口在 `B == 0` 早退后仅对 `T > 0 && S > 0`、无需梯度且
浮点 dtype 分流；先 `check_compatible(query,key)` 再 `check_compatible(query,value)`
保持错误顺序，非浮点回退组合路径让 `softmax` 抛原错误，`T == 0`、`S == 0` 与需梯度
保持组合路径。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 批处理行内核逐位一致 | F64 `B=2,T=3,S=5,D=4`，query 需梯度强制组合 vs `no_grad` 快路逐位相等，快路叶子 `graph_size == 1` | 完成 |
| F32 取整逐位一致 | `B=3,T=2,S=6,D=7` 逐位一致 | 完成 |
| tiled 路径逐位一致 | `B=2,T=66,S=68,D=3` F64 逐位一致，覆盖 K 直读与每 batch V 转置 | 完成 |
| 单点与空形状回退 | `B=2,T=1,S=1,D=1` 逐位且输出为叶子；`S=0` 全零 `[2,3,4]`、`T=0` 空 `[2,0,4]` 保持组合结果 | 完成 |
| 拒绝文案保持 | 全 `I32` 仍抛 `softmax expects a float dtype, got i32`；query/key 与 query/value dtype 不匹配仍抛 `DTypeMismatch` | 完成 |
| 梯度路径不误入 | `query.requires_grad=true` 时输出 `requires_grad`、`graph_size > 1`，backward 后 query 收到非零梯度 | 完成 |
| 同进程 A/B | `cmd/attnbench` 4 个 3-D 形状连续 3 次运行 1.41–27.6×，每次 `mismatches=0` | 完成 |

改动在 `ops/attention.mbt`（3-D 分流）与 `ops/attention_prefill_fused.mbt`（抽出共享
核心、新增 3-D 包装）；新增 `ops/attention_3d_fused_sprint287_wbtest.mbt`（7 条）。
`ops` 457 → 464，全仓 native 1733 → 1740。`.csiv/evidence/s287-3d-attention-fused.md`
记录实现口径、对拍与基准数据。

## Phase 91 — 预填充 `T > 1` 的 4-D 注意力 no-grad 融合快路（0.1.441 / S286，src）

0.1.440 的融合快路只覆盖解码 `T = 1`；预填充 `T > 1` 仍逐头拼接组合路径，拷贝
Q/K/V、双重转置 K、分配 score/probs/block 中间张量并最终 `concat`。本版为
`T > 1 && S > 0 && !needs_grad` 增加 `sdpa_4d_prefill_fused`：直接读原始 Q/K/V 缓冲、
GQA 按 `kv = b * H_kv + h / n_rep` 映射、输出直接写入 `[B,H,T,Dv]`。`T <= 64` 的 QK
按 8 项块链、`P @ V` 直接调 `matvec_into`；`T > 64` 对原始 K 直接调
`matmul_kernel_into`，每个 KV 头只转置一次 V 后调同一 4×4 tiled 内核。缩放、浮点加性
掩码、BOOL/causal、softmax 与 cast 顺序逐位复刻组合路径；需要梯度、`T == 0`、`S == 0`、
空 `B*H` 保持原路径，`T == 1` 仍走解码快路。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| GQA 行内核逐位一致 | F64 `B=2,H=4,Hkv=2,T=3,S=5,dh=3,dv=2`，query 需梯度强制组合 vs `no_grad` 快路逐位相等，快路为叶子 | 完成 |
| F32 causal + rank-2 浮点偏置 | `B=1,H=4,Hkv=2,T=4,S=6,dh=5,dv=3` 逐位一致，含两步 cast 与 causal 覆盖 | 完成 |
| GQA causal + rank-4 BOOL | `B=2,H=4,Hkv=2,T=5,S=5,dh=3,dv=2` 逐头屏蔽合取 causal，逐位一致 | 完成 |
| tiled 路径共享 BOOL | `T=66,S=70`（`T>64`）F32 共享 rank-2 BOOL + causal 逐位一致，覆盖 K 直读与 V 单次转置 | 完成 |
| tiled 路径逐头浮点偏置 | `T=65,S=67,dh=4,dv=3` F64 rank-4 浮点 mask + causal 逐位一致 | 完成 |
| BOOL 空行错误 | rank-2 空行抛第 1 行、rank-4 第二头空行抛第 1 行，文案与组合路径相同 | 完成 |
| 浮点 mask 需要梯度 | mask `requires_grad=true` 时输出 `requires_grad`、`graph_size > 1`，backward 后 mask 收到非零梯度 | 完成 |
| 同进程 A/B | `cmd/attnbench` 4 个 prefill 形状连续 3 次运行 1.87–2.87×，每次 `mismatches=0` | 完成 |

改动在 `ops/attention.mbt`（分流）与新增 `ops/attention_prefill_fused.mbt`；新增
`ops/attention_prefill_fused_sprint286_wbtest.mbt`（8 条）。`ops` 449 → 457，全仓
native 1725 → 1733。`.csiv/evidence/s286-prefill-attention-fused.md` 记录实现口径、
对拍与基准数据。

## Phase 90 — 解码 `T = 1` 的 4-D 注意力 no-grad 融合快路（0.1.440 / S285，src）

解码每步 `T = 1`，但 `scaled_dot_product_attention_4d` 原来仍走通用组合路径：逐头
`reshape`/`narrow` 拷贝、K 转置、score/probs 中间张量、`mul_scalar`/`masked_fill`/`add`/
`softmax`/`matmul` 临时张量与末尾 `concat`。本版为 `T == 1 && S > 0 && !needs_grad` 增加
`sdpa_4d_decode_fused`：按 `(b,h)` 直接读 Q/K/V 原始缓冲，单次完成 QK（8 项块 + 余数）、
两次 cast 写回复现 `matmul`→`mul_scalar`、浮点加性偏置或 BOOL 掩码与 causal、同序
softmax、`P @ V`（8 行块 + 余数），直接写输出。需要梯度（含浮点 mask `requires_grad`）
或 `T != 1`/`S == 0`/空 `B*H` 仍走原组合路径，数值与错误语义逐位/逐字保持一致。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| GQA 无掩码逐位一致 | `B=2,H=4,Hkv=2,T=1,S=5,dh=3,dv=2` F64：query 需梯度强制组合 vs `no_grad` 快路，每个输出位相等；快路输出为叶子 `graph_size == 1` | 完成 |
| causal + rank-2 浮点偏置 | 未来 key 偏置 +100 仍被 causal 压掉、零偏置不当作屏蔽；逐位一致 | 完成 |
| causal + rank-4 BOOL 掩码 | 逐头独立屏蔽与 causal 合取；逐位一致 | 完成 |
| F32 舍入与空行错误 | F32 点积/缩放/softmax/PV 逐位一致；全屏蔽 BOOL 仍抛 `attention mask leaves query row 0 with no key` | 完成 |
| 浮点 mask 需要梯度 | mask `requires_grad=true` 时输出 `requires_grad`、图大小 > 1，backward 后 mask 收到梯度；未误入快路 | 完成 |
| 同进程 A/B | `cmd/attnbench` 4 个解码形状连续 3 次运行 22–38×，输出 0 位差 | 完成 |

改动在 `ops/attention.mbt`；新增 `ops/attention_decode_fused_sprint285_wbtest.mbt`（5 条）
与 `cmd/attnbench`。`ops` 444 → 449，全仓 native 1720 → 1725。
`.csiv/evidence/s285-decode-attention-fused.md` 记录实现口径、对拍与基准数据。

## Phase 89 — 4-D 注意力的浮点掩码真正按加性偏置走，并与 causal 分开组合（0.1.439 / S284，src）

文档从 0.1.396 起就写着 `[T,S]` / `[B,H,T,S]` 掩码可以是 BOOL（非零保留）或与分数同 dtype
的浮点加性偏置，但实现里 rank-2 分支不看 dtype 一律调 `combined_block`：零偏置被当成
「屏蔽」、非零偏置被当成「保留」；rank-4 逐头分支虽然对浮点掩码调了 `add`，却把
`causal=true` 整个跳过，未来 key 上的大偏置能直接泄漏进输出。两处是同一类错误——把
「加性偏置」误当成「开关掩码」。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| rank-2 浮点偏置按加性处理 | `[2,3]` 偏置里 `0.0` 是合法零偏置、非零是权重；输出等于 `softmax(qkᵀ*scale + bias) @ v` | 完成 |
| rank-2 加性 + causal | 未来 key 偏置 +100 仍被 causal 覆盖为 `-1e30`；零偏置 key0 不被误当屏蔽而清空第 0 行 | 完成 |
| rank-4 逐头加性 + causal | 两个头各有独立偏置；`causal=true` 仍把 `j > i` 压掉，逐头对拍各自参考值 | 完成 |
| rank-4 与广播 rank-2 一致性 | 同一偏置按头广播成 rank-4 与 `[T,S]` 共享形式逐位一致（`1e-12`） | 完成 |

改动在 `ops/attention.mbt`：causal-only blocker 独立成 `causal_only`，BOOL 的
`combined_block`（保留与 causal 的合取及空行守卫）保持不变；浮点 rank-2 在每个头
`scores = add(scores, mask)`，浮点 rank-4 按头 `add`，随后统一套 `causal_only`。
`.csiv/evidence/s284-attention-additive-mask.md` 记录修复前 4 条全红与修复后 4/4 通过；
`ops` 440 → 444，全仓 native 1716 → 1720。

## Phase 88 — `linear_transposed` 记录路径独立图节点：训练前向不再物化 `w.t()`（0.1.438 / S283，src）

0.1.432 给解码推理加了免转置入口，但记录开着时仍回退 `matmul(x, w.t())`：每步前向拷贝整张
`[out, in]` 权重，反向还要转置一份 `dW`。本版把 `rows <= 32` 与 `rows >= 65` 的免转置路
升级为真正的图节点：`tracked_output` 以 `[x, weight]` 为父节点，VJP 直接按 `[out, in]`
权重算 `dX = G @ W`（四行共享一次 W 行扫描，`j` 递增单链）与 `dW = Gᵀ @ X`（只转置输入
大小的 G/X，复用 `matmul_kernel` 的 4x4 tile）。`no_grad` 仍不建图，`rows == 0` 与
`33..64` 仍回退旧路。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 记录路径前向逐位 | rows=9,n=7,k=5 与 rank-3 rows=66 的 `linear_transposed(x,w,Some(b))` 与 `add(matmul(x,w.t()),b)` 每个输出相等；少抄一块或形状恢复错即红 | 完成 |
| `dX` 闭式精确 | rank-2 与 rank-3 的 `x.grad` 与 `Σ_j g[r,j]·w[j,p]` 逐位相等（j 递增单链）；流式四行写错行/漏行即红 | 完成 |
| `dW` 闭式 | `w.grad` 与 `Σ_r g[r,j]·x[r,p]` 按 `1e-12` 相对容差相等（复用 tiled 内核余数分组，可能末位 1 ulp）；公式错列或漏累加即红 | 完成 |
| 偏置梯度 | 两个记录用例另断言 `b.grad[j] == Σ_r g[r,j]` 逐位相等 | 完成 |
| `no_grad` 叶子 | `no_grad` 里 rows=80 直接路 `y.requires_grad == false`、`graph_size == 1`，数据与旧路逐位相同 | 完成 |
| 冻结权重 | 仅 x 需要梯度时 `x.grad` 精确、`w.grad is None` | 完成 |
| 旧图失效 | 前向后 `w.set_at` 改动，`backward_with` 抛 `InvalidArgument`（父节点版本登记生效） | 完成 |

同进程 A/B（native release，`moon run cmd/linearbench --target native --release`，5 轮 × 10 次
取最快，3 次运行范围，`k=n=768`）：记录开着纯前向 rows 1 2.49–2.91→0.17 ms、rows 8
4.25–4.70→1.39–1.43 ms、rows 32 8.43–10.72→6.55–7.16 ms、rows 80 21.39–23.39→17.79–20.84 ms；
前向+反向 rows 1 7.98–9.11→2.87–3.05 ms（2.6–3.0×）、rows 8 13.0–14.3→7.37–8.34 ms
（1.67–1.81×）、rows 32 28.1–29.5→25.2–26.4 ms（1.10–1.17×）、rows 80 64.2–68.3→
61.4–67.2 ms（0.96–1.06×，与旧路大致打平）。证据：
`.csiv/evidence/s283-linear-transposed-graph-node.md`、`docs/benchmarks.md`；判据在
`ops/linear_transposed_graph_sprint283_wbtest.mbt`。
## Phase 87 — `concat` 改连续块拷贝：KV-cache 追加不再逐元素算坐标（0.1.437 / S282，src）

Issue #8 指出 KV-cache 每步整块 `concat` 占总时间约 11%，PR #11 的注释顺带量到
`concat` 本身只有 ~90–110 MB/s：`ops.concat` 对输出每个元素都 `coords_of` 分配坐标
并做一次 strides 点积。本库张量恒连续，所以沿 `dim` 拼接只需对每个外层块整块搬运
`a_len * inner` 与 `b_len * inner` 个连续 double；前向/反向共用 `concat_copy_block`
（四路展开 + 余数循环），数据顺序与旧实现逐位相同。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 中间轴整块定位 | `[2,2,3]+[2,1,3], dim=1` 的 `[2,3,3]` 输出逐元素相等，反向非均匀权重切回 `ga`/`gb` 逐元素相等；块偏移或 `b` 起点错即红 | 完成 |
| 尾轴与负 `dim` | `[2,2,2]+[2,2,1], dim=-1` 输出与 `sum` 反向梯度逐元素相等 | 完成 |
| 零长块/空外轴 | `[2,0,3]+[2,1,3]` 与 `[0,2,3]+[0,1,3]` 的形状、数据与空梯度正确 | 完成 |
| 展开与余数边界 | rank-1 `[5]+[6]` 的块长覆盖四路展开（4）与余数（1、2），前向逐元素与反向加权 1..11 梯度正确 | 完成 |

同进程 A/B（native release，`moon run cmd/concatbench --target native --release`，5 轮 × 500 次，
3 次运行范围）：`hd=96,S=22` 0.959–2.648 ms/call → 0.029–0.061 ms/call（26–44×）；
`hd=64,S=12` 0.408–0.943 ms/call → 0.009–0.022 ms/call（18.7–67×）；三次逐元素
`mismatches = 0`。证据：`.csiv/evidence/s282-concat-block-copy.md`、`docs/benchmarks.md`；
判据在 `ops/concat_block_copy_sprint282_wbtest.mbt`。
## Phase 86 — 4-D 注意力原生支持 GQA / MQA（0.1.436 / S281，src）

Issue #10 的下游 MiniMind-3 注意力是 `q=[b, 8, t, hd]`、`k/v=[b, 4, s, hd]`，而
0.1.435 的 `scaled_dot_product_attention_4d` 要求 key/value 头数与 query 相等，GQA
输入直接 `ShapeMismatch`。本版允许 `H_kv` 整除 `H`：`qh` 头共享 `qh / (H / H_kv)` 号
KV 头（连续分组，对齐 PyTorch `enable_gqa` 与 `nn.MultiheadAttention::new_grouped`）；
`H_kv == H` 仍走原逐头路，数值不变。同时修掉 blocker 硬编码 F32：F64 query 配
`causal=true` 或 BOOL mask 时不再 `DTypeMismatch: f64 vs f32`。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 与显式展开逐位相同 | 2 批、query 4 头、KV 2 头、`T=S=3`，带 causal 与 `[B,H,T,S]` BOOL mask，输出与把 KV 按组复制成 4 头的旧入口每个元素 `assert_eq` | 完成 |
| 共享 KV 头梯度按组累加 | `q=[1,4,2,2]`、`k/v=[1,2,3,2]` 加权 `sum` 反向；query 梯度与展开版一致，key/value 每个元素等于展开版同组梯度之和（`1e-12`） | 完成 |
| 拒绝与空批 | `H=4,H_kv=3` 报 query/key 头数关系；key 2 头而 value 3 头报 value shape；`B=0` 得 `[0,4,3,3]` 空张量 | 完成 |

证据：`.csiv/evidence/s281-attention-gqa.md`；判据在
`ops/attention_gqa_sprint281_wbtest.mbt`。

## Phase 85 — 大批量 prefill 也免转置：65 行以上直读权重走 tiled（0.1.435 / S280，src）

0.1.433 把免转置行内核扩到 32 行，但 65/128/256 行的 prefill 仍回退
`matmul(x, weight.t())`，每次重物化一张 `[n, k]` 权重转置。权重本身是 `[n, k]` 行主序，
正好就是 `matmul_kernel_into` 期待的转置右操作数布局（`btd[j, p]`），于是无记录且
`rows >= 65` 时可以直接把 `weight.data` 交给 4x4 tiled 内核，连中间缓冲都不需要。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 65 行起直读 tiled | `rows = 64/65/80/96/129, k = 7, n = 13` 带 bias 与 `matmul(x,w.t())+b` 逐位相同；丢一个 tile 或行偏移错即红 | 完成 |
| 非整除 tile | `rows = 67, k = 19, n = 37` 逐位相同 | 完成 |
| 高秩形状 | `[8, 9, 7]` 摊成 72 行后输出 `[8, 9, 13]` 与展平 `matmul` 逐位相同 | 完成 |
| 记录闸门不破 | `rows = 80` 且 `x`/`w` 需梯度：`y.requires_grad` 为真、`dX`/`dW` 对闭式求和逐位相同；去掉 `!tracks` 即红 | 完成 |

为什么 `33..64` 不并进来：这一段旧 `matmul` 走 `matvec` 行路，8 项一组更新与 tiled
内核的逐项累加在末位会重新结合（实测差 1 ulp）；同时 0.1.433 已测 wasm 64 行逐行内核
慢于已转置 `matvec`。所以保留三段路由：`1..32` 行内核、`33..64` 旧回退、`65+` 直读 tiled。
同会话 768x768、`no_grad`、对 `add(matmul(x, w.t()), b)` 实测（6 轮最快）：native
`65/96/128/256` 行 1.31×/1.25×/1.13×/1.07×，wasm 1.34×/1.14×/1.09×/1.16×，最大绝对差 0。
证据：`.csiv/evidence/s280-linear-tiled-rows.md`、`docs/benchmarks.md`；判据在
`ops/linear_tiled_rows_sprint280_wbtest.mbt`。

## Phase 84 — `contiguous()` 接回自动微分链路（0.1.434 / S279，src）

Issue #6（N-G12）：`contiguous()` 以前是一次不挂 parent 的裸拷贝，
`matmul(w, x.t()).transpose(0, 1).contiguous()` 在这里从 `requires_grad = true` 掉成
`false`，训练侧只能绕开它。四个存储入口本来就已分工，0.1.219 修过 `copy`、同版也让
`to` 接链路，只把 `contiguous` 留成断链；本版让它直接复用 `copy()`，不再保留第二套
拷贝逻辑。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| issue #6 五行探针 | `matmul(w, x.t()).transpose(0,1).contiguous()`：`w/x/y/yt/z` 的 `requires_grad` 逐项断言，`z.graph_size() == 5`，`sum(z).backward()` 后 `w.grad == [6,8,10,12]×3`；退回裸 `from_data` 即红 | 完成 |
| 非 1 梯度转置视图 | `x[2,3].transpose(0,1).contiguous()` 与 `wt[3,2]` 逐元素相乘后反向，`x.grad == [10,30,50,20,40,60]`；丢 parent 或转错轴即红 | 完成 |
| `no_grad` 不记录 | `no_grad(() => x.contiguous())` 的 `requires_grad` 为假且 `graph_size == 1` | 完成 |
| 独立缓冲 | 改副本不回流源；仍是独立存储 | 完成 |

`ops` 用例 483 → 487，全仓 native 1696 → 1700。文档同步 `docs/limits.md`
「副本与链路」行与 `tensor/copy_tape_sprint70_wbtest.mbt` 注释；证据见
`.csiv/evidence/s279-contiguous-grad.md`。

## Phase 83 — 多行解码也免转置：行内核改八输出一组，阈值按两后端交叉点取 32（0.1.433 / S278，src）

0.1.432 只放行单行。多行推理（`2..64`）仍回退 `matmul(x, w.t())`，每生成一批 token 都重新
物化 768x768 权重转置。直接逐行调原 `linear_row_into` 是一个负结果：单累加链只跑到预转置
`matmul` 的 0.28–0.31×，证明瓶颈在行内核而非转置。本版先把 `linear_row_into` 改成一次八个
输出行、八个独立累加器（`p` 升序单链不变，输出逐位相同），再把快路扩到 `1 <= rows <= 32`。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 行内核八输出分块 | `rows = 2,3,16,32`（`n = 13`，含八行块与 5 余数行）带 bias 与 `matmul(x,w.t())+b` 逐位相同；少累加一个输出即红 | 完成 |
| 阈值 32 两侧 | `rows = 1,32,33,64` 都与 `matmul(x,w.t())` 逐位相同；把阈值改 64 或 16 时边界语义变化可被察觉 | 完成 |
| 记录闸门不破 | `rows = 4` 且 `x`、`w` 需梯度：`y.requires_grad` 为真、`dX`/`dW` 对闭式求和逐位相同；去掉 `!tracks` 即红 | 完成 |
| 高秩输入 | `[2,3,7]` 多行输出 `[2,3,13]` 与展平 `matmul` 逐位相同 | 完成 |

取舍写进 `docs/limits.md`：wasm 64 行新路 0.84×、native 64 行仍 1.26×，阈值取两边都赢的
最大二次幂 32；`rows >= 33` 与建图时照旧回退。多行 native 对旧内联回退 2.2–15.1×、wasm
1.57–5.6×（同会话，768x768，见 `docs/benchmarks.md` 与 `.csiv/evidence/s278-linear-rows.md`）。

## Phase 82 — 真正的解码成本不在算术，在每次前向都搬一遍权重（0.1.432 / S277，src）

0.1.431 把单行 `matvec` 的内层越界检查也去掉之后，我按「下一个瓶颈」去找，量出来的却不在内核上：
`nn.Linear::apply` 一次 `[1,768]` 前向 8.64 ms，而它的乘积只要 0.11 ms。差的那 8.5 ms 是
`weight.t()`——`Tensor::t()` 走 `permute_data` 的逐元素 div/mod 换轴，物化一整张 4.7 MB 副本，
`self.weight.t()` 又写在前向里，于是**每生成一个 token 就付一次**。

这条路的价值在「下游一行不改就能吃到」：`nn.Linear::apply` 是 moonmind 解码循环里唯一的投影
入口，本版改的是它的内部路线，不是它的签名。判据也就必须是「同一个答案」而不是「更快」：

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 转置本身提速 | 与手写转置逐位相同，四种非整除尺寸 + 转两次回原样；分块下标改成原地不动即红 | 完成（3.62 -> 1.77 ms） |
| 不复制权重的入口 | 与 `matmul(x, w.t())` 逐位相同（最大绝对差 `0`）；行内积丢一项即红 | 完成（0.266 ms，34.8x） |
| 记录时不丢 tape | 单行 + `requires_grad` 权重：`y.requires_grad` 必须为真、`dW == x` 逐行；去掉记录闸门即红 | 完成 |
| 推理路线被真的走到 | `no_grad` 里一次默认 `Linear` 与梯度开着时逐位相同，且 `requires_grad` 为假 | 完成 |

留一条明确的边界（已进 `docs/limits.md`）：**记录开着时仍要物化转置**（2.74 ms）。快路的前提是
「这次调用不建图」，因为 tape 上记的是 `matmul` 节点的反向，换成自写内核就得自己写一个反向节点。
真要连训练期也省掉，下一步是把 `linear_transposed` 做成一个带独立反向的图节点——那是 Phase 级
改动，这版不做。**（0.1.438 / S283 已完成，见 Phase 88。）**

## Phase 79 — 0 长度是形状，以及「为什么这版没有性能」（0.1.429 / S274，src）

0.1.428 把 `m = 1` 推到带宽天花板的 90% 之后，剩下的量产形状是 `m >= 65` 的 tiled 内核。
上一版记的「1.8–2.6 GFLOP/s」其实混了内存受限的形状：内核本体在同机实测是
`4.1–6.6 GFLOP/s`，`m` 小、`n*k` 大时才是被权重读卡住的那一头。本版先量两条备选：

- 8x4 tile（同一份循环体，临时探针 `_probe_tile`）：窄 `n` 赢 1.22×、`m = 64` 方形赢 1.14×，
  方形 `[128,768]` 打平，`[128,128]`（全 L2 内）与 `[256,784]` 更慢——**没有普适解**。
  机理上说得通：八行一组把 16 个累加器变 32 个，寄存器压力把「`btd` 行更靠得近」的
  收益吃掉，而小 `n*k` 的工作集本来就在 L1，多出来的无非是更长的循环体。
- `Array[Float]` 存权重（`_probe_f32`）：字节减半、速度 `0.79×`。N-G11 说「f32 **计算**
  不赚」，这条补的是另一半：**f32 存贮也不赚**，差距全在逐元素 widen 上。

于是本版不发性能数字，改收清单最后的两个 P3：`causal_mask` / `causal_forbid_mask` 的
`0` 长度从拒绝变成同形状空掩码（N-G9），`sort` 的 eager/graph 成本差异写进文档（N-G10）。
0.1.407 那条拒绝的理由是「空掩码静默遮蔽每个 key」，它在 `T > 0` 时并不成立——那种情况
形状先对不上，这正是当初判断错的地方。

判据：`s253` / `s259` 两条用例改写成「`0` 给空形状、负数仍拒」，全仓
1674（默认 wasm-gc）/ 1675（native）全绿。

## Phase 78 — 把「带宽受限」当真：八行流水线 + 小 `m` 共享一遍权重（0.1.428 / S273，src）

0.1.425 的结语是「已走掉单线程流式带宽的 82%」，那句读起来像收工，其实只说明了**剩下的 18% 与
另一条被同一次测量捎带出来的成本都还没量**。本版先是把上限重新量准：同机纯 `Σ` 扫描单累加链只有
16.7 GB/s，四路累加器是 24.7 GB/s —— 0.1.425 拿来当分母的 11.0 GB/s 是单链扫描的数字，
分母本身就偏小。然后两处改动都在这条分母下被检验。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 八行权重一组进流水线 | 新用例 `k = 11`：与测试里手写的 `p` 升序求和**逐位相等**；块内相邻行串位、块步长 8→7、余数步长 1→2 三种破坏各杀 | 完成 |
| 单行形状到天花板 | `[1,768] @ [768,768]` 0.4346 → 0.2109 ms = 22.3 GB/s，是四路累加器扫描（24.7 GB/s）的 90% | 完成 |
| 小 `m` 不付固定成本 | 新用例 `m = 64` 与 64 次 `[1, k]` 调用逐位相等（非精确二进制数据，阈值 64→63 即红在最后一位）；`m = 65` 与行路差 < 1e-12 | 完成 |
| 批量路径同规则 | 新用例 `[2, 2, 3] @ [3, 2]`：每批落在自己的偏移；批量输出/输入偏移各一条破坏都杀 | 完成 |
| 反向不跟着换 | 新用例多行双向反向，梯度取 `(2,3)/(1,-2)`；反向仍走 tiled，`docs/limits.md` §4 记下「同形状前向与反向不共用路线」 | 完成 |

两条方法论记录：

- **「已到 82%」这个结论依赖分母。** 分母（纯扫描的带宽）用一条累加链测出来是 16.7 GB/s，用四路是
  24.7 GB/s，差 48%。同一个数字在两个分母下分别是「82%，快到头了」与「68%，还有三成」——先量分母，
  再宣布上限。
- **「小形状慢」要先分清是固定成本还是比例成本。** tiled 内核在 `m = 2` 与 `m = 8` 上花掉几乎一样的
  4.6/5.5 ms，这个形状本身就是证据：慢的不是每行的活，是那份摊不薄的转置。于是修法不是调内核，
  而是换路由。

## Phase 77 — dtype 是存贮位宽，不是内核位宽（0.1.427 / S272，src）

收件箱 #3（N-G11）是下游用两条路撞出来的同一件事：`DType` 枚举齐全、`from_data(dtype=)` 也能用，
但换 `f32` 不省时间（n=256 同规模 matmul 实测 f32 2662→3115，ms 级反而慢 17%）。根因不是哪一行的
bug——`Tensor.data` 就是 `Array[Double]`，所有内核在 f64 里算，`dtype` 只在写回时经
`DType::cast_value` 舍入一次。这是设计选择（一份内核服务全部精度，见 `docs/architecture.md` §2），
但使用文档没有一句明说，于是「f32 应该更快」的预期落空后只能靠读内核确认。
issue 的建议也正是「文档层面先写明」。本版把这句话写成可被断言复核的边界，而不是补一段注意事项。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| f32 存贮是 f32 舍入后的 double | 新用例 1：`f32` 存 `0.1` 等于 `F32.cast_value(0.1)` 且 `!= 0.1`；`f64` 存 `0.1` 逐位相等 | 完成 |
| 内核在 f64 里累加、写回舍入一次 | 新用例 2：`[4,3] @ [3,4]`，每行 `1 + 2⁻²⁴ + 2⁻²⁴` → `1 + 2⁻²³`；逐步 f32 舍入会得 `1.0`（用例同时断言该支确实为 `1.0` 且两者不等） | 完成 |
| f32 与 f64 走同一条内核 | 新用例 3：`f32` 结果逐元素等于 `f64` 结果再 `cast_value`；反向 `dX` 每行等于 `W` 各行在 f64 里的和（梯度缓冲不按父 dtype 舍入） | 完成 |
| 文档不再沉默 | `core/dtype.mbt` 注释、`docs/limits.md` §1 新行、`docs/usage.md` §2 提示、`docs/architecture.md` 设计要点补「代价写在明处」 | 完成 |
| 用例有牙 | 定向破坏把 `F32` 舍入改成恒等 → 新用例在存贮断言与 matmul 探针处都红，恢复后 458/458 | 完成 |
| 收件箱回执草稿 | `.csiv/upstream/replies/i-3.md`（`fixedIn=0.1.427` + 验证命令）；`--submit` 才公开评论 | 完成 |

两条方法论记录：

- **「不是 bug 的设计选择」更需要可执行判据。** 只加一段「注意 f32 不加速」的文档，下一个人仍可以
  删掉它、或把它改成过时的说法而不被任何人发现；把它挂在三条断言上，文档说的与代码做的就被同一条
  测试绑在一起——改内核位宽会让 ② 的答案从 `1 + 2⁻²³` 变回 `1.0`，用例立刻红，提醒改文档。
- **选探针要选「两种实现数学上必不同」的那种。** `1 + 2⁻²⁴ + 2⁻²⁴` 在 f64 累加下是 1 之后的下一个
  f32，在 f32 逐步舍入下是 1.0——差值不是浮点噪声，是舍入顺序的一整个 ulp；换成一般随机数，两条路线
  差在 1e-16 量级，既断言不了也不可读。

**退出**：`moon test --target native -p ops` 458/458；全仓 native 1668/1668；`moon fmt --check`
（根与 `testing/`）rc=0；README 同步无漂移；bump 前 quality-only 全绿。

## Phase 76 — 手动钉有三处，谁对谁（0.1.426 / S271，perf/gate + CSIV 流程）

0.1.424 把 `walkzzz/mtest` 钉从 0.1.90 升到 0.1.91 时留了一条 minor：`testingPin` 只核主模块
版本钉，mtest 钉是三处手写（`testing/moon.mod`、`tools/mtest.mjs`、`docs/mtest.md`），没人核。
本版把这条 minor 收掉，并按 `csiv-runtime`（2.9.6）技能口径跑一轮开工 / 收工：先
`upstream watch`（上游最新才动手），`inbox list` 的 2 条 open issue 用 `inbox triage` 给出处置并落账。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| mtest 钉三方一致 | `check_release_ready.mjs` 的 `mtestPinProblem()`：`testing/moon.mod` 权威 ↔ `tools/mtest.mjs` 的 `MTEST_PIN` ↔ `docs/mtest.md` 的「当前 mtest 钉」行；`facts.mtestPin = {pin: "0.1.91", toolsPin: "0.1.91", docPin: "0.1.91", ok: true}` | 完成 |
| 三态自检 | `--self-test` 新增 `mtestPin`：good（无问题）/ toolsStale（`MTEST_PIN=walkzzz/mtest@0.1.90` 被点名）/ docMissing（`docs/mtest.md 缺少` 被点名） | 完成 |
| 运行期先拦一次 | `tools/mtest.mjs` 启动核对 `testing/moon.mod` 含 `"${MTEST_PIN}"`；把 `MTEST_PIN` 改 0.1.90 后 `node tools/mtest.mjs` rc=1 且 `check_release_ready` rc=1 | 完成 |
| 文档漂移也拦 | 把 docs 的当前 mtest 钉行改成 0.1.90 → `check_release_ready` rc=1；复原后 rc=0 | 完成 |
| 上游声明入仓 | `assets/upstream.json`：`torch` → `.` @ `origin/main`；`csiv upstream watch --project .` PASS（不再要 `--repo`） | 完成 |
| 收件箱不悬着 | `csiv inbox list` 2 条 open issue（#3 N-G11、#2 N-G7）→ `inbox triage` 落账 `.csiv/upstream/ledger.jsonl` + 分诊计划（route: clarify，待提复现问题） | 完成 |
| 本地 tag 撞名修复 | 本地 `v0.1.205` 原指 `0b22de6`、远端指 `536194b`，`git fetch --prune --tags` rc=1；对齐远端后 rc=0 | 完成 |
| 文档同步 | `docs/mtest.md`「钉与门禁的关系」加锚点行与流程；`docs/ci.md` 的发布元数据行与 `check_release_ready` 行同步 | 完成 |

三条方法论记录：

- **手动钉的代价是三处手写，回报是能一句话说清谁错。** 报错分别点名
  `MTEST_PIN=walkzzz/mtest@0.1.90` 与 `docs/mtest.md 的当前 mtest 钉 0.1.90`，读的人不用去比对三份文件；
  权威源只有一个（`testing/moon.mod`），其余两处是被核对方，不是第二事实源。
- **开工的第一步自己也会被环境挡住。** `upstream watch` 报 `fetch-failed` 不是上游坏了，是本地
  同名 tag `v0.1.205` 与远端指向不同提交让 `git fetch --tags` rc=1；先把本地对齐远端再 watch，
  而不是给 watch 加 `--no-fetch` 绕过去——绕过只会让"最新"变成没看过。
- **「没查最新版」要写在边界里。** 本门只核三处手写钉互相一致，不查注册表有没有 0.1.92；
  把网络查询塞进发布门会让离线/无网环境判红，升钉仍是显式动作（先跑 `node tools/mtest.mjs`）。

**退出**：bump 前 quality-only 本地镜像全绿；`node tools/mtest.mjs` 28/28；
`check_release_ready --self-test` `ok: true`；主模块源码零改动（只动 tools / scripts / docs /
assets/upstream.json / .csiv/upstream）。

## Phase 75 — 只有一行的那次乘法（0.1.425 / S270，src）

解码一个 token 时，每个投影的左边都只有一行：`[1, K] @ [K, N]`。通用 tiled 内核为批量与训练
（`m` 是几十几百）设计：先把右操作数转置成顺排副本，好让左右两侧都沿连续行行走，代价由 `m` 摊。
`m = 1` 时这份 `K * N` 拷贝（768² 权重 4.7 MB）**一次也摊不掉**，它纯粹是要付的过路费 —— 而且
每次调用都要再付一遍。

本版把 `m == 1` 拆出一条不建副本的路：右操作数按它自己的行顺序读，累加器留在一条连续输出行里
（`matvec_into`）；反向的 `dA` 按 `b` 的行做点积（`row_dots_into`），`dB` 是一行乘一行，写成外积。
批量路径的 `m == 1` 也不再分配那个转置 scratch。

判据分两层：正确性靠**与通用内核逐元素比对**（同一行喂成 `m = 2`，第 0 行仍由 tiled 内核算），
收益靠探针实测 —— 后者不是断言，所以它在证据里，不在用例里。

| 条目 | 判据 | 状态 |
|---|---|---|
| `[1,768] @ [768,768]` | 5.85 ms → 0.52 ms（11.2×），9.0 GB/s | 完成 |
| `[1,1024] @ [1024,1024]` | 14.65 ms → 1.10 ms（13.3×） | 完成 |
| 非 `m = 1` 的形状 | 不变（`[8,768]`、`[128,784]` 都在噪声内） | 完成 |
| 剩余空间 | 已到单线程流式带宽的 82%（同轮纯扫描 11.0 GB/s）→ 再快需 SIMD 或 `f32` 存贮 | 记录在案 |
| 定向破坏 | 9 处 9 杀、无 `PATCH-MISS`、无存活 | 完成 |

## Phase 74 — 钉住的东西自己不会跟上（0.1.424 / S269，perf/gate）

外部测试套件的版本是一个**钉**：`testing/moon.mod` 里那行 `walkzzz/mtest@x.y.z`。它不像
`walkzzz/torch@…` 那样会被 `bump_version.mjs` 对齐，也没有任何门禁看着它——上游发布 0.1.91
之后，这边仍钉 0.1.90，CI 照样全绿。

本版只做一件事：升钉，并且**先用新版本跑一遍再升**。判据不是「注册表说 success」，而是
`node tools/mtest.mjs` 的 `total=28 passed=28` 加 manifest 指纹不变——注册表的 success 只保证
它自己能编译，不保证 MTorch 的公开 API 仍被它认得。

| 条目 | 判据 | 状态 |
|---|---|---|
| 升钉前先跑 | 0.1.91 下 `total=28 passed=28`、manifest `shape=[2, 2] lr=0.1 grad=on registered=0` | 完成 |
| 六处同钉 | `testing/moon.mod` + `docs/mtest.md` 五处 + `tools/mtest.mjs` 当前钉一处 | 完成 |
| 历史不动 | `release-tags.md` 的 0.1.416 行、`roadmap.md` 的 Phase 71、`tools/mtest.mjs` 里讲 0.1.90 编译器限制的注释 | 完成 |
| 盲区留档 | `check_release_ready` 只核 torch 钉、不核 mtest 钉 → 登记为 minor，`mtestPinProblem()` 留作下一版 | 完成 |

## Phase 73 — 名字要由拥有它的那一层给（0.1.423 / S268，G13 + G06）

训练产物此前只有 JSON 字符串：`save_parameters` 按 `parameters()` 的位置存，键是一个序号，模型里
插一层就全部错位；真模型几十 MB，字符串也装不下。两者是同一个问题的两面——**落盘的东西必须有名字、
必须是字节**——所以一版收。

名字放不进自由函数的理由是结构性的：一个平坦的 `Array[Tensor]` 分不清两个 `Linear` 的 `weight`。
只有容器知道自己拥有孩子，也就只有它能拼出 `0.weight`。这正是它进 `Module` trait、而不是写成
`nn/named.mbt` 里一个遍历函数的原因；代价是 MoonBit trait 没有默认实现，26 个实现都要自己声明。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 键是路径 | `Sequential[Linear, ReLU, Linear]` → `["0.weight","0.bias","2.weight","2.bias"]`；`ModuleList` 同；`MultiheadAttention` → `q_proj.weight`…；无偏置的 `Linear` 只有一个键 | 完成 |
| 说谎的模块被拒 | 两个同名 → `names two parameters 'w' (slots 0 and 1)`；名字少一个 → `reports 1 parameter names for 2 parameters`；空名 → `leaves parameter 0 unnamed` | 完成 |
| 按名装载与顺序无关 | 条目倒序传入仍落在正确槽位；缺名 / 多名 / 重名 / 形状不符各报一句，且失败后活张量未被写入 | 完成 |
| dtype 转换 | 1e-46（f64 正常、f32 下溢为 0）装进 `f32` 参数后落地 0.0，而 0.5 不变 | 完成 |
| 二进制往返 | 28 字节头部 + f64 数据；秩 0、NaN、`-0.0`、CUDA 序号、`requires_grad`、名字逐位往返；再编码与首次编码逐字节相同 | 完成 |
| 损坏的载荷 | 短于魔数 / 魔数不符 / 版本不符 / 负 rank / 形状段不够 / 多一个尾字节 / 名字非 UTF-8 各报自己的那句 | 完成 |

定向破坏 13 处全杀（无等价变异）：dtype 标签混用、整数读取少一个字节、`numel` 从 0 起、CUDA 序号
被清零、`requires_grad` 读反、魔数永不比较、尾字节容忍、路径前缀被去掉、重名检查被关掉、装载不转
dtype、形状检查被关掉、状态版本检查被关掉、尾字节检查写反。

## Phase 72 — 属性带的是上界，不是形状（0.1.422 / S267，G12 第六切片）

`G12` 剩下的四个算子分两种：`cumsum` / `one_hot` 只是「再进一个节点」，`Nonzero` 则要一个新机制
（输出宽度由数据决定，节点形状必须在前进前声明）。这一版先收前两个，把机制问题留给 0.1.423。

两个算子各带一个属性，理由是同一个：**它没有第二个操作数**。`cumsum` 的轴只可能是属性，
`one_hot` 的类数也只能是属性——输入里是下标，不是词表。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `cumsum` 逐轴与逐位 | `[[1,2,3],[4,5,6]]` 轴 1 → `[[1,3,6],[4,9,15]]`、轴 0 → `[[1,2,3],[5,7,9]]`；`dim=-1` 与省略属性（默认 `-1`）都与轴 1 逐位相同；与 `@ops.cumsum` 逐位相同 | 完成 |
| `cumsum` 拒绝面 | rank 0 → `cumsum needs at least one axis`（轴 0 属性同句）；轴 2 对 rank 2 → `out of range for rank 2`；`0.5` → `cumsum dim must be an integer, got 0.5` | 完成 |
| `one_hot` 追加类轴 | `[2]` 下标 `[0,2]`、`num_classes=3` → `[2,3]`，`(0,0)=1`/`(1,2)=1`；`[2,2]` 下标 → `[2,2,3]`，四格手算值；与 `@ops.one_hot` 逐位相同 | 完成 |
| `one_hot` 拒绝面 | `num_classes = 0` / `-1` → `needs a positive num_classes`；`2.5` → `must be an integer`；下标 `3` 越界 → 执行期 `IndexOutOfBounds`；浮点下标 → 执行期 `DTypeMismatch` | 完成 |
| 词汇表与子集 | `OpKind` 59 → 61、wasm 声明 50 → 52、排除仍 9；拼写清单 61 条无重复、只含 `a-z0-9_`；`op_coverage` 对两个新节点各建一张图并真跑 | 完成 |

三条方法论记录：

- **属性可以承载「上界」，但不能承载「实际形状」。** `one_hot` 的 `num_classes` 是上界，形状在
  前进前就完全确定，所以它是属性而不是运行时值；`Nonzero` 的输出宽度等于非零个数，那是**数据**
  决定的形状，属性给不了——这正是 `Nonzero` 要等一版的原因。把这两类混在同一个机制里，会让
  「图上声明形状」这条契约失效。
- **「形状不变」也要写一条判据。** `cumsum` 的规则是恒等映射，看起来没有可错的；但默认轴
  `-1` 与显式轴 `1` 是两套口径，任何一处写反都不会改尺寸，只会改值。所以用例同时钉值、钉默认轴、
  钉与 eager 逐位相同。
- **越界值绝不能靠形状推断拦。** `one_hot` 的下标 `3` 在 `num_classes=3` 下是一张形状完全合法
  的图，只有执行时才知道数据坏了。把它放进形状规则会得到「同一张图，装文档时拒、跑起来不拒」
  的两套口径。

**退出**：`ir` 232 → 234、全仓 1640 → 1642；`OpKind` 词汇表 59 → 61、wasm 声明 50 → 52；`ops`
99 个公开函数不变（本版没有新算子，只有新节点）。

## Phase 71 — 卷积少一维，不是另一套循环（0.1.421 / S266，G11 收口）

`G11` 只剩两项，都在这版：`conv1d` 与 `group_norm`。到这里 `norm` / `conv1d` / `group_norm` 三项
全部落地，G11 清单清空。

两项都没有写第二套循环，这是本版的主要判断：

- `conv1d` = 「`L` 轴先 `pad`，再看作 `[N, C, 1, L']` 交给 `conv2d`」。`conv2d` 的 `padding` 对 `H`
  与 `W` **同时**生效，直接透传会把唯一的行也撑开（`out_h = 2p + 1`），所以补齐必须单独做；
- `group_norm` = 「`[N*G, (C/G)*rest]` 上逐行归一化」。每一步都是已有且各自带反向的算子，
  没有手写反向可以漂。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `conv1d` 前向 | `x=[1..5]`、`w=[1,0,-1]` → `[-2,-2,-2]`；`padding=1` → 末位 `4`；`padding=2` 形状 `[1,1,7]` 且首元素 `-1`（补边只落在 `L`，没落在 `H`） | 完成 |
| `conv1d` 通道与偏置 | 双通道 + `bias=0.5` → `[23.5, 35.5, 47.5]` | 完成 |
| `conv1d` 反向 | `dW=[6,9,12]`、`dB=3`、`dX=[1,1,0,-1,-1]`；带 `padding=1` 时 `dX=[1,0,0,0,-1]`（补出来的位置没有梯度）、`dW=[10,15,14]` | 完成 |
| `conv1d` 拒绝面 | 秩不是 3、`stride=0`、`padding=-1`、核比补过的输入长、通道不一致 —— 五句各报 `conv1d` 自己的名字 | 完成 |
| `group_norm` 分组 | `[1,4,2]`、`G=2`、`eps=0` 的八个值（含 `-1.4142135623730951` 与 `0.816496580927726`）；`G=1` 时首元素 `-0.9701425…`（≠ 分组值），防「`num_groups` 被忽略」 | 完成 |
| `group_norm` 仿射 | `gamma=[1,2,3,4]`、`beta=[0,1,0,-1]`：`c1` 第二格 `1.0`、`c2` 首格 `-4.898979485566356`、`c3` 第二格 `2.265986323710904` | 完成 |
| `group_norm` 反向 | 两组 `grad_x` 各自求和 `~0`（`1e-12`）；`dB` 每通道 `2`；`dGamma` 按通道 —— `c0`/`c1` 为 `0`，`c2 = -1.632993161855452`、`c3 = +1.632993161855452`（两通道在组级别相消） | 完成 |
| `group_norm` 与 `layer_norm` 交叉 | rank 2 + `G=1` 时两个入口逐元素一致（`1e-12`）：谁改了 `eps` 位置或方差口径，这里先红 | 完成 |

三条方法论记录：

- **「少一维」不该变成第二套循环。** 一维卷积与二维卷积只差一根轴，而 `conv2d` 已经带着通道
  判据、输出元素数的 `Int64` 越限守卫与反向。把 `L` 轴单独补齐再复用 `conv2d`，拿到的是同一
  份守卫；自己再写一遍 1-D 循环，拿到的是第二份可能漂的守卫，和第二个需要对齐的输出上限判据。
- **`group_norm` 唯一会静默错的地方是仿射的宽化。** `gamma` 是 `[C]`，尾轴对齐意味着它在 rank 3
  上会去对 `L`（报形状错），在 rank 2 上却**恰好算对**。所以 `gamma` / `beta` 一律摊成
  `[1, C, 1, ...]`，判据也给了 rank 3 的三格手算值 —— 只给 rank 2 的话，写错宽化的实现照样全绿。
- **「组内和为零」不等于「每通道为零」。** `dGamma` 是逐通道的 `Σ normed`：`c2` 拿到 `-1.6329…`、
  `c3` 拿到 `+1.6329…`，只有组级别才相消。断言写成「每通道都是 0」时，红的是**对的**实现 ——
  这条记录留给下一个把 `dGamma` 和 `dB` 混起来的人。

**退出**：`ops` 376 → 385、全仓 1631 → 1640；`ops` 公开函数 97 → 99；图词汇表 59 / wasm 50 不变
（两项都没进 `ir`，下一切片在 G12 里排）。

## Phase 70 — 范数是一个归约，不是一个算子（0.1.420 / S265，G11 `norm`）

`G11` 剩下的三项里 `norm` 最小，也最缺：`layer_norm` / `batch_norm` 把 L2 范数藏在层里，
但没有任何入口能问「这一行有多长」。下游的梯度裁剪、权重衰减记账、余弦相似度、单位化都在
手写 `sqrt(sum(x*x))`，而手写在全零行上给 `0/0 = NaN` —— 一个 NaN 会被 `clip_grad_norm`
摊到每个参数上。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `p = 2` 精确 | `norm([[3,4],[0,0]])` → `[5, 0]`，`5.0` **逐位相等**（走 `sqrt`，不是 `pow(s, 0.5)`） | 完成 |
| `p = 2` 全零行 | 梯度 `[0, 0]` 而不是 `0/0`；同一用例里另两格 `0.6` / `0.8` 钉住正常行 | 完成 |
| `p = 1` 与 `abs` 分道 | `norm(p=1)` 的零元素梯度 `0`、`abs` 在同一点给 `1`；`[-3,4]` → 7、梯度 `[-1,1]` | 完成 |
| `p = inf` 平局 | `[3,-3,1]` → 3，梯度 `[0.5, -0.5, 0]`（与 `maximum` 的「对半分」同一条规矩）；无平局 `[2,-5,1]` → 5、梯度 `[0,-1,0]` | 完成 |
| 有限 `p > 1` | `p = 3`：`[2,2]` → `16^(1/3) = 2.5198420997897464`，梯度 `2^(-2/3) = 0.6299605249474366` | 完成 |
| 单轴归约 | `[2,3]` 按行 → `[3, 5]`；`dim = -1` 与 `dim = 1` 同值；`keepdim` 给 `[2,1]`；按列 → `[sqrt(10), 2, sqrt(20)]` | 完成 |
| 拒绝面 | `p ∈ {0.5, 0, -1, -inf}` → `norm p must be at least 1`；`p = NaN` 单独一句；`p = inf` 空轴拒绝；秩 0 走 `resolve_dim`；bool 拒绝 | 完成 |
| NaN 行 | `[[NaN,1],[3,4]]` → `[NaN, 5]`，NaN 行梯度 `[0,0]`、另一行照常；`p = inf` 也 NaN 穿出 | 完成 |

三条方法论记录：

- **全零行的梯度是 `norm` 自己写的理由。** 组合式实现 `sqrt(sum_dim(x*x))` 在 `x = 0` 处是
  `0 * inf`，给出 NaN；torch 给 0，这一版也给 0。`p = 2` 不复用 `sum_dim` 就是为了这一个值 ——
  少写二十行循环换来的是下游每次裁剪都要 `nan_to_num`。
- **空轴的不对称不是新规矩，是跟着 `sum` 与 `max` 走。** 有限 `p` 对空集求和是 `0`（范数 0），
  `p = inf` 求空集的最大值无定义，拒绝。两条各一句话说得清，所以不硬凑成一个数。
- **平局规则要沿用包里已有的那条。** `maximum` / `minimum` 早写明「平局两边各拿一半、NaN 进值槽」；
  `p = inf` 的平局若给第一个最大值全拿，`[3,-3]` 与 `[-3,3]` 就会得到不同梯度 —— 答案取决于存储顺序。
- **「逐位相等」这个判据抓的是组合式实现，不是 `pow`。** 定向破坏里把 `sqrt` 换成 `pow_kernel(s, 0.5)`
  在默认目标上 **SURVIVED**：`fast_pow(25.0, 0.5)` 也正好是 `5.0`，对这个输入两者等价；
  换成 `exp(0.5 * fast_ln(s))` 立刻 **3 红**。所以这条断言的价值要写成「它挡住的是
  `exp/ln` 这种组合式写法」，不能说成「它证明了必须用 `sqrt`」——把等价变异说成漏网之鱼，
  下一个人会去加一条永远不可能红的断言。

**退出**：`ops` 369 → 376、全仓 1624 → 1631；`ops` 公开函数 96 → 97；图词汇表 59 / wasm 50 不变
（`Norm` 进图要一条带 `p` 属性的形状规则与四处计数同步，留下一版）。

## Phase 69 — 六个一元算子，三条判据在里面（0.1.419 / S264，G11 第一批）

`G11` 剩余九项里，`floor` / `ceil` / `round` / `sin` / `cos` / `erf` 都不需要轴、批次或归约，
一版装得下；`norm` / `group_norm` / `conv1d` 各要自己的形状规则，留到下一批。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `floor` / `ceil` 半开区间 | `[-0.5, 0.5, 2.7, -2.7]` → `[-1,0,2,-3]` / `[0,1,3,-2]`；整数不动；NaN 与 ±inf 穿出 | 完成 |
| `round` 是半到偶 | `0.5→0`、`1.5→2`、`2.5→2`、`3.5→4`、`-0.5→0`、`-1.5→-2`、`-2.5→-2`；并断言 `@math.round(2.5)==3` 以示两条口径不同 | 完成 |
| 舍入算子梯度为 0 | `floor` / `ceil` / `round` 各回传 `[0,0,0]`，不是拒绝 | 完成 |
| `sin` / `cos` 是弧度 | `sin(π/2)=1`、`cos(π)=-1`；`sin'=cos`（在 0 处 1）、`cos'=-sin`（在 π/2 处 −1） | 完成 |
| `erf` 参考值 | `0.5/1/2/3` 与 SciPy 参考差 ≤ `1.5e-7`；`erf(0)` 恰为 0；`±inf → ±1` | 完成 |
| `erf` 梯度 | `2/sqrt(π)=1.1283791671`、`e^-1` 那点 `0.4151074974`（阈值 `3e-7`，见下） | 完成 |
| bool 拒 / 空进空出 | 六个入口各报自己的名字；`[0]` 空张量给 `[0]` 空输出 | 完成 |

三条方法论记录：

- **判据的阈值要写清它是谁的误差。** `erf` 的梯度用例首轮把阈值写成 `1e-12`，实测差 `2.8e-8` ——
  不是内核算错，而是默认测试目标是 `wasm-gc`，梯度里的 `exp_kernel` 在那是 `approx_exp`
  （相对误差 `1.2e-7`），native 才走 `libm`。阈值改成 `3e-7` 并把「这是 `exp_kernel` 的分派误差」写进注释；
  在这个量级上，写错符号、丢掉 `-x*x`、漏掉 `2/sqrt(π)` 都是 `1e-1` 级，判据毫发无损。
- **拟合式在整数点上要单独定义，而不是靠拟合碰巧命中。** `erf(0)` 用 A&S 多项式算出来是 `1e-9`
  而不是 `0`（系数是拟合出来的，常数项 `a1` 与 `1` 不精确抵消）。加一条 `x == 0.0` 直通 ——
  判据「`erf(0)` 恰为 0」才成立，否则这条断言只能放宽成一个 `1e-8` 的容差，把真错也放进来。
- **平台函数的口径可以先量再抄。** `@math.round(2.5)` 是 `3`（半远离零），`torch.round(2.5)` 是 `2`（半到偶）。
  用例把两个值都写死，于是「照抄平台实现」与「实现对了但没理解 tie 规则」这两件事在测试里分开。

**退出**：`ops` 362 → 369、全仓 1617 → 1624；`ops` 公开函数 90 → 96；图词汇表 59 / wasm 50 不变
（这一批只做 eager，接线是下一批的事）。

## Phase 68 — 形状能算的才进图（0.1.417 / S263，G12 第五切片）

上一版补了四个 eager 算子，其中只有 `index_select` 能进图：`nonzero` 的输出**宽度**由数据
决定，而 `OpKind` 的节点形状必须在前进之前声明。这一版把能算的那条接上，把不能算的那条
写成阻塞而不是留一行 TODO。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 拼写出入 | `OpKind::to_str` 与 `parse` 同一张表；文档里出现 `"index_select"` | 完成 |
| 形状：被选轴换成索引长度 | `[2,3]` 轴 1 配长度 4 → `[2,4]`；轴 0 配长度 5 → `[5,3]` | 完成 |
| 负轴 | `-1` 在 rank 2 上等于轴 1（`dim_of` 既有口径） | 完成 |
| rank-0 数据拒 | `index_select needs at least one axis` | 完成 |
| rank-2 索引拒 | `index_select expects a rank-1 index tensor, got rank 2` | 完成 |
| 轴越界 | `dimension 2 out of range for rank 2`（`dim_of` 的通用句子） | 完成 |
| 图上与 eager 逐位相同 | 轴 0 / 轴 1 / 负轴三组，索引各自落在本轴轴长之内 | 完成 |
| 声明与推断不一致 | 声明 `[2,3]` 而推断为 `[2,2]` → `ShapeMismatch` | 完成 |
| 越界索引在执行时拒 | `IndexOutOfBounds: index_select index 5 outside [0, 2) on axis 1` | 完成 |
| 文档往返 + 后端声明 | 读回来的图再跑逐位相同；wasm 声明该算子 | 完成 |

三条方法论记录：

- **「没接线」要写成阻塞，不写成待办。** `Nonzero` 的缺席不是漏做：`[count, rank]` 里的
  `count` 在声明那一刻不存在，任何「先声明后执行」的契约都装不下它。把这条理由写进文档与
  台账，比在路线图上留一行 `TODO: nonzero` 有用——后者下一个人会当成「补个 match 臂就好」。
- **计数断言是最好的同步机制，也最容易被当成噪声。** 加一个变体，`58` 会在四处同时红
  （`op_spelling` 的长度断言、`backend_contract` 的两组数字、`wasm_subset` 的 `claimed`）。
  这不是噪声：它逼你回答「wasm 到底声明不声明这个算子」，而答案只能是一个。
- **等价变异要说出理由，不能只说「杀不掉」。** M1 把片数从 `index[0]` 换成
  `index[index.length() - 1]`，两轮都活：`index.length()` 是索引张量的**秩**，而 rank ≠ 1
  在上一句已经被拒，所以执行到这里时秩恒为 1，`length() - 1 == 0`，两个表达式是同一个值。
  换成 `index[0] + 1` 就立刻四条红——判据不是「有没有变异」，是「变异有没有改变语义」。

**退出**：`ir` 226 → 232；全仓 1617（`ops` 362 不变，`testing/` 独立模块另计）；图词汇表
58 → 59、wasm 声明 49 → 50、排除仍 9（理由仍 6 条）。

## Phase 67 — 框架进来了，主模块不动（0.1.416 / S262，mtest 接入）

诉求一句话：「请你使用测试框架」——把刚在另一台机器发布出去的 `walkzzz/mtest@0.1.90` 接进
torch.mbt 的验证链。难点不在写用例，而在**接进去的方式**：mtest 目前只能 native 编译
（模块级依赖 `hongweifei/lua`，自测包又用 `fs`/`process`），而 `walkzzz/torch` 要覆盖
wasm / wasm-gc / js 三个目标。直接 `moon add walkzzz/mtest` 会把那三个目标和四目标 CI 门禁
一起弄红。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 主模块 `moon.mod` 零改动 | 根目录 `moon check --deny-warn --target {native,wasm,wasm-gc,js}` 仍绿；`moon.mod` diff 为空 | 完成 |
| 独立模块 `testing/` | `walkzzz/torch.testing`（`preferred_target = "native"`），依赖 `walkzzz/torch@0.1.416` + `walkzzz/mtest@0.1.90` | 完成 |
| 临时 workspace 联本地源码 | `tools/mtest.mjs` 写 `moon.work`（成员 `.` + `./testing`），`testing/` 里的 `walkzzz/torch` 解析到本地主模块而非注册表快照 | 完成 |
| 跑完必删 `moon.work` | runner 返回后 `moon.work` 不存在（`try/finally`；`.gitignore` 同时兜底） | 完成 |
| 28 条表驱动用例 | `[mtest] total=28 passed=28 failed=0`；十组：逐元素二元 5 / 一元 8 / matmul 1 / conv2d 表 3 / 归约 1 / softmax 1 / layer_norm 1 / batch_norm 1 / autograd 3 / nn 1 / 优化器表 3 | 完成 |
| 失败必须映射成 `moon test` 红 | `run_registry` 失败不抛异常；`suite_test.mbt` 断言 `summary.total == 28` 且 `summary.failed == 0`，并逐条打印 `FAIL <name> :: <message>` | 完成 |
| 指纹用例不是探针 | `manifest fingerprint` 断言 `shape=[2, 2]` / `lr=0.1` / `grad=on` / `registered=0` 四段（`check_probe_tests` 口径：只打印不断言是探针） | 完成 |
| CI 作业落地 | `.github/workflows/ci.yml` 新增 `mtest`（ubuntu-latest，`needs: quality`）：安装工具链 → `moon update` → `node tools/mtest.mjs` | 完成 |
| 文档与版本收口 | `docs/mtest.md`；README「持续集成 / 测试」两节；`docs/ci.md` 作业图与判据表；`CHANGELOG` 0.1.416 | 完成 |

三条方法论记录：

- **「接进来」的第一问是「它能编译到哪几个目标」。** 如果先写用例再看 CI，四目标门禁会在
  wasm / wasm-gc / js 上同时红，而根因（mtest 依赖 `hongweifei/lua`）跟用例一点关系都没有。
  先把 mtest 隔离在 `native` 偏好目标的嵌套模块里、主模块依赖零改动，四目标门禁天然不受影响。
- **注册表源码的语法兼容性随工具链版本变。** 本机旧 `moonc`（`2026-11-26 rc1`）把 mtest
  0.1.90 的旧式 `fn f(self : T)` 方法定义判成 4 处 Error 4021；同款 rc3（CI 装 latest）对
  未打补丁的注册表源码 `moon check --target native` 0 errors。因此 runner 不注入本地源码、
  不打补丁——最初的「拉源码 + 13 处改写」方案在工具链对齐后删掉，脚本只剩 80 行。
- **失败映射是最容易漏的一条。** mtest 自带 runner，失败只记进 `RunSummary`；不检查
  `summary.failed`，全红也会显示 `moon test` 通过。`summary.total` 也钉住：注册函数改坏
  导致一条都没登记时 `failed=0` 照样成立。

**退出**：主模块 0 文件改动；`node tools/mtest.mjs` → rc=0、`[mtest] total=28 passed=28 failed=0`、
`Total tests: 2, passed: 2, failed: 0.`；根目录 `moon test --target native` 1612/1612 不受
嵌套模块影响；`testing/` 下 `moon fmt --check` 通过；CI 作业 `mtest` 随 0.1.416 生效。

## Phase 66 — 缺的是坐标，不是排序（0.1.415 / S261，N-G6）

下游的诉求写成一句话：「`[n, e]` 掩码 → 每专家行号 → 按行取子批」。三个函数各覆盖一段，
难点不在算法——扫描一遍就是全部——而在**这套算子集合里这条链本来就拼不出来**：
`argsort` 顺序对，但它先要 `cnt`（又是一次扫描），且没有「一次排所有列」的接口；`gather`
要一张与数据同宽的索引张量；`take_rows` 只认首轴。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `nonzero` 形状与值 | `[2,3]` 掩码得 `[2,2]` 的 `I32`，坐标 `[0,1] [1,1]` | 完成 |
| `nonzero` 全零 | 得 `[0, rank]` 而非空张量，形状仍可参与运算 | 完成 |
| `nonzero` 的 NaN / -0.0 | `NaN` 计入、`-0.0` 不计：判据是「是不是零」，不是「位干不干净」 | 完成 |
| `nonzero` 读逻辑坐标 | `permute` 后的单位阵仍报 `(0,0)`、`(1,1)`；按扁平位置报告会行列互换 | 完成 |
| `nonzero` rank-0 | 拒：`nonzero needs at least one axis` | 完成 |
| `argwhere` 是别名不是第二套规则 | 与 `nonzero` 逐位相同 | 完成 |
| `nonzero_indices` 1-D 与单列 | `[0,1,1,0,1]` 得 `[1,2,4]`；`[3,1]` 单列得行号 | 完成 |
| `nonzero_indices` 更宽就拒 | `[1,2]` 报 `got rank 2 with last axis 2` | 完成 |
| `index_select` 任意轴 | `dim=1` 取 `[2,0]` 得 `[3,1,6,4]`；`dim=0` 与 `take_rows` 逐位相同 | 完成 |
| `index_select` 负下标 | `[-1,0]` 与 `[1,0]` 逐位相同 | 完成 |
| `index_select` 反向累加 | 同一行取两次，`x.grad` 首行是 `[2,2]` | 完成 |
| `index_select` 报调用方的数 | `2` 与 `-3` 各自原文报出，不报解析后的值 | 完成 |
| 下游链路对拍 | 4 行 3 专家的掩码，每列 `nonzero_indices` + `index_select` 与手扫写死的期望逐位相同 | 完成 |

两条方法论记录：

- **「拒」也是一种能力，但拒得太严会把调用方逼到无路。** 第一版 `nonzero_indices` 只收
  rank-1，结果 `narrow(mask, 1, j, 1)` 给的是 `[n,1]`（rank 2），下游没有 `squeeze` 可用——
  开发期自然红的第一条就是这个（`got rank 2`）。修法不是放松成「顺手扁平化」，而是**点名
  接受 `[n, 1]` 这一种形状**：它的非零就是行号，别的 rank-2 仍然拒。
- **别名必须有用例钉住。** `argwhere` 只是一行 `nonzero(t)`，正因为「一行」最容易被后来的
  人改出差异；逐位断言的用处不是证明今天对，而是让明天的分叉在 CI 上红。
- **变异存活要先问「是不是等价」，再问「判据是不是太弱」。** M1 把 `nonzero` 的计数从
  按 `strides` 读改成按扁平位置读，两轮都活：本仓的 `permute` / `narrow` / `expand` 全部
  **物化**（复制缓冲区、strides 恒连续），所以两种读法在同一份 `data` 上是同一个多重集。
  这是等价变异，补测试去「杀」它只会把断言写成不存在的事实。结论落在代码注释里：
  按 `strides` 读保留，理由是「带 padding 的视图出现那天仍然正确」，而不是「测试证明它对」。

**退出**：`ops` 353 → 362；全仓 1602 → 1611；图词汇表 58 与 wasm 49 / 58 不变（这一版
只补 eager 内核，`IndexSelect` / `Nonzero` 的接线与 N-G7 的 batch matmul 留给下一版）。

## Phase 65 — 并列处没有赢家（0.1.414 / S260，G11 剩余）

清单 §5 的第 ② 项是四个「下游每天都在手写」的算子。它们共同的难点不在数值，而在
**并列与边界怎么说**：平局把梯度给谁、`cumsum` 的反向是不是又一遍前缀和、`one_hot`
的小数下标该不该截断。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `maximum` 广播 | `[2,1] × [1,3] → [2,3]`，六个值逐个断言 | 完成 |
| 平局梯度各 0.5 | `a` 得 `[0.5, 2.5]`、`b` 得 `[0.5, 1.0, 1.5]`（平局 / 赢 / 输三种份额同时在场） | 完成 |
| `NaN` 向值传播 | `minimum(NaN, 2.0)` 与 `minimum(2.0, NaN)` 都给出 `NaN` | 完成 |
| `cumsum` 两轴 | `dim=-1` 得行内前缀和、`dim=0` 得列内前缀和 | 完成 |
| `cumsum` 反向是后缀和 | `ones` 种子在 `[2,3]` 上得 `[3,2,1]` 每行（前缀和会得 `[1,2,3]`） | 完成 |
| `cumsum` 轴越界 | `dim=2` 对 rank 1 报 `dimension 2 out of range for rank 1` | 完成 |
| `one_hot` 形状与值 | 秩 1 / 秩 2 各一条，类别轴追加在最后 | 完成 |
| `one_hot` 四个拒绝 | 浮点下标、越界、`num_classes=0`、`I32` 构造期截断各一条 | 完成 |

两条方法论记录：

- **平局的梯度归属必须先定，否则是两个正确答案。** 给左边会让 `maximum(a, b)` 与
  `maximum(b, a)` 在平局处给出不同梯度，而数值上前向完全一致——只有把三种份额
  （平局 0.5、赢 1.0、输 0.0）同时写进一条断言才抓得住。
- **装不响的守卫要删掉。** `one_hot` 的整性检查在 `I32` / `I64` 下标上永远不成立，
  因为 `cast_value` 在构造期就截断了；留着它等于给读者一个「已检查」的错觉。
- **判据数据要挑「两种写法不同值」的那组。** 定向破坏 M12（把类别轴偏移写成
  `i + cls * n`）在小下标上是**等价变异**：`[0,2]/3` 与 `[1,0]/2` 两组数据下两种写法
  命中同一批位置，M10 因此先是活的；换成 `[2,1]/4` 后转红。变异存活有两种，一种是
  判据太弱，一种是变异本身等价——先算一遍两种写法在这组数据上的输出，再决定加断言。

**退出**：`ops` 348 → 353；全仓 1597 → 1602；图词汇表 58 与 wasm 49 / 58 不变
（这一版只补 eager 内核，IR 接线留给下一版单独做）。

## Phase 64 — 掩码不是数（0.1.413 / S259，N-G1 / N-G2 / N-G4）

外部复验清单把三条缺陷排在第一优先，理由是它们**都不会报错**：布尔张量做算术被钳位成
0/1（`N-G4`）、因果掩码只有一种极性所以「填掉未来」得先取反（`N-G2`）、缩放只有加法没有
减法（`N-G1`）。三条合起来一句话：**掩码和数值在这条 API 上没有被区分开**。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `sub_scalar` 值与梯度 | `[1,2,3] - 1` 得 `[0,1,2]`；梯度全 1（常数不进梯度） | 完成 |
| `causal_forbid_mask` 与 `causal_mask` 逐格互补 | 九个格子逐格相加恒为 1，且图案是「上三角 = 1」 | 完成 |
| `offset` 同向平移 | `offset = s - 1` 时全 0（无屏蔽）、`causal_mask` 同参数全 1 | 完成 |
| 下游 `masked_fill` 极性 | `[2,2,3,3]` 上三角被填 `-1e9`、下三角保原值；第二组同样被填 | 完成 |
| 布尔算术具名拒绝 | 九个入口逐个断言逐字消息，前缀是调用名 | 完成 |
| 数学一元核共用泛化名 | `exp`/`log`/`abs`/`sqrt`/`pow_scalar` 报 `arithmetic ...` | 完成 |
| 拒绝的是「当数是数」 | `to_dtype(f32)` 后 `add` 得 `[2,0]` | 完成 |
| 长度守卫 | `causal_forbid_mask(0, 3)` 报 `causal_forbid_mask needs positive lengths, got 0 and 3` | 完成 |

两条方法论记录：

- **静默错值必须改成拒绝，而不是改成正确值。** 布尔加法「本当如何」没有唯一答案（有人要
  按 0/1 加、有人要逻辑或），所以正确做法是拒绝并给出迁移路径 `to_dtype(f32)`；把它改成
  「按 0/1 加但结果是 F32」只是换一种猜。
- **极性互补写成判据而不是两份图案。** 两份手写图案在 `offset` 非零时最容易漂，所以用例
  直接断言「逐格相加恒为 1」，图案只作为第二个断言留档。

**退出**：`ops` 343 → 348；全仓 1592 → 1597；图词汇表 58 不变、wasm 声明 49 / 58 不变。

## Phase 63 — 一族比较，一次广播（0.1.412 / S258，G12 第四切片）

上一版把 `equal_mask` 接进图里，这一版把剩下的四个比较补齐。五个谓词只差一个符号，
所以做法上只有一条值得写下来：**一次广播遍历 + 一个谓词参数**，而不是五个复制粘贴的循环。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 四个内核逐元素对拍 | `[3]` 上三个位置的 0/1 图案 | 完成 |
| `<=` / `>=` 不是取反 | 相等处两者都为 1（取反会给出 0） | 完成 |
| `NaN` 四向归零 | `!greater_equal` 在 `NaN` 上是 1.0、`less` 是 0.0 —— 把 `<` 写成 `!>=` 只能在这里被抓 | 完成 |
| 广播形状 | `[2,1] × [1,3] → [2,3]`，五个算子共用同一条规则 | 完成 |
| 掩码无梯度 | `requires_grad` 假、`grad_fn` 空 | 完成 |
| 符号零不进掩码 | `-0.0 == 0.0` 得 1.0 | 完成 |
| 图侧与 eager 同值 | 四个算子各建一个节点，逐元素与 `ops` 对拍 | 完成 |
| wasm 声明跟着走 | 49 / 58，排除仍 9、理由仍 6 条 | 完成 |

两条方法论记录：

- **`cmp_mask` 把五次广播收成一处，代价是错误消息要带调用方名字。** 拆成五个循环的版本
  每一份都能独立写对，但广播这件事会在某一版里漂；收成一处的版本必须把 `what` 传进
  物化消息，否则「哪个比较失败了」这句话就丢了。
- **可微的比较没有人要。** `less` 的梯度是 0 或无穷，写进自动微分带只会让 `NaN` 从
  阈值里长出来，所以掩码一律不带父节点，并且有用例钉住这件事——「没接」和「接错」在
  形状上一样。

**退出**：`ir` 225 → 226；全仓 1587 → 1592（`ops` 339 → 343）；wasm 声明 49 / 58。

## Phase 62 — 排序的两半与唯一的比较（0.1.411 / S257，G12 第三切片）

`ops.sort` 一次给出 `values` 与 `indices`，图节点只有一个输出槽。这一组的第一个决定
不是「加哪个算子」，而是**要不要让一个节点有两个输出**——不，`Graph` 的每个节点一个
槽位是形状推断与序列化的共同前提，所以排序拆两半：`Sort` 是值，`Argsort` 是下标。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 三个变体同表 | 五个投影 + `sort`/`argsort` 的 arity 1、`equal_mask` 的 arity 2 与逐元素标记 | 完成 |
| `sort` 的轴真的生效 | `dim=0` 用「每列都会变」的输入，丢属性就红 | 完成 |
| `descending` 是属性不是第二算子 | 倒序期望值逐元素；`0`/非 `0` 两点 | 完成 |
| `argsort` 与 eager 同序 | 稳定次序：相等元素保持原下标 | 完成 |
| `equal_mask` 取广播形状 | `[2,1] × [1,3] → [2,3]`，不是左操作数的 `[2,1]` | 完成 |
| `equal_mask` 的 dtype 不换 | 仍是 `F32`，与 S27 的契约一致 | 完成 |
| 轴越界的拒绝 | `sort` / `argsort` 各报 `dimension N out of range for rank R` | 完成 |
| 排除表说实话 | `sort`/`argsort` 进 `unsupported_reason`（同一句），计数 45/54、9 个排除、6 条理由 | 完成 |

两条方法论记录：

- **声明一个算子「支持」比不声明更贵。** `sort` 的形状规则完全正确，看起来和 `relu` 一样
  可以声明进 wasm 子集；但子集的含义是「有低级化实现」，声明错了不是保守，而是给下游
  一份能跑却算错的降级程序。这一版宁可让排除表从 7 变 9，也不让计数好看。
- **一个节点一个输出槽这条约束，把 eager 的返回结构压成了两个算子。** 想清楚之前，
  最容易的错法是「`sort` 顺带把下标塞进第二个输出」，那会让 `infer_shapes` 的每个位置
  都要跟着改，而收益只是少一个节点。

**退出**：`ir` 224 → 225；全仓 1586 → 1587；wasm 声明 45 / 54；五处文档计数同步。

## Phase 61 — 激活、对数概率、因果掩码与行散射进图（0.1.410 / S256，G12 第二切片）

第一切片接的六个都是「形状不动、逐元素」的，这一组里有三个带属性、一个带三操作数：
`leaky_relu` 的斜率、`log_softmax` 的轴、`tril` 的 `diagonal`、`index_add` 的轴与行列表。
判据也因此换了重心——**形状完全正确而属性被丢掉**是这一组的主要错法。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 五个投影同表 | `to_str` / `parse` / `arity` / `is_elementwise` / `is_compute_heavy`；`IndexAdd` 的 arity 是 3 | 完成 |
| `leaky_relu` 斜率是属性 | 默认 `0.01` 下负值槽必须是 1% 而不是 0（写丢属性等于退化成 `relu`）；`0.5` 再验一次 | 完成 |
| `log_softmax` 轴是属性 | `[2,3]` 上轴 0 与轴 -1 的两个结果不许相等（方阵才看不出丢属性） | 完成 |
| `tril` 是掩码不是遮值 | 逐格断言 `[2,3]`、`diagonal=0` 的 0/1 图案；`diagonal=-1` 再收一条带 | 完成 |
| `tril` 的 `diagonal` 有界 | `[2,2]` 上 `diagonal=5` 报 `tril diagonal 5 outside [-2, 2]` | 完成 |
| `index_add` 只有一轴可变 | 与 eager 逐元素对拍 + 重复下标累加（`4.0` 而不是 `1.0`） | 完成 |
| `index_add` 的秩与轴判据 | 秩不等、非散射轴不等各自点名；**散射轴上 `src` 与 `t` 不等是合法**（2 行里散 3 块） | 完成 |

三条方法论记录：

- **属性是这一组唯一会被静默丢掉的东西。** 形状不变、dtype 不变、连数值在多数输入上都对：
  `leaky_relu` 丢斜率等于 `relu`，`log_softmax` 丢轴对方阵是恒等。所以每条都要一个
  「丢属性就会红」的具体位置，而不是形状断言。
- **`index_add` 的形状规则抄错了两次。** 第一版写成 `src[axis] == t[axis]`，把 MoE 的常态
  （往 2 行里散 3 块）判成非法；`infer_shape` 与 eager 说的必须是同一句话，否则图在装载时
  被拒、eager 直接算出来，两条路各说各的。
- **`tril` 的方向被断言抓住了两次。** `diagonal=1` 对 `[2,3]` 会把第 1 行整行打开，我最初
  把断言写在那条带之外，结果「符号反了」照样绿；改成 `diagonal=-1` 并逐格断言才成立。

**退出**：`ir` 223 → 224；全仓 1585 → 1586；wasm 声明 44 / 51；五处文档计数同步。

## Phase 60 — IR 词汇表接上六个「躲不开」的算子（0.1.409 / S255，G12 第一切片）

G12 的原话是「`OpKind` 40 < `ops` 62」：`ops` 里已经正确的内核，图里写不出来，于是下游
要么绕开 IR 直接调 `ops`（丢掉规划器与跨后端一致性），要么在 IR 里用 `mul` 拼 `exp`。
本版接上解码器图上躲不开的六个：`exp` / `log` / `abs` / `sqrt` / `masked_fill` / `repeat`。
`46 < 62`，剩下的（`log_softmax` / `gelu` / `leaky_relu` / `sin` / `cos` / `masked_select` /
`sort` / `index_add` / `tril` / 比较族）留给后续切片——一版只做一组，是因为判据要逐算子对拍。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| 五个投影同表 | `to_str` / `parse` / `arity` / `is_elementwise` / `is_compute_heavy` 各写各的 `match`，漏一处编译不过 | 完成 |
| 六条执行路径与 eager 逐位相同 | 图里算出的数按元素等于 `@ops.exp` 等内核；形状对而内核错（`Log` 接成 `exp`）必红 | 完成 |
| `masked_fill` 的载荷在属性里 | 填充值是 attr 0、掩码是第二操作数；把值当第三操作数就没有位置放它 | 完成 |
| `repeat` 是右对齐平铺 | `[2,2]` × `[2,1]` 得 `[a,b,a,b]`；`interleave` 形状相同、次序不同 | 完成 |
| `repeat` 三条形状拒绝 | 计数短于秩 / 负计数 / 乘完超 `numel` 上限，各自点名 | 完成 |
| wasm 声明数跟着走 | 39 / 46，排除仍 7 个：六个都是逐元素或搬运算子，不需要新 kernel | 完成 |

三条方法论记录：

- **一张表有五个投影，加一个变体是五次编辑。** `OpKind` 没有「注册表」可写，五个 `match`
  各自穷举，编译器是唯一的完整性检查——这也意味着漏一处是编译错误而不是运行期惊喜。
  三张穷举清单（spelling / wasm subset / kind contract）同步追加，长度断言 40 → 46、
  33 → 39 一起改；改了断言没改清单，`agree()` 会先红。
- **属性是 `Double`，所以「计数」是浮点。** `Repeat` 的计数落在 node attrs 里（`Array[Double]`），
  序数在读取处转整数并检查负值：把负数当合法计数会产生负轴长，`numel` 跟着为负，报出来的
  话与真实原因无关。
- **表示缺口不是「少个名字」，是「少一条判据」。** 每接一个算子必须在 `op_coverage_wbtest.mbt`
  有一条真实执行 + 与 eager 逐位比的用例；只加 `to_str` 拼写而不执行，等价于把缺口挪到
  看不见的地方。

**退出**：`ir` 222 → 223（六个算子一条合并用例）；全仓 1584 → 1585；`check_errors` 新登记
三行（`ir/shape_infer.mbt`）；wasm 声明 39 / 46，`docs` 的五处计数（architecture / limits /
acceptance / README / CHANGELOG）同步。

## Phase 59 — 批维矩阵乘与免校验构造（0.1.408 / S254，下游 ②④ 的一部分）

下游缺口清单 ② 的原话是「rank>2 `matmul`/`linear` 缺，卡批量吞吐」：`ops.matmul([2,2,2],[2,2])`
报 `matmul expects rank-2 tensors`，而 `nn.Linear` 内部就是 reshape 到 2 维再走同一个内核。
调用方只能在自己的语言里循环切片，实测等长批 4 只有 1.30×、ragged 1.18×。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `[.., M, K] @ [.., K, N]` | 每一批逐元素等于对该批做 2-D `matmul` | 完成 |
| rank-2 右操作数按批复用 | `[3,2,2] @ [2,3]`；第 2 批用的是它自己的 `a` 块 | 完成 |
| 批维不等即拒 | `2 vs 3`；先判收缩维再判批维 | 完成 |
| 反向双亲（逐批） | 闭式：`dA[b][i][k] = Σ_j B[b][k][j]`、`dB[b][k][j] = Σ_i A[b][i][k]` | 完成 |
| 广播权重梯度求和 | `[B,M,K] @ [K,N]` 的 `dW` 必须是各批之和（只留最后一批也能通过所有前向断言） | 完成 |
| `from_data_unchecked` | 值与 `from_data` 逐位相同、`dtype` 仍按 `f32` 截断、签名不带 `raise` | 完成 |
| rank 判据下移 | 旧的「rank-3 拒」用例改为「rank-1 拒」（契约变了，用例跟着改并注明） | 完成 |

三条方法论记录：

- **「循环在调用方」就是缺算子。** 下游的能量化数字（1.30×/1.18×）是他自己写循环得到的，
  不是内核慢的证据。批维进了内核之后，省掉的是「每批一次 `Array` 分配 + 一次切片拷贝」，
  而那笔开销在 2-D 内核里根本看不见。
- **广播的梯度必须相加。** 前向里 rank-2 的 `W` 被每一批复用，反向却只有一份 `dW`：写进
  同一段缓冲区就是「只有最后一批」。这一条在开发期先红了一次（`12 != 16`），修复前它被抓
  住，因为判据写的是闭式值而不是「梯度非空」。
- **先写判据再写实现，代价是三次手算错误。** 三条闭式期望第一次全错（我把 `[[1,2],[3,4]]`
  的乘积算成了 `[[2,2,4],…]`）。错在**期望值**上比错在实现上便宜：实现的三处真错
  （`dA` 用错了行的步长、广播梯度未累加、`out_shape` 丢批维）都是被这些期望逼出来的。

## Phase 58 — 行散射与因果掩码（0.1.407 / S253，下游 ①②③ 收口一部分）

下游 `moonmind` 的缺口清单（0.1.405 视角）里，阻塞最硬的两条恰好都不在 `nn`：

1. **MoE 只能是"E 个专家全算 + 权重置零"。** 已有的 `scatter_add` 是**逐元素末轴**
   下标，且要求 `src` 与 `t` 同形状：`scatter_add([2,3], idx=[0,1], src=[2,3])` 直接
   `scatter_add needs 6 indices, got 2`。数值上等价，代价是 `E` 倍——而这正是 MoE
   存在的理由。
2. **每个 LLM 都要手工造 `[T,S]` 掩码。** 增量解码时 `T != S`，手上没有一张现成的
   `[T,S]` 张量可依。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `index_add(t, dim, index, src)` | 重复下标按出现顺序累加（`[0,0,2]` 得到 `3.0` 而不是 `1.0`）；左操作数不被改写 | 完成 |
| 跨轴累加 | `dim = 1` 在 `[2,3,2]` 上把两块搬进中间轴；硬编码末轴的实现在此红 | 完成 |
| 反向两条腿 | `d_t` = 上来的梯度原样（每行一次）；`d_src[k]` = 目标行的梯度，两条分别断言 | 完成 |
| 负下标与越界 | `-1` 落到最后一行；`-4` 在 3 行轴上拒，消息引用原值 | 完成 |
| `tril_mask(t, diagonal=0)` → `BOOL` | 逐格比三角；`diagonal=1` 平移边界；批维独立；<2 维拒 | 完成 |
| `causal_mask(t_len, s_len, offset=0)` → `BOOL` | `(1,3,offset=2)` 全可见；`(1,3)` 只见第 0 列；方阵与 `tril_mask` 逐格相同 | 完成 |
| 与掩码消费方直接对接 | `select(causal_mask(...), logits, -1.0)` 一次成形，无需转换 | 完成 |

三条方法论记录：

- **"已经有类似算子"不等于"已经有这个算子"。** `scatter_add` 在旁边，名字只差一个
  词，语义差一整条轴（逐元素 vs 按行）。缺口清单给的是下游的**报错原文**，不是"缺
  scatter"这种概括——按原文复现一次，结论才落在"哪一轴的哪一条约定"上。
- **累加的判据要能区分"赋值"与"累加"。** 单块、单下标的用例对二者一视同仁；重复
  下标是唯一能分开它们的形状，而重复恰恰是 MoE 的常态（一个专家收多个 token）。
- **返回 `BOOL` 而不是"把下三角置零"。** 本仓的掩码消费方全部吃布尔；返回 `tril`
  形式还要再取布尔或乘一遍，多一次精度损失，也多一处"到底哪个 1 是真的"。

## Phase 57 — 采样（0.1.406 / S252，G10 收口）

G10 的三条（decoder 层 / 增量解码 / GQA）在 0.1.405 收口，但「能前向」不等于「能生成」：
生成要按概率抽下一个 token，而清单里这一条一直写着「未开始」。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `top_k_mask` | 每行只留最大的 k 个，其余 `-inf`；并列值按 `>=` 第 k 大保留 | 完成 |
| `top_p_mask` | 累计超过 `p` 的那个 token 保留；`p` 极小时至少留 argmax；`p = 1` 全留 | 完成 |
| `sample_ids` 的温度与掩码 | `top_k = 1` 时 20 个种子全部返回 argmax；`T = 0.01` 时 200 次全中 argmax | 完成 |
| 支撑集 | 500 次抽样全部落在掩码保留的两个下标内 | 完成 |
| 频率粗查 | 0.8/0.2 的分布，2000 次抽样的比例落在 `(0.75, 0.85)` | 完成 |
| 可复现 | 同一显式 `seed` 两次结果逐位相同；不同 `seed` 在 32 行上必有差异 | 完成 |
| beam search / `multinomial` | 未做；采样只需 argmax + 噪声，beam 是另一条搜索路径 | 待办 |

三条方法论记录：

- **缺一个原语不该缺能力。** 本库没有 `cumsum`，于是「采样」看起来要等一个新算子；
  换一条等价表述（Gumbel-max）就只剩 `exp` / `log` / `argmax`。**先问「换个等价形式
  还需要这个原语吗」，再问「要不要加原语」。**
- **错误在统计里最贵。** 掩码错了，抽样仍然「随机且合理」：形状对、值域对、跑起来
  不报错。所以掩码用确定性判据（逐格比 `-inf`），抽样只用契约判据（支撑集 / 复现 /
  频率带）。两类证据不能混在一条用例里，否则红的时候分不清是哪一半。
- **测试也会互相污染。** `manual_seed` 改的是进程级流，`seed_state()` 分不出「没种过」
  与「种了 0」，还原不了；而未种子的分支是**固定的一条 chacha8 流**，任何一次 draw
  都会移动后续用例看到的位置。实测：新用例先用 `manual_seed` 再「还原」，`dropout_wbtest`
  的 keep-rate 带当场变红。改用显式 `seed` 后互不影响——**共享状态要么隔离，要么别碰。**

## Phase 56 — 分组查询注意力（0.1.405 / S251，G10 第三条）

G10 的三条（decoder 层 / 增量解码 / GQA）到这一版收口。前两条都按 `kv_heads == heads`
写死，第三条不改这一点就是空转：缓存省下的内存正是 `heads / kv_heads` 倍。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `new_grouped(embed_dim, heads, kv_heads, seed?)` | `kv_heads < 1`、`heads % kv_heads != 0`、`embed_dim % heads != 0` 三条各自拒 | 完成 |
| `kv_heads == heads` 逐位不变 | 与 `new(4, 2)` 同 seed 的 8 个输出槽逐位相等 | 完成 |
| 分组映射是连续的 | `heads=4, kv_heads=2` 时与「切片 + `concat`」参考路径对拍（`1e-5`） | 完成 |
| k/v 投影变窄 | `new_grouped(8, 4, 1)`：`k_proj`/`v_proj` 为 `[2, 8]`，参数量 8 | 完成 |
| GQA 下的解码恒等式 | 3 步逐 token == 整段 causal（`1e-5`），且 `cache.keys().shape[1] == kv_heads` | 完成 |
| 缓存头数必须等于 `kv_heads` | `KVCache::new(4, 1)` 喂 `kv_heads = 1` 的层必须被拒 | 完成 |
| 采样（top-k / top-p / 温度） | 未开始；`topk(dim)` 与 `softmax` 已就位 | 待办 |

两条方法论记录：

- **「与旧路径逐位相同」是需要单独一条用例的能力。** 展开路径在 `group = 1` 上走偏时，
  所有既有模型都被动过一次，而每一条既有用例仍然绿——它们比的是自己那一半。
- **形状合法不等于语义对。** 平铺映射、先展开再存、`group` 用截断除法，三种错法的
  张量形状全部合法，数值都是可读的。判据要选能把它们分开的那一个：逐头对拍、
  缓存行数、构造期拒绝，各管一种。

## Phase 55 — 增量解码（0.1.404 / S250，G10 后半之一）

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `KVCache` 追加与形状守卫 | 头数/头维/批次不一致必须拒；空缓存读 `keys()` 必须拒 | 完成 |
| 逐 token 解码 == 整段 causal | 4 步逐位对拍（`1e-5`） | 完成 |
| prefill + decode | 首次 `T = 2` 的行 1 已能看两个 key，之后两步仍对拍 | 完成 |
| padding 掩码跨缓存边界 | `keep` 是 `[past + T]`，形状错要说清要几位 | 完成 |
| 梯度经缓存回到前缀 | 3 步后每个输入槽梯度非零（`1e-9`） | 完成 |
| GQA（分组查询） | 未开始；`to_heads` 要允许 k/v 头数 < q 头数 | 待办 |
| 采样（top-k / top-p / 温度） | 未开始；`topk(dim)` 与 `softmax` 已就位 | 待办 |

## Phase 54 — decoder 栈（0.1.403 / S249，G10 前半）

G10 的三条缺口里，`RMSNorm` 与 `RoPE` 属于「必须手写」，`MultiheadAttention` 属于
「直接拒绝」。本 Phase 只做这三件，GQA / KV cache / `nn.TransformerBlock` 的
decoder-only 变体留给 S250。

| 条目 | 判据（哪条测试会红） | 状态 |
|---|---|---|
| `RMSNorm` 与 `LayerNorm` 可分 | 常值行必须给 1 而不是 0 | 完成 |
| `RMSNorm` 反向 | 输入梯度对拍有限差分（1.0e-3）、权重梯度等于归一化后的输入 | 完成 |
| `RoPE` 相对位置 | `dot(rope(q,3),rope(k,7)) == dot(rope(q,0),rope(k,4))`；同距平移不变；距离 0 退化为原点积 | 完成 |
| `RoPE` 范数保持 | 每个 `[dim]` 向量的平方和不变（1.0e-6） | 完成 |
| `RoPE` 续写 | `rope_table(1, d, offset=3)` 与 `rope_table(4, d)` 的第 3 行逐位相等（1.0e-12） | 完成 |
| MHA 批量 | `B = 2` 与两次 `B = 1` 逐位相等（1.0e-6），形状 `[2, 3, 4]` | 完成 |
| MHA 因果 | 改最后一个 token，前三个输出不许动；非因果时三个全动 | 完成 |
| MHA 掩码 | `BOOL` 掩码只留 key 0 时，三行输出相同 | 完成 |
| GQA（分组查询） | 未开始 | 待办 |
| KV cache | 未开始（`offset` 已为其铺路） | 待办 |

## Phase 53：平铺与拉伸是两件事（0.1.402）

**问题（G11 后半）**：`repeat` / `expand` 都没有，`topk` 没有 `dim`。decoder 里把位置表或
掩码长到 batch 尺寸这一步，此前要么手写索引循环，要么用 `broadcast` 的加法代替平铺——后者
在反向里少算 `repeats - 1` 份，训练照跑、梯度偏小。

**做法**：`repeat` 与 `expand` 分开写，不合并成带开关的一个函数：平铺的反向是**累加**，
拉伸的反向是**求和归约**，合并之后总有一侧会写成另一侧。`topk` 改为 `sort` + `narrow`，
把"稳定次序 / `NaN` 判据 / 梯度落在记录位置"三条规则收回 `sort` 一处。

**关键区分**：
- `repeat` 的计数列表**右对齐**、短于秩就拒绝：少一个计数是 `reshape` 的语义，静默补 1
  会让"把 `[3]` 平铺成 `[2,3]`"这种笔误变成合法的形状变化。
- `expand` 只允许把 1 拉伸：`2 → 3` 需要一个没人为之写过规则的采样语义，放进去比拒绝更贵。
- `sort` 的输出偏移与输入偏移分开算。实测 2026-12-29：`Tensor::transpose` 是复制而非视图，
  本库造不出非连续张量，所以这条改动今天是防御；对应的定向破坏杀不掉任何用例，证据文件
  如实记录，而不是把"0 杀"写成"已加固"。

**退出**：全仓 1532/1532（+10，`ops` 包 313 → 323）；定向破坏七处，杀 1 / 2 / 0 / 2 / 1 / 1 / 1
（第三处 0 杀的原因是状态构造不出来，不是用例不够）；`check_errors.mjs` 新锚点登记后转绿。

## Phase 52：移植脚本时最先撞上的算子（0.1.401）

**问题（G11 前半）**：`where` / `zeros_like` / `sort` / `argsort` / `masked_select` /
`chunk` / `split` 都没有，`topk` 没有 `dim`。移植一个 decoder 循环时，这七处每一处都要
手写一遍索引算术，而手写的那一步通常会把图断掉（或者悄悄少切一个 batch）。

**做法**：`where_ = select`（`where` 是保留字）；`*_like` 直接由 `from_owned` 造常量；
`masked_select` 记录被选下标后散射；`sort` 通用轴（outer/inner/lines 三段分解）并复用
`topk` 的稳定插入排序；`chunk` / `split` 组合既有 `narrow`，不再写第二份切片。

**关键区分**：
- `sort` 的反向用**记录下来的下标**，不能重新排一次：调用方可能在正向之后改过缓冲区，
  重排会让两端不一致，而且看不出来。
- `chunk` 的宽度必须上取整，否则 `chunk(5, 2)` 切成 `2+2` 丢掉最后 1 个 —— 最后一个
  样本永远不训练，loss 曲线仍然正常。
- 掩码 dtype 放宽到 `BOOL`，但 `I32` 掩码配 `F32` 数据仍然拒绝：把"任意整数当布尔"
  放进去，掩码就变成了缩放错误的乘法。S62 的旧契约连测试一起改写。

**退出**：全仓 1522/1522（+15）；定向破坏四处杀 1 / 1 / 1 / 5；`check_errors.mjs` 新锚点
1 条登记后转绿。

## Phase 51：一个出口变三个，以及"随机"到底是哪条流（0.1.400）

**问题（G08 收尾）**：五个损失只返回标量均值。批内加权、难例挖掘、按 token 数归一
都需要"未归约"的中间量，只能调用方自己拆 logits 重算，而重算那一步的梯度一般就断了。
**问题（G30）**：`seed=-1` 走到的是不带 key 的 `chacha8()` —— 固定流，不是熵。两条
`rand()` 返回同一组数，跨进程也一样；权重初始化与 `Dropout` 因此都只有一条流。

**做法**：五个损失共用 `reduce_loss`（`mean` / `sum` / `none`），`none` 的反向对每一项
用它自己的上游值缩放；全局种子放在 `tensor/create.mbt` 的一个 `priv struct` 里，
`manual_seed` 重置位置、每次抽样前进一格，`seed_state` / `set_seed_state` 把
`(base, offset)` 一起搬走。

**关键区分**：
- `none` 不是"少一个除法"，而是**反向的缩放方式也变了**。只把前向折成 `none`、反向仍
  读 `g[0]`，梯度对第一项之后全错——所以用例必须挑一个上游值不等于第 0 项的元素来钉
  （BCE 那条：种子 `[1, 3]`，断言 `g[1] = 3 × (sigmoid(2) − 0)`，读 `g[0]` 会落在 1 倍上）。
- 全局状态与"显式种子"是两条入口，互不污染：显式 `seed=` 与全局位置无关。
- 键的构造不能用"两个整数折成一个"：碰撞是静默的。两个 16 字节字段 = 单射。

**退出**：全仓 1507/1507；定向破坏六处，杀 5 / 3 / 4（种子那侧）与 7 / 1 / 1（损失那侧）；
`check_errors.mjs` 反向锚点四条全部登记后转绿。

## Phase 56：转置之后还被整块读改写了一遍（0.1.478）

**问题**：上一版留下的话是 `permute_data` 里那次 `Array::make(n, 0.0)` 填零（3.5–4.4 ms）在
每个槽都会被覆盖时是纯浪费，「留给单独一轮」。这一轮先把它做了：`Array::unsafe_make_uninit(n)`
＋ `#trust_unsafe`，四目标 `moon check --deny-warn` 干净、tensor 测试全绿。

**它被同进程 A/B 否证**：`cmd/ltbench` 里把「分块循环 + `Array::make` 填零」和「同一循环 +
`unsafe_make_uninit`」交替量（`[2048, 768]`，7 轮 × 6 iters），四对读数（6289/7497、6341/7726、
6256/7460、6409/7717 µs）逐对都是 uninit 更慢，**1.19–1.22x**，两套独立构建方向一致。原因：
`Array::make` 的填零是顺序写、顺手把页触碰一遍（单独量 2.0–2.2 ms），分块循环是跨行乱序写，
写到未触碰的页上页故障更贵——分配本身（uninit 17 µs vs make 2028 µs）确实便宜了 2 ms，被缺页
代价吃回去还多。`tensor/view.mbt` 还原为 0.1.477 原样、一字未改；`ltb_transpose_uninit` 留在
表里让这条被否证的路可复量。

**同一组臂顺带暴露的另一件事**：产品 `t.transpose(0, 1)`（那时还是 make 版本）量到
**9038–10060 µs**，比同一个分块循环（6341–6599 µs）慢 **1.43–1.52x**。差额不在循环里，在
`tensor/autograd.mbt::tracked_output`：它在 `from_buffer` 之前对每个内核输出缓冲再跑一遍
`data[i] = dtype.cast_value(data[i])`，而对 `F64` 来说 `cast_value` 就是 `value`
（`core/dtype.mbt`）——一整遍 12 MiB 读 + 12 MiB 写，只为把值原样放回。单独量这一遍（运行时
dtype，防止被常量折叠）：**2418–2968 µs**，与差额（约 2.6–3.5 ms）吻合。

**做法**：`tracked_output` 只在 `dtype != F64` 时跑这一遍。其它 dtype 的取整语义一字不改
（F32 `Float::from_double`、F16/BF16 尾数位、I32/I64 截断、BOOL 归一仍在那里发生）。

**判据**：F64 侧按位断言载荷不变（`-0.0`、`1e-310`、NaN、`1.0 + 1e-13`），公开路径
`transpose` / `reshape` 上 `1.0 + 1e-13` 仍不等于 `1.0`；非 F64 侧对 F32 / BOOL / I32 / I64 /
F16 / BF16 逐项断言与 `DType::cast_value` 对齐。另补 4 条分块转置块边界用例（`[16,16]`
`[17,13]` `[13,17]` `[33,17]` `[17,33]` `[32,33]` `[65,3]` `[3,65]` `[1,5]` `[5,1]` 与
负轴，加 7 条里程表形状），因为分块路此前只有 S305 的 `[3,2]`。

**同进程交替四臂**（`cmd/ltbench`，`[2048, 768]` f64 = 12 MiB，7 轮 × 6 iters，每条臂取最好
一轮）：

| 臂 | min µs | 相对内核 |
| --- | --- | --- |
| 内核：分块循环 + `Array::make` 填零 | 6409 | 1.00x |
| 内核换 `unsafe_make_uninit`（被否证） | 7717 | 1.20x |
| 产品 `t.transpose(0, 1)`（0.1.478） | 6721 | 1.05x |
| 单独一遍 `cast_value`（运行时 dtype） | 2525 | 0.39x |

另一套构建上内核 / uninit / 产品三臂是 6256 / 7460 / 6338 µs（产品 1.01x 内核）。那次构建里
`cast 遍` 臂写成常量 `@core.F64` 被编译器折叠成 552 µs，改为在调用点读 `big.dtype`（真正的
运行时 match）后用上表 2525 µs 这一组。0.1.477 的旧构建上产品臂是 9038–10060 µs。

**退出**：`tensor` 173 → 180；全仓 native **1917 → 1924**；定向破坏：跳过臂放宽到全部 dtype
杀 1 条、跳过臂换成 F16 杀 1 条、分块循环漏行余块杀 4 条；撤掉跳过 7 条全绿（正确性中性，
时间回归由 `cmd/ltbench` 的 `cast 遍` 臂看住）；`docs/limits.md` 改 1 条加 2 条。

## Phase 55：一次「拷贝」里藏着的第二份缓冲（0.1.477）

**问题**：`Tensor::copy` 一直写成 `from_data(self.data.copy())`。读起来是一次拷贝，跑起来是
两次：`data.copy()` 分配并写一遍，`from_data` 再 `Array::make` 一份、逐元素 `cast_value` 再
写一遍。0.1.474 已经在 `contiguous` 的调用点上绕过它，但 `copy` 本体没动。

先把它摊开量（`cmd/f32prefill` 探针，`[2048, 768]` = 12 MiB）：`Array::make` 只填零
**3.5–4.4 ms**，`Tensor::copy` 与 `transpose(0, 1)` 都在 **10–16 ms**。也就是说本机 12 MiB 级
「分配 + 全量写」本身就在 10 ms 以上，任何一次多余的写就是白烧一半。

**做法**：`copy` 直接构造结构体——一份 `data.copy()`、`strides` 现算、形状一致性校验从
`from_data` 搬过来显式做。

**为什么逐位等价**（不是推的，是测的）：本仓每条构造路径写入时都已 `cast_value` 过一遍，再
作用一次是恒等，所以省掉的只是那份多余缓冲。判据 4 条逐位断言这一点。

**同进程 A/B**（`cmd/ltbench`，两条路各 5 轮取最小）：12 MiB 上 **11666 → 4557 µs**
（**0.39x**，2.16 → 5.52 GB/s）；产品路径 `w.copy()` **14964 → 4275 µs**（**3.5x**）。
另一条顺带量到的事：新 `copy` 比 `from_data` 还快（4275 vs 6178）——后者多跑一遍逐元素
`cast_value`，前者用 `Array::copy` 整块搬。

**这一版否证掉的**：f32 权重的四行共用版。同进程 A/B 在 rows 4/8/16/32/64/128 上得到
0.92/1.27/0.96/0.89/1.79/0.75x，方向完全不一致。f32 权重 6.3 MB 整块驻 L3，「每行重扫一遍」
不是 DRAM 流量问题，四行块无东西可省。**f32 是 decode 的杠杆，不是 prefill 的杠杆。**

**还没动的**：`permute_data` 里那次 `Array::make(n, 0.0)` 填零（3.5–4.4 ms）在每个元素都会被
覆盖的情况下是纯浪费，但绕开它需要 `Array::unsafe_make_uninit` 一类的免填零分配（core 里
有，要 `#trust_unsafe`），牵动 unsafe 口径，留给单独一轮。

**退出**：`tensor` 169 → 173；全仓 native **1913 → 1917**；定向破坏 4 处全杀；
`docs/errors.md` 新增一条（`copy` 的形状校验）；`docs/limits.md` 新增两条。

## Phase 54：读权重省不掉，就让四行输入共用一遍（0.1.476）

**问题**：`linear_transposed` 的 `rows <= 32` 分支是**逐行**调用 `linear_row_into`——每多一行
输入就把整块 `[n, k]` 权重从头再扫一遍。八行输入 = 八遍 12 MB，而每一遍 32 字节的载入只服务
8 次乘加。0.1.475 已经把「每 token 读一遍所有权重」定为硬约束，那么短批次就是唯一还能
减少**重复遍数**的地方。

**做法**：四行输入 × 四行输出一块（`linear_row_quad_into`），16 个累加器，每步读 4 个权重 +
4 个输入做 16 次乘加。累加仍是每个输出各自的 `p` 升序单链、每步 `x * w` 左加，所以与
`matmul(x, w.t())` **逐位相同**，不改任何数值口径。

同进程交替量（`cmd/ltbench`，两份实现同权重、各 5 轮取最小）：rows 4 / 8 / 16 / 32 上
**0.40x / 0.49x / 0.62x / 0.52x**（即快 2.5x / 2.1x / 1.6x / 1.9x），带宽 9–10 GB/s →
18–20 GB/s。rows = 1 不受影响（只扫一遍），rows ≥ 33 走 tiled 也不受影响。

**两条踩过的坑**：
- **先试的是两行版（2 输入 × 8 输出）**，同进程量到 8%/32% 的收益，但一换到产品路径上
  `cmd/f32prefill` 的绝对值在 5–13 ms 之间乱跳，读不出方向。真正的原因是 16 个 `Double`
  累加器已经把 x86 的 16 个 xmm 占满，任何额外载入都要落栈。四行版用 4 输出 × 4 输入
  仍是 16 个累加器，但每步只多 4 个载入、复用度更高，才真正吃到收益。
- **同一份 f32 两行版在 rows = 8/32 上反而变慢**（0.78x / 0.86x），因为 `Float` 累加器
  一样占满 16 个 xmm。f32 那条路已回退，只保留 f64。

**一次 0 杀（如实记录）**：把整段四行路关掉（`while r + 4 <= rows && false`）跑全包
**0 条红**——纯开销改动换回旧路时语义完全不变，逐位判据天然守不住「用哪条路算」。
这一条只能靠 `cmd/ltbench` 的数字守。

**同版的另两条诊断**（都写在 CHANGELOG 里）：`matmul(x, w)` → `linear_transposed(x, w)` 换
布局与免读改写值 1.17x，再换 f32 值 1.70x（合计 1.99x）——**下游一半的收益不需要 f32、也不
损失精度**；`[2048, 768]` 的一次 `weight.t()` 是 **14.5 ms**（1.7 GB/s），占了
`matmul(x, w.t())` 15.8 ms 的 92%，而 32x32 经 `tile` 中转实测 14.06 ms 在噪声内、未采纳。

**退出**：`ops` 582 → 588（`ops/linear_quad_sprint323_wbtest.mbt` 6 条，覆盖整块 / 多块 /
三种尾块 / `n` = 6/10/1 的尾部列 / bias / 秩 3 摊平）；全仓 native 1907 → 1913；定向破坏
四处杀 10 / 10 / 6 / 0；新增 `cmd/ltbench`（同进程内核 A/B）与 `cmd/f32prefill`（prefill
档位选型）；`docs/limits.md` 新增两条。

## Phase 53：注意力降到 0.02% 之后，剩下的 90% 是读权重（0.1.475）

**问题**：0.1.473 / 0.1.474 连着把 decode 的注意力两桶从 1.96 ms/token 压到 0.16 ms，于是
「下一个瓶颈」成了真问题。`cmd/decodestep` 按 minimind-3 形状把一层拆成九段：MLP 三块占
**90%**（gate 1578 µs、up 977、down 1592），q/k/v/o 投影 12%，注意力 **0.9 µs = 0.02%**，
`rms_norm` 9 µs、`silu` 10 µs。一层 4.7 ms，8 层 38 ms/token。

**结论**：瓶颈不是任何一段内核，而是「每 token 读一遍全部权重」这件事。能动的只有字节数
和并行度：同参数量的一块 `[2048,768]`，f64 权重 1213 µs、f32 权重 373 µs（**3.25x**）——
这是下游现在能拿到的最大一笔，走 0.1.472 的 `nn.F32Linear` 一行即可。再往下要 f16 / 量化
或 SIMD / 多线程，两者都牵动数值口径，不能顺手做。

**一次否证（比结论更值得记）**：`cmd/mvbench` 隔离测出「4 行权重一组」全面优于现有的 8 行
（12 MB 时 9.93 vs 5.78 GB/s，1.7x），照此改完 `cmd/decodestep` 的一层合计却从 3908 →
**4229 µs**（交替 A/B，8 行快 1.08x），回退。

> 隔离微基准能证伪，不能证成。真实调用里 L3 里塞着前一层刚写的缓冲，8 条并发流反而更能
> 掩盖延迟。任何「隔离基准说 A 比 B 快」都要再过一次真实调用，否则就是拿一个更窄的世界
> 去替代真实世界。

**退出**：新增 `cmd/decodestep`（九段 + f32 对照）与 `cmd/mvbench`（分块带宽扫描），全仓
native 1907/1907 不变（本版无库内改动，唯一的代码改动是否证后回退）；`docs/limits.md`
新增两条（decode 的带宽约束、f32 是唯一已可用的杠杆）。

## Phase 52：94 µs 里 65 µs 是 memcpy，而它做的判断只要一行（0.1.474）

**问题**：0.1.473 把注意力收缩的内层改了八列并行，只值 1.19x，于是记了一条「`einsum` 每次
调用约 90 µs 固定开销，来源大概是 spec 解析 / plan / 分配」。写 `cmd/einsumcost` 一量就破了
这个假设：最小形状的完整 `einsum`（含 scan / plan / 分配 / track）只有 4.6 µs。真正的 65 µs
是 `contiguous()`——它等于 `copy()`，**不判断 `is_contiguous()`**，无条件复制整块 buffer，
而 `from_data` 内部再逐元素 `cast_value` 一遍：一次拷贝跑两遍、分配两份。`einsum` 对两个
操作数各调一次。

**做法**：「已经连续就不拷」这一行判断放在调用点，而不是改 `contiguous()` 本体——后者会碰到
`ops/contiguous_grad_sprint279_wbtest.mbt` 里「`contiguous()` 悄悄变成叶子」的既有约定。

**关键区分**：`scores` 的 94 µs 里，算术 0.006 µs、固定成本 4.6 µs、拷贝 65 µs。优化前先
分解，比先换内核便宜得多——本版一行判断换到 15.1x，是 0.1.473 整个八列快路（1.14x）的
十三倍收益。

**另一个必须记下来的事实**：这是纯开销改动，**语义判据守不住它**。定向破坏「把判断写反」
跑全包 582 条，0 条红——数值完全一样。这类改动的证据只能是交替 A/B 与成本分解表，不能是
红绿。破坏「右侧误用左侧」杀了 15 条，那条证明的是「没有顺手改坏语义」。

**退出**：`ops` 580 → 582、全仓 native 1905 → 1907；交替 A/B `scores` 94.4 → 6.26 µs、
`attn @ v` 92.4 → 9.44 µs；两桶折算 1.96 → 0.16 ms/token。

**留给下一版**：`Tensor::contiguous()` 本体仍是「无条件复制」，且对真正非连续的 strides 只
拷数据、不按 strides 重排（本仓张量全连续，所以没触发过）。改它要先查 279 那组用例的依赖。

## Phase 51：一个 query 对 22 个 key，不该是 22 条短链（0.1.473）

**问题**：decode 里最贵的两笔都是 `einsum`（`scores` 的 `bhqd,bhkd->bhqk`、`attn @ v` 的
`bgrts,bgsd->bgrtd`），而通用 sweep 对每个输出位置跑一条长度等于收缩长的链，每步 2 次
载入 : 1 次 FMA。收缩长 22 时，那是 22 条互不相干的短链——CPU 的乱序引擎看不到它们之间
有任何可并行的东西。

**做法**：两条互斥的八列快路。共同前置是「收缩轴只有一个、`a` 侧连续、末轴 ≥ 8、不需要
梯度」。差别只在末轴落在 `b` 的哪个方向：步长 = 收缩长（key 行连续，一个 query 对八个
key）走 `einsum_sweep_last_axis_fast`；步长 = 1 且 `b` 的收缩轴就是矩阵行（一行概率对
八个通道）走 `einsum_sweep_last_axis_cols_fast`。都改成 9 载入 : 8 FMA、八条独立链。

**关键区分**：八列各自仍沿收缩轴**升序**累加，所以与 `rank == 1` 的通用分支逐项相同、结果
**逐位不变**——这才让「不需要梯度才接管」这个限制成立且不必改反向。若为并行改了求和顺序，
`atol = 0` 的既有对拍会红，那就不是本版能顺手发的东西。

**实测**：交替 A/B（同进程两份二进制、各 5 轮取最小）`scores` 111.0 → 97.6 µs、
`attn @ v` 114.8 → 93.7 µs，两桶 1.19x。

**新发现（留给下一版）**：`scores` 形状纯算术 16.9k MAC 跑 97.6 µs ⇒ ~0.17 GFLOP/s，而小形状
`matmul` 有 5.4 GFLOP/s。差距不是内核，是 `einsum` 每次调用约 90 µs 的固定开销（spec 解析、
`EinsumPlan` 与输出分配、autograd 节点）。8 层 × 4 次调用 ≈ 2.9 ms/token，比内核收益大。
**下一次该优化的是调用，不是内层。**

**退出**：`ops` 577 → 580、全仓 native 1898 → 1905；定向破坏三处 3 杀
（放宽 `b_cs[0]`、错读第 7 列、放宽 `b_os[last]`，各 1 条红）。

## Phase 50：写侧与读侧共用一张名单（0.1.399）

**问题**：`serialize` 写 `DType::to_str` / `Device::to_str` 的输出，`deserialize` 认一张
手写名单。名单少一项，后果不是"格式不认"，而是**同一份文件在写它的一侧合法、在读它的
一侧损坏**：`dtype=F64` 读回 `unknown dtype 'f64'`（G28，P0，唯一无损档）；
`.to(CUDA(0))` 的 `"cuda:0"` 读回 `unknown device`（G06 的 device 半边）。

**做法**：读侧补 `f64` 与 `cuda:<i>` / `npu:<i>`；序数按写侧能产出的形式精确认，
`+0`/`-1`/空格/尾随字符/超 `Int32` 全拒。`to()` 对没有后端的设备改抛
`BackendUnsupported`（G07）；新增 `to_dtype`（G29）把"换 dtype"从出图手写数组变成
tape 内的一次搬运。

**关键区分**：数字解析不能用"先乘后判符号"兜溢出——`4294967296` 回绕成 `0`，会被读成
设备 0，即一个文件指名一台设备却装成另一台。边界必须在乘之前判。

**退出**：`tensor` 149/149、全仓 1490/1490；定向破坏三处（去掉 `f64` 一项 → 2 条红、
读侧拒绝 cuda 序数 → 1 条红、`to()` 不查后端 → 1 条红）。

## Phase 49：一个写计数器，与「哪些写看得见」这条边界（0.1.398）

**问题**：叶子可以 `set_at`、优化器每步直接写 `p.data[i]`，而反向从不检查图里的值
是否还是前向读到的那些。`x = [1, 2]`、`y = sum(x*x)`、`x.set_at([0], 10)`、
`y.backward()` 给 `grad[0] = 20`——那是**新缓冲区**的导数，却当成前向那个值的梯度交给
优化器。训练不报错、loss 照降，权重被一个它没参与过的梯度推走。

**做法**：张量带 `version`（单调计数器），图节点建图时把父节点的计数器快照进
`parent_versions`，`backward` 走图前逐边比对。计数器只在库自己的写入口移动
（`set_at` / 优化器 `step` / `load_table` / 检查点装载 / `mark_modified`）。

**关键区分**：`data` 是可变的公开数组，`x.data[i] = v` 没有写屏障可挂，所以"拒绝
被改过的图"只能覆盖库自己的写入口。把这条边界写进 `limits.md` 而不是假装它不存在：
假装的代价是调用方以为保护在，实际一直在裸奔。`mark_modified()` 是把那条路补回来的
唯一显式声明。

**退出**：`tensor` 137/137、`optim` 170/170、`nn` 207/207、全仓 1478/1478；定向破坏
去掉 `check_versions` 五条点名变红，去掉 `sgd` 的 `mark_modified` 两条变红，去掉
gather 里的 `padding_idx` 跳过三条变红。

## Phase 48：一张图走两遍，与「叶子累加 ≠ 中间节点累加」（0.1.397）

**问题**：`acc_grad` 对父节点是累加，而中间节点（`grad_fn != None`）的 `grad` 从不清理。
第二遍反向时，中间节点把上一遍的梯度**再推一次**给父节点，所以复用同一张图的梯度按次数
乘性放大：两层 `square` 在 `x = 2` 连跑四遍得 `[32, 96, 192, 320]`，重建图得
`[32, 64, 96, 128]`。`zero_grad()` 只清叶子，清一下再反向也救不回来。单元测试与常规训练
循环每次都重建图，所以抓不到。

**做法**：`backward_impl` 在播种前把 `order` 里所有 `grad_fn != None` 的节点 `grad` 置
`None`，叶子保持累加（`optim` 依赖"一个 micro-batch 一份梯度"的语义）。

**关键区分**：叶子节点的"累加"是契约（多次反向 = 多份梯度），中间节点的"累加"是缺陷
（同一份计算被重复计入）。两者用同一段 `acc_grad` 实现，所以修法必须按 `grad_fn` 区分，
不能整体清零——整体清零会把叶子的跨图累加一起删掉，梯度累积直接失效。

**退出**：`tensor` 131/131（新增 5 条）；`0.1.396` 的 1448 条全仓用例在本版全量门禁里保持
全绿；定向破坏把清理去掉后三条用例点名变红（`96 != 64`、`36 != 24`、`[32, 96, 192, 320]`）。

## Phase 47：4-D 注意力，与「掩码极性」这一个必须换一次的地方（0.1.396）

**问题**：`scaled_dot_product_attention` 只吃 `[B, T, D]`。解码器要的是 `[B, H, T, Dh]`，
而掩码与因果没有任何入口——移植方要在应用里摊 `B*H`、自己拼、自己填 `-1e30`。

**做法**：新增 `scaled_dot_product_attention_4d`，`B * H` 沿既有 3-D 路径逐片算再 `concat`
回去（反向仍来自 autograd 图，不写第二份 VJP）。`mask` 收 `[T, S]` 或 `[B, H, T, S]`，
`BOOL` 极性是「非零 = 保留」，在 `combined_block` 里换一次成 `masked_fill` 的「非零 = 填」；
`causal` 与掩码按合取叠加，且屏蔽发生在 `scale` 之后。

**验收**：7 条断言。手算掩码 softmax 对拍（含「因果确实改变了结果」的反向支）、BOOL 极性
（屏蔽键的值 999 若漏出来就是极性反了）、逐头掩码与共享掩码逐位一致（这条才看得见
`i / heads` 与 `i % heads` 写反）、空行拒绝（因果 `T > S`、掩码全零行、两者合取后为空
各一条）、梯度在屏蔽键上精确为零且非屏蔽键非零。

**判据强度**：破坏点实测两轮。把 `combined_block` 里的 `causal` 折成 `false` 时只有新增的
「合取」那条会红——因为无掩码路径走的是另一个函数 `causal_block`。也就是说：一个只读主路径
的测试套件会漏掉「掩码与因果叠加时因果没生效」这一整类缺陷。这正是把它写成独立用例的原因。

**为什么没有 `dropout`**：ops 层没有训练态。给一个永远生效的 dropout，eval 的数字每次不同
且无法复现；给一个永不生效的，就是把参数静默忽略。两者都比「没有这个参数」坏。

## Phase 50：一条通路没有入口时，等于不存在（0.1.472）

**问题**：0.1.469 把 f32 权重通路做出来了（`F32Weight` + `linear_transposed_f32`，
decode 投影读一半字节，同轮比值 1.25–2.11x），但**模型层拿不到**：`Linear` 的权重是
`Tensor`，`Module::parameters` 的类型是 `Array[@tensor.Tensor]`，`F32Weight` 塞不进去。
要硬塞就得在 `Tensor` 里换存贮容器——那是跨全仓的口径变更（`Tensor.data` 恒为
`Array[Double]`），不能用一片收。于是 0.1.469 之后下游**仍然**付着 8 字节/元素。

**这一版做的**：加一层 `nn.F32Linear`（常量 f32 权重 + 可选 bias），形状规则与
`Linear::apply` 逐条对齐，`parameters()` 只含 bias。判据六条，其中最有价值的是第一条：
**f32 可精确表示的权重网格上，这一层与 f64 路径逐位相同**——它证明「建层时没有再
舍入一次」这件事，而一般的相对 5e-6 用例证明不了（那种用例在两层都舍入的情况下也会绿）。

**为什么不在 `Linear` 上加 `f32` 开关**：参数表是 `Array[Tensor]`，一个「有时在参数表
里、有时不在」的层会让 `count_parameters`、优化器、检查点三处同时变成条件分支。分成
两种类型，接口差异就只有一条，而且能被文档与用例各钉一次。

**留下的口径**：`from_linear` 之后两层不共享存贮，改原层权重不反映到 f32 层；`x` 需要
梯度时显式拒绝而不是静默断链。这两条都写进 `docs/limits.md` 与 `docs/usage.md` §4。

## Phase 49：少搬一半字节只值 5%，因为卡住的是那条加法链（0.1.471）

**问题**：`m <= 64` 的 `matmul` 一次跑一行，`m` 行把整块权重读 `m` 遍。0.1.471 第一轮的
否证（转置 + 4x4 分块）每一档都更慢，折算有效算力 8.3–10.5 GFLOP/s 几乎不随 `m` 变——
这个「平」就是线索：如果是字节数受限，两行共享一遍读应该把时间砍近一半。

**这一版做的**：两行共享一遍权重读（`matvec_pair_into`），9 读 : 8 FMA → 10 读 : 16 FMA，
流量减半，`p` 升序单链不变（逐位不变）。结果是同进程交替 A/B **1.01–1.18x**——
把「如果字节数是约束就应该是 2x」这件事否掉了。

**量出来的结论**：这条路的约束是**每个输出元素那条串行加法链**。块内 8 次加法互相依赖，
8 个 FMA 摊到的是一次 FMA 的延迟，所以载入端口与带宽都还有余量时也快不起来。下一个杠杆
必须从「一条链」变成「多条独立链」（`p` 方向 2/4 链展开），而那会改舍入顺序——`atol = 0`
的既有对拍会红，属于要单独立容差口径的变更，不塞进性能版。

**方法论上一条硬教训**：同一份代码半小时内 `m = 64` 的绝对值在 7174 / 7860 / 7778 /
8623 / 8667 µs 之间漂。跨进程比出来的「1.27x」在交替 A/B 下只剩 1.01x。此后凡
「这一版比上一版快多少」，一律用两份二进制交替跑、每份取最小，否则不写进台账。

## Phase 48：掩码能广播，但没人知道——判据缺的那一格让下游白付 8 份物化（0.1.470）

**问题**：`1` 的广播在 0.1.466 / 0.1.467 已经放开（batch 轴、head 轴、`H_kv` 头组），
但当时的用例只判「不报错」。下游 `#16` 因此照旧按「必须物化 `nh` 份」写代码：
`[1, 1, 16, 16]` 被拒 → `reshape` 扩不动 → 自己 `repeat` 成 8 份，8× 内存与 8× 拷贝。

**这一版补的是一条判据，不是一个功能**：四例都与「先物化 `b·H` 份、再原样传」逐位相同
（`atol = 0`）：

- head 轴 `1`、batch 轴 `1`（`b = 2`）、两轴同时 `1`、`[1,1,T,S]` BOOL 全 keep 叠 `causal`。

**破坏试验顺带说明「判据不能互相代替」**：把 `sdpa_4d_mask_head_source` 的
`h / (heads / kv_heads)` 改成 `h`，红的是 0.1.467 的那四条（`narrow [2, 3) out of range`），
新增的四条**全绿**——它们只走 `m_heads == 1` 与 `m_heads == heads` 两条分支。广播与头组是
两件事，各自要有各自的用例。

**下游该改的一行**：掩码传 `[1, 1, T, S]`（GQA 想按组不同就 `[1, H_kv, T, S]`），
不要再自己 `repeat`。

**另一半仍开着**：端到端 prefill 慢 130 ms 与掩码物化无关——`causal=true` 的融合路径
（`sdpa_fused_core`）根本不建掩码，因果在循环条件里判掉；嫌疑是那份集成跑进了
`needs_grad` 的组合路径。这条要下游用 `no_grad` 复核一次才能定，不在这里猜。

## Phase 47：decode 投影的 f32 存贮，只有在乘加也下到 f32 时才兑现（0.1.469）

**问题**：`matvec` / `linear_transposed` 在 release 下已跑到 20.75 GB/s，对同文件记的
24.7 GB/s 流式上限是 84%。带宽这条路上唯一还剩的一档是「少搬一半字节」：f64 权重
39.3 MB，f32 只要 19.7 MB。但「少一半字节」不等于「少一半时间」——这取决于内核到底是
带宽受限还是被别的东西卡住，而后者只能量出来。

**做法**：`ops/f32_weight.mbt` 给 decode 单开一条路：`F32Weight`（`[out, in]`、`Array[Float]`）
一次转换，之后每次前向只搬一半字节；`linear_transposed_f32` 八行一组，**八个累加器是
`Float`**，每轮只有一次 4 字节载入和一次 f32 乘加，写回输出时才 `to_double`。不进图、
不接反向，`x.requires_grad` 时直接报错而不是静默断链。

**量出来的三档**（`cmd/f32wbench`，`V=6400 / D=768`，release；测完即删）：

- **f32 存贮 + f64 累加**（每个元素先 `to_double`）：每轮比值 0.54–2.74，均值 1.51 ——
  也就是**什么也没兑现**。f64 累加这条链把省下的一半字节全吃回去，一次转换的代价和
  一次 4 字节载入的代价在同一量级。
- **f32 存贮 + f32 累加**：12 轮全部 > 1.45（局部变体）／全部 > 1.25（库内实现，含每次
  调用一次的输入 f32 摊平），均值 1.56–2.00。
- 结论写进判据里：**存贮宽度不是收益，累加宽度才是**。这条结论也是 #15 的答复——下游
  profile 里 ffn 桶 19 GB/s 的机器上，值得换的不是容器而是运算精度。

**为什么不能报绝对耗时**：同一份代码、同一形状，一小时内从 1.895 ms 漂到 5.20 ms
（20.75 → 7.56 GB/s）。所以本版只报**同一轮内的比值**：每轮先量 f64 再量 f32，12 轮取
比值的区间。任何拿两次不同时刻的绝对数相除得到的「加速比」都是机器的温度曲线。

**精度口径**：权重只在 `from_tensor` 那次按 f32 舍入；累加全程 f32。`in=64` 实测相对
1.06e-6（绝对 6e-7），用例卡 2e-6。精确可表示的权重（0.125 网格）与 f64 路径逐位相同。

**验收**：`ops/f32_weight_wbtest.mbt` 8 条（逐位相同 / 一般权重 2e-6 / 字节数 = f64 的一半 /
`[2,3,8]` 只换最后一维 / `rows 33..64` 无回退缺口并与手写双循环对拍 / bias 在乘加之后 /
四种拒绝消息 / `to_tensor` 往返保留 f32 值）。

## Phase 46：`backward()` 缺省播种 `ones`，等于替调用方挑了损失函数（0.1.395）

**问题**：`backward()` 对任何输出都按 `d(sum(y))/dx` 算梯度。`[2]` 形状的输出调用它不报错，
给出的是**另一个函数**的梯度：训练照跑、loss 照降，只是梯度错了。这类缺陷比缺功能坏 ——
缺功能会立刻报错，错梯度要到对拍或者 loss 卡住才被发现。

**做法**：把入口拆成两个。`backward()` 只接受 `numel == 1`，否则 `InvalidArgument`，并说清楚
"要么给标量，要么给显式种子"；`backward_with(seed)` 接任意上游梯度（对应 PyTorch 的
`autograd.grad(y, x, grad_outputs=seed)`）。seed 必须与输出同形，不做隐式广播 —— 广播后的
VJP 等于悄悄换了求和权重，和原来那条静默 ones 是同一个病。

**验收**：`tensor/backward_seed_sprint241_wbtest.mbt` 三条断言 —— 拒绝并逐字比对消息、
`ones` 与 `zeros` 两种种子得出不同梯度（证明真的读了种子，而不是回退到 ones）、
形状不符时 `ShapeMismatch` 逐字比对。仓内 12 处靠隐式 ones 的既有用例同步改成显式种子，
全仓 1438 条测试通过。

**判据强度**：`zeros` 那条是关键控制组。只测 `ones` 的话，"拒绝分支"和"回退 ones"两种实现
都能通过 —— 前者根本走不到 seed，后者给的和原来一样。

## Phase 45：`F64` 是「恒等 cast」的那一个（0.1.394）

**问题**：`DType` 的三个浮点宽度全部在写入时舍入，于是任何"和 numpy f64 对拍"的尝试都只能停在
`6e-8` 相对误差 —— 那个数字不是算子误差，是 `cast_value` 的 `Float::from_double(...).to_double()`
往返。

**做法**：加第七个变体 `F64`，`cast_value` 恒等；`tolerance()` 只按超越函数核的级数截断取值
（`1e-11 / 1e-12`），不给存储留余量。

**验收**：`core` 的 `1.0/3.0` 逐位往返；`ops` 的 `[1,1]@[1,1]` 在 `F64` 下逐位等于 `0.1`、在 `F32`
下必须不等于。两条都在 CI 的四个 target 上跑。

**为什么不是"性能优化"**：`Array[Double]` 存储没变，所以这不是省内存的路（那是 G-23，另一个立项）；
它买的是**可信度**——有了它，后续每一轮对拍的容差才能按 `1e-12` 定，而不是按 `6e-8` 定。

## 附录 A：版本索引（0.1.149–0.1.307 的 73 个版本）


上面的 Phase 1–6 是按 Sprint 写的，一个 Sprint 一节、一节覆盖若干版；本附录补的是**另一条检索路径**：
按版本号找「这一版到底动了什么」。两处重复是刻意的——Sprint 节回答「为什么这样排」，索引回答「这一版是谁」。

收录范围由 `CHANGELOG.md` 的 `## [x.y.z]` 标题决定，`scripts/check_roadmap_versions.mjs` 逐版核对
「每个有 CHANGELOG 块的版本，都能在本文里找到出处」。0.1.1–0.1.51 没有 CHANGELOG 块（0.1.52 才开始记录），
所以它们不在核对范围内，也不在本文里——**这一段的历史只剩 `git log`，本文不替它编叙事。**

| 版本 | 这一版的设计判断 |
|---|---|
| 0.1.149 | S2 的第一片：`ops/mixed_precision_wbtest.mbt`，先钉住「混合精度下什么算相等」。 |
| 0.1.210 | 性能承诺与基线落地：`docs/perf-commitment.md` + `check_perf_commit.mjs` + `perf-baseline.json`，承诺从此有可复核的载体。 |
| 0.1.211 | `max_value` / `min_value` 的结论依赖参数顺序——三段裸比较把 NaN 的语义丢掉了。 |
| 0.1.212 | `sqrt` 对负数一律返回 0：把「不支持的输入」变成「安静的结果」，比拒绝更贵。 |
| 0.1.213 | `F16` / `BF16` 把无穷存成 `NaN`：取整步长按位宽推导，溢出没有单独处理。 |
| 0.1.214 | `allclose` / `Tolerance::allows`：相等的无穷判不等、异号的无穷判相等（`inf - inf` 是 NaN）。 |
| 0.1.215 | 空批的注意力直接结束进程：逐批计算后从 `heads[0]` 取首个结果。 |
| 0.1.216 | `uniform` 的非法区间直接结束进程：采样器的前提（下界 < 上界）从未被检查。 |
| 0.1.217 | 元素数超出 `Int32` 的形状被静默接受，装出形状与缓冲区不一致的张量。 |
| 0.1.218 | `cat` 在首块为空时静默拼错值：块偏量按首块的轴 0 算，而空块给出 0。 |
| 0.1.219 | `Tensor::copy` 接上自动微分链路（语义变更）：它保留 `requires_grad` 却不挂闭包。 |
| 0.1.220 | `load_parameters` 校验形状却把载荷里的 `Double` 直接写进活参数：`f16` 参数能装下任意值。 |
| 0.1.221 | 基准口径换成「轮长跟工作量走 + 报最快轮」；性能门禁改为能识别噪声（中位数、逐项重复性、整机降速判不可判定）。 |
| 0.1.223 | `on_nonfinite~` 进四个 epoch 驱动：非有限梯度怎么处置成为参数，而不是各处的默认。 |
| 0.1.224 | `on_nonfinite=ZeroGrads` 走 `zero_grads`，而那个函数把 `grad` 置成 `None` 而不是零张量。 |
| 0.1.225 | `numerics` 的三条精度声明与实测对不上：文档写的误差不是测出来的误差。 |
| 0.1.226 | `BatchNorm2d` 把**有偏**方差折进 `running_var`，而有偏那一份只该用于前向归一化。 |
| 0.1.227 | `BestWeights::restore` 与 `ParameterAnchor` 只校验元素个数，docstring 承诺的是形状。 |
| 0.1.228 | `cross_entropy` / `nll_loss` 用 `to_int()` 取类别下标，再对**截断后的整数**做范围检查。 |
| 0.1.229 | 同一处判据的第二、三、四份：`accuracy` / `top_k_accuracy` / `confusion_matrix` 直读标签。 |
| 0.1.230 | `BatchNorm2d::update_running` 在空批上算出 `0.0 / 0.0` 折进滑动统计。 |
| 0.1.231 | `BatchNorm2d::new` / `BatchNorm1d::new` 的 `momentum` 等超参没有值域。 |
| 0.1.232 | 优化器包的值域判断全写成「越界才报错」，而 `NaN` 与任何数的比较都是假——它永远「不在界外」。 |
| 0.1.234 | `LayerNorm` / `GroupNorm` 的 `eps` 没有值域：0.1.231 只修了 `BatchNorm2d`。 |
| 0.1.235 | `eps = +inf` 被放行、整层输出静默全 0：`!(eps >= 0.0)` 只看下界。 |
| 0.1.236 | `ops.layer_norm` / `ops.batch_norm` 的 `eps~` 完全不校验——同一条判据的第五层。 |
| 0.1.237 | `Embedding::load_table` 只比形状不比 dtype：逐元素拷贝让一张 `i32` 表直接成为权重。 |
| 0.1.238 | `BatchNorm2d` 的两扇门都不查输入秩。 |
| 0.1.239 | `train.save` 能写出自己读不回来的检查点：`lr` 以 JSON 数字落盘，而 `NaN` / `+inf` 只能写成字符串。 |
| 0.1.240 | 三个调度器的 `min_lr` 地板放过 `NaN`。 |
| 0.1.241 | 两个 BCE 的 target 门放过 `NaN` 标签（越界式判据的老形状）。 |
| 0.1.242 | 「跨后端承诺」的判定域由被测的量自己决定 → 判定域搬进基线。 |
| 0.1.243 | 判定域搬进基线之后，写它的那一步仍在重新投票。 |
| 0.1.244 | PC-3 的基线记了机器指纹，判定时却从不比对。 |
| 0.1.245 | 图文档的整数有整性门，bundle 的槽号没有。 |
| 0.1.246 | `check_errors` 的反向半程把 193 条消息算成 0 条（只取第一个 `\{` 前 12 字符当锚点）→ 改取最长静态片段，剩下 29 条显式报 `hidden`。 |
| 0.1.247 | 发布门不认识的参数，被它当成「没写过」。 |
| 0.1.248 | 六个文档门对拼错的参数一句不吭：0.1.247 只收了发布门一个。 |
| 0.1.249 | 覆盖率门的三条命令行都被吞掉了。 |
| 0.1.250 | `--record=x` 把「重录基线」静默变成一次「判定并绿」。 |
| 0.1.251 | `--fix` 拼错一个字母，「修」就变成「查」，而「查」也返回 `ok: true`。 |
| 0.1.252 | 不传文件时门会拿上一次的输出判绿。 |
| 0.1.253 | 门崩溃了，报告却不存在（`readFile` 直接抛，于是没人知道门没跑）。 |
| 0.1.254 | 十一道门里只有发布门自己抄了一份命令行解析 → 抽出 `scripts/lib/argv.mjs`。 |
| 0.1.255 | 三道门在 CI 里从不跑 `--self-test`。 |
| 0.1.256 | 清单自证从「写了自检」到「自检是绿的」：第五道证据，真 spawn 一次。 |
| 0.1.257 | 退出码 0 有两种含义（断言全过 / 一行没跑）→ 第六道证据认 stdout 的结构（`selfProves`）。 |
| 0.1.258 | `bump_version` 只搬两处就报成功：版本引用实际是四处。 |
| 0.1.259 | 清单的边界是文件名：`bump_version.mjs` 不以 `check_` 开头，它的自检从没被管过。 |
| 0.1.260 | 递归豁免变成盲区：唯一没人检查的对象是检查者本人 → 改为显式 `CSIV_GATE_CHILD` 红灯。 |
| 0.1.261 | 本地镜像比 CI 短（11 道门只列 6 个，且全仓零引用）→ 第十二道门 `check_local_mirror`。 |
| 0.1.262 | 注释伪装成调用：`ci.yml` 里那句是上一轮自己写的注释，剥掉注释后计数为 0。 |
| 0.1.263 | 发布门只核三个字符串，从不核工作区 → `inspectVcs()`。 |
| 0.1.264 | 发布链路是一张更短的清单：`release.yml` 只跑一道门（R7）。 |
| 0.1.265 | 证据不许失败，就等于没有证据：三条 bench 命令全被 `|| true` 兜住。 |
| 0.1.266 | 证据不是空的，不等于证据是证据（`-s` + 5 行挡不住五行堆栈）→ 第十三道门 `check_release_evidence`。 |
| 0.1.267 | `--record` 不看你站在哪一档：ci 档的测量被原样写成参考机基线。 |
| 0.1.268 | 机器名就在手边，录制侧写的是 `?? 'unknown'`——判定侧早就真去问 `os.cpus()`。 |
| 0.1.269 | 「工作区干净」管到了不该管的文件：`.csiv/` 不在包里，于是工作流被改写成了「为了过门而提交」。 |
| 0.1.270 | 打印也算一步的话，步数就是假的（`moon version --all` 进了 `$Passes`）→ R9 `nonAssertingSteps`。 |
| 0.1.271 | tag 在 HEAD 的历史上，不等于 tag 就是 HEAD。 |
| 0.1.272 | 「不判定」要说不判定的理由，不能只报个编号（`notJudged` 从 id 数组变成对象）。 |
| 0.1.273 | 判定域变了只在 stderr 说不够：基线里要留下「谁进谁出」。 |
| 0.1.274 | 空取值不是「没传」：一个 `--k=` 能让 `--min=0`、`--since=` 把门关掉还报绿。 |
| 0.1.275 | 归档报的是字节数，不是姓名（`S124` 与 `s124` 的大小写让一天的归档放错一格）。 |
| 0.1.276 | 整机慢不会只挑几个内核：先量整机漂移，再判单项。 |
| 0.1.277 | PC-3 的漂移分支丢掉了逐项噪声补偿。 |
| 0.1.278 | PC-3 的中位漂移把 wasm 与 native 混算，把单后端退化报成「整机慢」。 |
| 0.1.279 | PC-3 的漂移门槛写成按后端的对象时静默失效，把「整机慢」翻转成 30 项假红。 |
| 0.1.280 | PC-2 的「分辨率不足」只报个数、不报名字，把判据的盲区伪装成一个数字。 |
| 0.1.281 | PC-2 把「域外」压成一个数字，混掉两种相反的事实。 |
| 0.1.282 | PC-5 的必检指标靠子串匹配，`log_softmax` 能冒充 `softmax`。 |
| 0.1.307 | 空批的 `batch_norm` 语义被钉成回归：NaN 不外泄只因输出缓冲为空，`ops/norm.mbt` 就地注明这条依赖。 |

## 风险与不做的事

| 风险 | 应对 |
|---|---|
| 覆盖率被 `#cfg(not(target="native"))` 与 `cmd/` 拉低 | 双门分账（全仓 60% / 库包 80%），理由已写入 `docs/acceptance.md` |
| WASM 目标下浮点差异 | 只承诺 `f32` 语义下的容差一致，不承诺逐位跨目标一致 |
| 三 OS 队列拥塞 | `push` 只跑 ubuntu + Windows，macOS 留给 PR 与手动触发 |
| 性能数字不可比 | 基准只报绝对耗时与环境，不设回归门 |

明确不做：`nn → ir` 的通用下沉重构、无状态调度器的状态持久化、为尚无 lowered kernel 的算子声称 WASM 支持（`Conv2d` / `MaxPool2d` / `AvgPool2d` / `BatchNorm` / `CrossEntropy` / `Einsum` / `ArgMax` 仍在排除名单内）。




