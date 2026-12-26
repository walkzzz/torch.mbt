# 错误信息速查

本页把运行期最常见的 `TorchError` 文案对上原因与处理方式。每条消息都能在右列的源文件里
逐字找到，`scripts/check_errors.mjs` 在 CI 里核对这件事：**文档里的消息不再存在于源码时，
构建失败**——否则读者按报错搜索会搜到一条早已改写的提示。

反方向同样被核：**本次改动新增的 `raise` 消息必须出现在本表里**（`errors-gate@2` 用
`git diff` 只看新增行）。本表是「最常见」的精选，不是全量清单，所以门禁不追历史文案；
新增一条面向使用者的拒绝时，顺手在上表加一行，CI 才放行。带 `\{...}` 插值的消息按静态
前缀匹配，前缀短于 12 字符不参与判定。

「实现位置」一列可以写多个文件（用顿号分隔）：**首项是这条消息原文所在的文件，必须在里面
逐字找到**；其余位置是同一判据的其它实现，它们的文案常常不同（`CosineAnnealingLR min_lr
must be in [0, base]` 与 `plateau min_lr must be in [0, base)` 是同一个判据），所以只要求
文件存在，门禁把它们列进 `sameJudge` 而不判红。不同文案不要写成 `got …` 这种省略——
省略号会让下一个人以为这里收敛成了同一条，而读者是照消息原文搜索的。

反方向（源码 → 本表）除了查「12 字符以上的静态片段」，还会查**短消息**：没有 12 字符的
单一片段、但有两段 4 字符以上的静态文字时，这两段必须同时出现在本页——`op \{a} expects \{b}
inputs, got \{c}` 没有够长的单一锚点，`expects` 与 `inputs, got` 合起来却足以定位。两者都
不成立的消息（含没有插值的短字符串）会列进 `reverse.hiddenItems`，并写明「差几个字符」；
它们常常只是错误值里的标签，不是给使用者看的文案，所以只提示不阻断。

消息在错误值里的完整形式是 `InvalidArgument: <消息>` 或 `ShapeMismatch: <消息>`，
`e.to_str()` 输出带前缀；`catch` 里用 `e.to_str().contains(...)` 做分支时不要带前缀匹配。

| 触发时的消息 | 触发条件 | 处理 | 实现位置 |
|---|---|---|---|
| `matmul expects two rank-2 inputs` | IR 形状推断收到 rank ≠ 2 的 `matmul` | 高维批量乘法先用 `Reshape` 摊平，或改用 `Linear` | `ir/shape_infer.mbt` |
| `linear expects [..., in] and [in, out]` | `Linear` 权重不是 2 秩或末维不匹配 | 权重形状写 `[in, out]`；模块内部会转置 | `ir/shape_infer.mbt` |
| `conv2d expects NCHW input and OIHW weight` | 卷积输入或核布局不是 NCHW / OIHW | 输入 `[N,C,H,W]`，核 `[O,I,kH,kW]` | `ir/shape_infer.mbt` |
| `max_pool2d kernel and stride must be >= 1` | 池化窗口或步长为 0 / 负数 | 窗口与步长都取正整数；要「不缩小」时用窗口 1 | `ir/shape_infer.mbt` |
| `pad result needs` | 单轴 padding 把该轴撑过 `numel_limit`（`2^31 - 1`，0.1.312 起拒）。消息形如 `pad result needs {N} elements on axis {k}, above the {cap} limit` | 单轴和曾是 `Int32` 加法：`pad(zeros([1,1,1]), [2147483647, 0])` 得 `2^31`，回绕成 `-2^31`，`numel_of` 跟着负，`Array::make` 的负长度以 `PanicError` 打死进程——调用方的 `try` 救不了，因为那不是 `TorchError` | `ops/pad.mbt` |
| `conv2d padding must not be negative` | `conv2d` 的 `padding` 写成负数（0.1.317 起拒）。负 padding 的语义是「裁掉边缘」而不是 pad，本实现不支持 | 此前它也不是被「不支持」拒的：`padding = -10` 让 `padded_h` 变成负数，撞上的是下游那句 `kernel larger than padded input`——**用户读到的是自己 kernel 写大了，真正的错在 padding 的符号上**，而 kernel 那一行他检查半天也是对的。同族的 `stride` 早在参数这一行报（`stride must be positive`），padding 缺了这一句。判据的价值不只在「挡住了」，还在指对了地方 | `ops/conv.mbt` |
| `conv2d output needs` | 输出元素数超过 `numel_limit`（0.1.312 起拒）。消息形如 `conv2d output needs {N} elements, above the {cap} limit` | 输出尺寸原在 `Int32` 里算：`padding=1073741823` 让 `out_h` 成 `2^31-1`，`n*o*out_h*out_w` 回绕成 1，`Array::make` 拿到「合法」小长度而坐标按四十亿个位置算，越界写同样 `PanicError`。判据自己也必须防溢出：`out_h` 单独可达 `2^33`，连乘会在 `Int64` 里回绕成负数使 `> cap` 为假，所以逐步乘、越限即停 | `ops/conv.mbt` |
| `permute dims must be unique` | 置换参数里有重复维度 | 写成一个排列，例如 `[1, 0, 2]` | `ir/shape_infer.mbt` |
| `cross_entropy expects [N, C] logits` | 交叉熵收到非 2 秩 logits | 先 `reshape([N, C])`，不要传 `[N, C, 1]` | `ops/loss.mbt` |
| `cross_entropy needs at least one sample` | 空批次（`N = 0`）上没有可平均的损失 | 空验证集不要算损失；要占位就返回 0 并跳过 `backward` | `ops/loss.mbt` |
| `cross_entropy needs at least one class` | `C = 0`：既没有 softmax 可取，也没有 `data[0]` 可读 | 检查 collate 后的类别轴；`[N, 0]` 通常意味着标签被一次过滤掉了 | `ops/loss.mbt` |
| `nll_loss needs at least one sample` | 空批次上算 NLL | 同 `cross_entropy`：跳过这一步，不要在空集上取平均 | `ops/loss.mbt` |
| `nll_loss needs at least one class` | `C = 0` 的 log-probabilities | 同 `cross_entropy`：先确认类别轴非空 | `ops/loss.mbt` |
| `nll_loss expects one target per sample` | `target` 长度与 `N` 不一致（短 target 以前会越界读） | 校验 `target.numel() == logits.shape[0]`；`[N]` 标签不要带多余轴 | `ops/loss.mbt` |
| `target class` | 目标值不是整数（`1.5`、`NaN`）或越界（`-0.5`、`5` 而 `C = 3`）；0.1.228 之前检查跑在截断之后，`-0.5` 会被读成第 0 类。同一句也由 `accuracy` / `top_k_accuracy` / `confusion_matrix` 抛出（0.1.229 起，前缀是各自的名字），指标里截断不报错、只会把命中数算高 | 标签用整数张量（`dtype=I32`）构造，别把浮点列直接当类别；类别编码从 0 起且 `< C` | `ops/loss.mbt`、`train/metrics.mbt` |
| `layer_norm eps must be finite and non-negative, got` | 直接调 `ops.layer_norm` 时 `eps` 为 `NaN`、负数或 `+inf`（0.1.236 起拒；`eps = 0.0` 仍合法） | 走 `nn` 层会被 `LayerNorm::new` 拦；直接调 ops 才落到这条。`eps` 进 `sqrt(variance + eps)`：`NaN` 与负值让整层 `NaN`，`+inf` 让输出全是 0 而看起来正常 | `ops/norm.mbt` |
| `Embedding table must hold floating-point values, got` | `Embedding::load_table` 收到 `i32` / `i64` / `bool` 表（0.1.237 起拒；`f32` / `f16` / `bf16` 表仍合法） | 装载是逐元素拷贝，表里的值直接成为权重：整数表会把 `1, 2, 3…` 当向量装进去，`apply` 照常返回一个看着正常的输出。`f16` / `bf16` 表允许——它们的值在 `f32` 权重里精确可表示，与检查点装载的口径一致 | `nn/embedding.mbt` |
| `batch_norm eps must be finite and non-negative, got` | 直接调 `ops.batch_norm` 时 `eps` 为 `NaN`、负数或 `+inf`（0.1.236 起拒；`eps = 0.0` 仍合法） | 同 `layer_norm`：`sqrt(var + inf) = inf` 把整批除成 0，而层里折出的统计值仍是正确的 | `ops/norm.mbt` |
| `BatchNorm2d expects a 4-D tensor` | `BatchNorm2d::apply` 收到非 4 秩输入（0.1.238 起在层入口就拒；`BatchNorm1d` 委托同一句） | train 分支走 `ops.batch_norm`、eval 分支把 running 统计 reshape 成 `[1,c,1,1]` 再广播，两条都按 4 秩写死。此前 eval 分支收 rank-2 输入会**广播出更多元素**（`[2,2]` 进、8 个元素出）而不报错 | `nn/norm.mbt` |
| `BatchNorm2d running statistics need a 4-D tensor` | 直接调 `BatchNorm2d::update_running` 时输入不是 4 秩（0.1.238 起拒） | 这个函数是公开的，且直接读 `shape[1]`..`shape[3]`：此前传 rank-1 会越界读，在 wasm 上是 `RuntimeError: unreachable`，整进程崩。`apply` 会先查秩，但护不住直接调用 | `nn/norm.mbt` |
| `batch_norm expects a 4-D tensor` | `BatchNorm2d` 收到非 4 秩输入 | 一维特征用 `BatchNorm1d`，它内部补轴 | `ops/norm.mbt` |
| `layer_norm expects at least a rank-1 tensor` | `LayerNorm` 收到 rank-0 输入 | 至少给一维；标量没有「末维」可归一 | `ops/norm.mbt` |
| `topk needs at least one axis` | rank-0 张量上调用 `topk` | `topk` 只在末轴取值，rank-0 没有末轴 | `ops/topk.mbt` |
| `stack requires equal ranks` | `stack` 的元素秩不同 | 先对齐形状，或改用 `concat` | `ops/index.mbt` |
| `gather needs at least one axis` | rank-0 张量上调用 `gather` | 索引算子需要维度；用 `at([])` 取标量 | `ops/gather.mbt` |
| `dropout probability must be in [0, 1)` | `Dropout` 的 `p` 取 1 或负数 | 取 `[0, 1)`；要「全丢」请显式乘 0 | `nn/dropout.mbt` |
| `BatchNorm2d momentum must be in [0, 1], got` | `BatchNorm2d::new` / `BatchNorm1d::new` 的 `momentum` 越界（`1.5`、`-0.1`）或为 `NaN` | `momentum` 只在 `[0, 1]` 内有「滑动平均」的语义：`2.0` 是 `-old + 2 * new`，会一边变号一边发散；`-0.5` 把估计指向数据的反方向；`NaN` 一步就污染 `running_mean`（0.1.231 起构造即拒绝，此前每步都静默算出数据里没有的均值） | `nn/norm.mbt` |
| `BatchNorm2d eps must be finite and non-negative, got` | `BatchNorm2d::new` / `BatchNorm1d::new` 的 `eps` 为负数、`NaN` 或 `+inf`（0.1.235 起 `+inf` 也拒；`eps = 0.0` 仍合法） | `eps` 是 `var + eps` 在根号下的加数：负值让根号变虚数（`ops.sqrt` 如实报 `NaN`），`eval` 于是零除零、整层输出 `NaN`；`+inf` 让分母变 `inf`，train 与 eval 两条路径都把整层除成 0，而 running buffers 仍是**正确的统计值**——没有污染、没有 `NaN`，只有这一层不再传递信息 | `nn/norm.mbt` |
| `training state records \{step} steps` | `train.peek` / `load` 读到 `step < 0`、`+inf`、`>= 2^31` 或非整数（0.1.331 起加了上界，0.1.333 起加了整数性；此前判据是 `step < 0.0`，对 `+inf` 与小数都为假） | 计数在结构体里是 `Int32`，`to_int()` 把 `1e999` 与 `3e9` 都饱和成 `2147483647`。于是一次续训从「第 2147483647 步」开始，而所有读这个位置的调度器（`WarmupCosineLR` 的 `step / total`、`StepLR` 的 `step / step_size`）都按一个从未到达过的位置计算——学习率曲线静默错位，训练照常继续 | `train/training_state.mbt` |
| `training state records \{epoch} epochs` | 同上，`epoch` 字段（与 `step` 同一处、同一写法，0.1.331 一起改；0.1.333 起非整数同样被拒） | 同上：epoch 只增不减且进 `Int32`，饱和会把「第几轮」说成二十亿轮 | `train/training_state.mbt` |
| `training learning rate must be finite and positive` | `train.save` 的 `lr` 为 `NaN`、`+inf`、0 或负数（0.1.239 起非有限也拒；此前判据是 `lr <= 0.0`，对 `NaN` 与 `+inf` 都为假） | `lr` 以 JSON 数字写进文档，而 JSON 数字带不了 `NaN` / `±inf`：写出的是字符串哨兵 `"NaN"` / `"Infinity"`，读回用的 `document_number` 只收 `Json::Number`。于是 `save` 产出一份**自己读不回来**的检查点——第 1000 步的权重白存，恢复时才报 `IoError: training state has no numeric field lr`。`peek` 里同一个判据也改成正向写法 | `train/training_state.mbt` |
| `{what} learning rate must be positive` | `what` 为 `SGD` / `Adam` / `AdamW` / `RMSprop`；这些名字的构造器与 `set_learning_rate` 收到 `lr <= 0` 或 `NaN`（0.1.232 起拒 `NaN`；0.1.329 把七处判据收进一个 helper，消息本身不变） | 学习率必须为正；暂停训练用 `set_learning_rate` 之外的手段 | `optim/groups.mbt` |
| `{what} learning rate must be finite` | 同一批七处入口收到 `lr = +inf`（0.1.329 加）。此前判据是 `!(lr > 0.0)`，它对 `+inf` 为假，于是 `set_learning_rate(1.0 / 0.0)` 被接受、第一次更新把整张权重写成 `NaN` 或 `±inf` | 一个无穷步长不是「很大的学习率」，它是没有定义的更新；`+inf` 判在正值之后是为了让 0 与负数继续报上一句 | `optim/groups.mbt` |
| `optimizer state \{key}[\{i}][\{j}] is negative` | `key` 为 `v` / `square_avg`；`load_state_json` 读到负的二阶矩（0.1.330 起两条共用一个判据，此前只有 `square_avg` 有） | 二阶矩是平方梯度的累加，`step` 只会让它变大，负值不可能来自训练——它是被改过或由别的工具写的。Adam 拿 `sqrt(v_hat)` 当分母，负 `v` 让分母成 `NaN`，一步就把参数写成 `NaN`；`RMSprop` 一直拒同一个量，只是名字不同 | `optim/state.mbt` |
| `optimizer state records \{steps} steps` | `load_state_json` 读到 `steps < 0`、`+inf`、`>= 2^31` 或非整数（0.1.330 起加了上界，0.1.333 起加了整数性；此前判据是 `steps < 0.0`，对 `+inf` 与小数都为假） | `+inf.to_int()` 饱和成 `2147483647`：检查点自称跑了二十亿步，之后 Adam 的偏差修正恒为 1，步长与第一步相同，而这个状态写回 JSON 时还是合法的。整数性是同一处的另一半：`"steps": 1.9` 是合法 JSON 数字、有限、非负、远小于上界，`to_int()` 却直接截成 1——「第 1.9 步」被读成「第 1 步」，写回时 1.9 已经抹成 1，误差进了检查点文件而无处可查（0.1.333 修） | `optim/state.mbt` |
| `optimizer state records lr=\{lr}, which is not a usable learning rate` | `SGD` / `Adam` / `AdamW` / `RMSprop` 的 `load_state_json` 读到 `lr < 0` 或 `lr = +inf`（0.1.329 加）。`lr = 0.0` 仍合法 | 检查点里唯一的**可移动**超参是 `lr`（scheduler 会改它），所以它走的是直接赋值而不是 `require_close`；「可移动」被误当成「不必检查」。`-0.5` 让下一步反着走（`1.0 -> 1.5`），`+inf` 让下一步变 `-inf`，`0.0` 只冻住参数——最后这个是 cosine 的 `min_lr = 0` 终点，必须放行 | `optim/state.mbt` |
| `SGD momentum must be in [0, 1)` | `SGD::new` 的 `momentum` 为负、`>= 1` 或 `NaN` | 取 `[0, 1)`；`1.0` 是出去的一侧。`NaN` 只有在 0.1.232 起才被拒——此前 `momentum < 0 \|\| momentum >= 1` 两个比较对 `NaN` 都是假，速度缓冲一步成 `NaN`、之后每次更新都把参数写成 `NaN` | `optim/sgd.mbt` |
| `RMSprop alpha must be in [0, 1)` | `RMSprop::new` 的 `alpha` 为负、`>= 1` 或 `NaN` | 取 `[0, 1)`；`alpha` 是平方梯度的衰减系数 | `optim/rmsprop.mbt` |
| `RMSprop epsilon must be positive` | `RMSprop::new` 的 `eps` 为 0、负数或 `NaN` | 分母上的加数必须为正 | `optim/rmsprop.mbt` |
| `RMSprop weight decay must not be negative` | `RMSprop::new` 的 `weight_decay` 为负数或 `NaN` | 负的衰减等于把权重推向增长；不加正则给 `0.0` | `optim/rmsprop.mbt` |
| `RMSprop momentum must be in [0, 1)` | `RMSprop::new` 的 `momentum` 为负、`>= 1` 或 `NaN` | 取 `[0, 1)`；`NaN` 只有在 0.1.232 起才被拒 | `optim/rmsprop.mbt` |
| `Adam epsilon must be positive` | `Adam::new` 的 `eps` 为 0、负数或 `NaN`（0.1.232 起；此前完全不查） | `step` 里算的是 `lr * m_hat / (sqrt(v_hat) + eps)`：负的 `eps` 让分母变 0（除零得 `inf`）或变号（更新反向），一步就把参数带偏 | `optim/adam.mbt` |
| `SGD weight decay must not be negative` | `SGD::new` 的 `weight_decay` 为负数或 `NaN`（0.1.328 起；此前 `lr` / `momentum` / `nesterov` 三条都判，只有这一条不判） | `step` 里算的是 `grad = grad + weight_decay * p`：负系数是**把权重推向增长**。实测参数量 1.0、显式零梯度、`lr = 1.0`、`weight_decay = -0.5` 走一步得 1.5——「正则」让权重长了 50%。`NaN` 过同一个 `!= 0.0` 判断，第一步就把每个参数写成 `NaN`，之后的 `NaN` loss 看起来像数据问题。`Adam` / `AdamW` / `RMSprop` 早已拒这一条，`SGD` 是同一族里漏掉的那份实现 | `optim/sgd.mbt` |
| `Adam weight decay must not be negative` | `Adam::new` 的 `weight_decay` 为负数或 `NaN`（0.1.232 起；此前完全不查） | 负的 `weight_decay` 在 L2 一支里等于把权重推向增长。要「不加正则」给 `0.0` | `optim/adam.mbt` |
| `AdamW betas must be in [0, 1)` | `adamw` 的 `beta1`/`beta2` 越界或 `NaN`（0.1.232 起；此前 `adamw` 只查学习率） | 同 `Adam`：`0 <= beta < 1`，`NaN` 一并拒绝 | `optim/adam.mbt` |
| `AdamW epsilon must be positive` | `adamw` 的 `eps` 为 0、负数或 `NaN`（0.1.232 起） | 同 `Adam`：分母上的加数必须为正 | `optim/adam.mbt` |
| `AdamW weight decay must not be negative` | `adamw` 的 `weight_decay` 为负数或 `NaN`（0.1.232 起） | decoupled 衰减在负值时等于加法；要「不加正则」给 `0.0` | `optim/adam.mbt` |
| `StepLR base learning rate must be positive` | `StepLR::new` 的 `base` 为 0、负数或 `NaN`（0.1.233 起拒 `NaN`）。同一句在 `ExponentialLR` / `CosineAnnealingLR` / `LinearWarmup` / `WarmupCosineLR` 里以各自前缀出现，`ReduceLROnPlateau` 的对应句是 `plateau base learning rate must be positive` | 基础学习率必须为正。`NaN` 一旦进来，之后每次调度都把学习率乘成 `NaN`；`NaN <= 0.0` 是假，所以这类判断对它是放行的 | `optim/scheduler.mbt`、`optim/plateau.mbt` |
| `StepLR gamma must be in (0, 1]` | `StepLR::new` 的 `gamma` 为 0、负数、`> 1` 或 `NaN`（0.1.233 起拒 `NaN`）；`ExponentialLR` 同句 | 取 `(0, 1]`：`gamma = 1` 是「不衰减」，`> 1` 是增长。`NaN` 会让每一步的乘子都是 `NaN` | `optim/scheduler.mbt` |
| `CosineAnnealingLR min_lr must be in [0, base]` | `CosineAnnealingLR::new` 的 `min_lr` 为负数、`> base` 或 `NaN`（0.1.240 起拒 `NaN`）。同一判据在 `WarmupCosineLR` 与 `ReduceLROnPlateau` 里以 `WarmupCosineLR min_lr must be in [0, base)` / `plateau min_lr must be in [0, base), got …` 出现，三个都是半开或闭区间的**地板** | 地板不是只在训练末尾才用：`CosineAnnealingLR` / `WarmupCosineLR` 每个 epoch 的速率都是 `min_lr + (base - min_lr) * (…)`，一个 `NaN` 地板让 epoch 0 之后的每一步都用 `NaN` 学习率写参数。原判据 `min_lr < 0.0 \|\| min_lr >= base` 对 `NaN` 两侧都为假，所以三处全放行 | `optim/scheduler.mbt`、`optim/plateau.mbt` |
| `bce_loss targets must be in [0, 1], got \{t}` | `bce_loss` 的 `target` 为负数、`> 1` 或 `NaN`（0.1.241 起拒 `NaN`）。logits 形式以 `bce_with_logits_loss targets must be in [0, 1], got …` 说同一句话，区间同为闭的 `[0, 1]` | 标签不是超参，它来自数据：一个缺失或解析失败的标注在强转成浮点张量后就是 `NaN`。原判据 `t < 0.0 \|\| t > 1.0` 对 `NaN` 两侧都为假，于是整个 batch 的 loss 变成 `NaN`（下一步所有参数都拿到 `NaN` 更新），而梯度数组里只有那一个元素是 `NaN`——从输出看不出问题在标签 | `ops/bce.mbt` |
| `plateau factor must be in (0, 1)` | `ReduceLROnPlateau::new` 的 `factor` 为 0、负数、`>= 1` 或 `NaN`（0.1.233 起拒 `NaN`） | 取 `(0, 1)`：每次降档把基准乘上它 | `optim/plateau.mbt` |
| `plateau state records seen=\{seen}` | `ReduceLROnPlateau::load_state_json` 读到 `seen` 为 `+inf`、`>= 2^31` 或非整数（0.1.332 起判范围，0.1.333 起判整数性）。同一判据、同一句话形覆盖另外三个计数器，原文分别是 `plateau state records bad=\{bad}`、`plateau state records cooldown_left=\{cooldown_left}`、`plateau state records reductions=\{reductions}`；负数仍报 `plateau state records a negative counter`（`IoError`） | 四个计数器都是 `Int32`，`to_int()` 饱和而非报错：`1e999` 与 `3e9` 都变成 `2147483647`，与真的数到二十亿无法区分。`bad` 一旦饱和就恒大于 `patience`，续训第一个没进步的 epoch 立刻降档、一路降到 `min_lr`；`cooldown_left` 或 `reductions` 饱和则相反——之后永远不再降档。两种都是「看似在训练、学习率曲线已经死了」 | `optim/plateau_state.mbt` |
| `lr_scale entries must be positive, got` | `uniform_lr_scale` / `grouped_lr_scale` / `lr_scale_or_ones` 的缩放值为 0、负数或 `NaN`（0.1.233 起拒 `NaN`） | 缩放是乘数：0 让参数冻死、负值反向、`NaN` 一步污染该组全部参数 | `optim/groups.mbt` |
| `arange step must be positive` | `arange` 的 `step` 为 0、负数或 `NaN`（0.1.233 起拒 `NaN`） | `NaN` 步长曾让 `ceil((end - start) / step)` 得 `NaN`、`NaN.to_int()` 得 0，于是**静默返回空张量**——一个无法与「区间本来就空」区分的结果 | `tensor/create.mbt` |
| `arange start must be finite` | `arange` 的 `start` 为 `NaN` 或 `±inf`（0.1.309 起拒） | 此前 `start` 从来没被要求有限：`(end - start) / step` 得 `NaN`，`ceil(...).to_int()` 得 0，于是**成功返回空张量**，形状与「区间本来就空」一模一样。空区间是合法答案，所以调用方拿到 `[0]` 时无法区分「范围是空的」和「参数不是数」 | `tensor/create.mbt` |
| `arange end must be finite` | `arange` 的 `end` 为 `NaN` 或 `±inf`（0.1.309 起拒） | 同上：非有限的 `end` 让长度算成 0，静默返回空张量。`±inf` 不是「很长」，是「长度无法表示」 | `tensor/create.mbt` |
| `arange step must be finite` | `arange` 的 `step` 为 `+inf`（0.1.309 起拒；`NaN` 与非正数已由上一行拦下） | 「`step` 必须是正数」拦不住 `+inf`——`inf > 0` 为真。`(end - start) / inf` 是 0，于是同样静默返回空张量 | `tensor/create.mbt` |
| `arange range needs` | `arange` 算出的长度超过 `numel_limit`（`Int32` 上限，`2147483647`），或 `(end - start) / step` 溢出成 `NaN` / `±inf`（0.1.310 起拒）。消息形如 `arange range needs {N} elements, above the {limit} limit` | 旧实现的长度直接 `ceil(...).to_int()`：`arange(0.0, 4.0e9)` 的 `4e9` 回绕成负数，又被 `if n < 0 { 0 }` 吞成 0，`numel([0])` 完全合法——**上限判据拿到的是回绕后的形状，永远不会有话说**，调用方拿到一个空张量。另一种回绕方向（`1.0e10` → `1410065408`）会让 `numel` 认为形状合法并真的去分配十几 GB：写在参数里的量词错误被读成一次合法的大分配 | `tensor/create.mbt` |
| `early stopping min_delta must not be negative, got` | `EarlyStopping::new` 的 `min_delta` 为负数或 `NaN`（0.1.233 起拒 `NaN`） | 负的容差会让「没进步」也算进步；`NaN` 容差下 `loss < best - NaN` 恒假，停止器永不触发也永不报错 | `train/early_stop.mbt` |
| `LayerNorm epsilon must be finite and non-negative, got` | `LayerNorm::new` 的 `eps` 为负数、`NaN` 或 `+inf`（0.1.234 起拒前两档，0.1.235 起连 `+inf` 一起拒；`eps = 0.0` 仍合法） | `eps` 进 `sqrt(variance + eps)`：`NaN` 让整层输出全 `NaN`，`-1` 让所有方差小于 1 的行变 `NaN`，`+inf` **静默返回全 0**——输出有限、看起来像层把输入抹平了 | `nn/norm.mbt` |
| `LayerNorm needs a positive normalized_shape, got` | `LayerNorm::new` 的 `normalized_shape` 为 0 或负数（0.1.234 起拒） | 0 会建出 `gamma.numel() = 0` 的层，`apply` 必然 `ShapeMismatch`；负数此前靠 `ones([-1])` 报 `negative dimension in shape`，那是「形状写错」的口径，不是「层配置写错」 | `nn/norm.mbt` |
| `GroupNorm epsilon must be finite and non-negative, got` | `GroupNorm::new` 的 `eps` 为负数、`NaN` 或 `+inf`（0.1.235 起 `+inf` 也拒；`eps = 0.0` 仍合法） | 同 `LayerNorm`：`NaN` 与负值让整层输出 `NaN`，`+inf` 返回全 0 | `nn/groupnorm.mbt` |
| `Conv2d in_channels must be positive` | `Conv2d::new` 的 `in_channels` 为 0 或负数（0.1.326 起；此前 `Conv2d::new` 五个尺寸参数一个都不查） | 0 通道建出 `[out, 0, k, k]` 的核，`numel` 为 0——**合法形状**，于是 `Init::fans` 照常除、`apply` 照常跑，卷积退化成「把 bias 铺开」。同族的 `MaxPool2d` / `AvgPool2d` / `Embedding` / `GroupNorm` / `LayerNorm` / `LSTMCell` / `GRUCell` / `Dropout` 都一直在构造期拒 | `nn/conv.mbt` |
| `Conv2d out_channels must be positive` | 同上，`out_channels` 为 0 或负数（0.1.326 起） | 0 个输出通道的层没有任何参数含义，`apply` 返回空张量而不是报错 | `nn/conv.mbt` |
| `Conv2d kernel must be positive` | `Conv2d::new` 的 `kernel_size` 为 0 或负数（0.1.326 起）。负数此前由 `ones([.., -1, ..])` 报成 `negative dimension in shape`——那是「形状写错」的口径，不是「层配置写错」 | `kernel_size = 0` 原来最安静：空核累加不出任何东西，卷积变成「把 bias 广播到网格上」，而输出网格还**比输入更大**（输出高是 `padded_h - k + 1`，`k = 0` 每边多一格可达），实测 `ones([1,1,4,4])` 过 `Conv2d(1,1,0)` 得到 `[1,1,5,5]`、25 个格子全是同一个 bias 值。这一层能训练，梯度全是 0 | `nn/conv.mbt` |
| `Conv2d stride must be positive` | `Conv2d::new` 的 `stride` 为 0 或负数（0.1.326 起） | 此前构造放行，`apply` 时才由 `@ops.conv2d` 报 `conv2d stride must be positive`——晚一次调用，且消息点名的是 op，不是调用者建错的层 | `nn/conv.mbt` |
| `Conv2d padding must not be negative` | `Conv2d::new` 的 `padding` 为负数（0.1.326 起） | 与 `conv2d padding must not be negative`（0.1.317）同一句话，前移到构造期：建出来的层永远不可能被 apply 成功 | `nn/conv.mbt` |
| `Linear in_features must be positive` | `Linear::new` 的 `in_features` 为 0 或负数（0.1.326 起；此前不查） | `[out, 0]` 是空张量、`numel` 0、`fans` 照常除，`matmul` 算 `[N,0] @ [0,out]` 得到**全是 bias 的输出**：形状全对、梯度全 0，一个 typo 变成一个学到死的常量层 | `nn/linear.mbt` |
| `Linear out_features must be positive` | 同上，`out_features` 为 0 或负数（0.1.326 起） | `[0, in]` 的层输出空张量，同样一路合法到 `apply` | `nn/linear.mbt` |
| `BatchNorm2d needs a positive num_features, got` | `BatchNorm2d::new` / `BatchNorm1d::new` 的 `num_features` 为 0 或负数（0.1.326 起；此前只查 `momentum` 与 `eps`） | 0 通道的归一化层四个缓冲全是空张量，构造成功、`numel` 合法，直到第一次 `apply` 才失败 | `nn/norm.mbt` |
| `BatchNorm1d needs a positive num_features, got` | `BatchNorm1d::new` 的 `num_features` 为 0 或负数（0.1.327 起；0.1.326 时这条参数由委托的 `BatchNorm2d` 报，文案说的是 `BatchNorm2d`） | `BatchNorm1d` 的算术确实全部转给 `BatchNorm2d`，但**归责不该跟着转**：写了 `BatchNorm1d::new(0)`、代码里根本没有 `BatchNorm2d` 的调用者，被告知「BatchNorm2d needs a positive num_features」——排查方向被带到一层他没写过的代码上（与 0.1.325 的 `accum` 报 `epoch_batches:`、0.1.317 的负 padding 报 `kernel larger than padded input` 同形：判据拒得对，名字说的是别的对象） | `nn/batchnorm1d.mbt` |
| `TransformerBlock needs a positive embed_dim, got` | `TransformerBlock::new` 的 `embed_dim` 为 0 或负数（0.1.327 起） | `ffn_dim` 默认 0，意思是「4 × embed_dim」，于是 `embed_dim = 0` 让派生宽度也是 0，ffn 那条判据先命中：`TransformerBlock::new(0, 2)` 曾答「needs a positive ffn width」——`ffn_dim` 是调用者留在**默认值**上的那个参数。新判据排在 ffn 之前，两个同时越界时先被点名的是真正出错的那个（与 `accum` 一族把 `batch_size` 判据排到 `micro_batch` 之前同一条） | `nn/transformer.mbt` |
| `TransformerBlock needs at least one head` | `TransformerBlock::new` 的 `heads` 为 0 或负数（0.1.327 起） | 此前这条由委托的 `MultiheadAttention` 报（`MultiheadAttention needs at least one head`）。写了 `TransformerBlock`、代码里没有 `MultiheadAttention` 的调用者被送到另一层去排查；委托该转的是算术，不是归责。`embed_dim ... must be divisible by heads ...` 不动：它同时点名两个参数，方向本来是对的 | `nn/transformer.mbt` |
| `MultiheadAttention needs a positive embed_dim, got` | `MultiheadAttention::new` 的 `embed_dim` 为 0 或负数（0.1.326 起） | 原有的 `embed_dim % heads != 0` 对 0 恒假——`0 % heads` 是 0，于是 0 被当成「能整除」放行，再落到 `Linear::new(0, 0)`。这条判据把名字还给调用者建错的那个参数 | `nn/attention.mbt` |
| `graph requires at least one input` | `Graph::new(0)` | 常量图也至少声明一个输入槽 | `ir/graph.mbt` |
| `is not an integer` | 索引张量里放了 `3.5` 或 `NaN`：`gather` 与 `embedding_gather` 都拒绝（完整文案 `gather index 3.5 is not an integer` / `embedding index NaN is not an integer`） | 索引张量存整数：`Double::to_int` 会把 `3.5` 截成 3、把 `NaN` 变成 0，等于静默读到另一行 | `ops/gather.mbt`、`ops/embed.mbt` |
| `must be an integer, got \{v}` | 图属性给了一个非整数：`softmax dim must be an integer, got 1.5`、`transpose dim0 must be an integer, got 0.5`。判据是 `v != v.floor()`，`NaN` 也落在这条（`NaN != NaN`） | 属性最后会落在一个轴、一个 stride 或一个 pool kernel 上。`Double::to_int` 会把 `1.5` 截成 1，图于是表达了一个构造者没有写下的意思 | `ir/exec.mbt` |
| `is outside the Int32 range` | 图属性的整数部分超出 `Int32`：`softmax dim 10000000000 is outside the Int32 range`、`conv2d stride 10000000000 ...`、`reshape target ...`、`take_rows index 4294967296 ...`。`inf` 也在这条（它的 `floor` 是它自己，整数检查放行） | `to_int` 不是检查型转换，它**饱和**：`2^32` 到达下游是 `2147483647`。判据若写在转换之后，测的是饱和器而不是用户的输入，消息也会回引一个调用者从未写过的数（这是 0.1.323 在 `ops/gather.mbt` 修过的同一件事，图属性这条路径当时还漏着） | `ir/exec.mbt` |
| `batch_size must be positive, got` | `train_epoch_accum` / `train_epoch_mse_accum` / `fit_validated_accum` 收到 `batch_size <= 0`。文档里完整文案是 `batch_size must be positive, got 0` | 这条判据以前不存在。`micro_batch > batch_size` 排在它前面，于是 `batch_size = 0` 被报成「micro_batch 8 exceeds batch_size 0」——`micro_batch` 是默认值，完全合法；越界的是 `batch_size`。判据拒得对，话说的是另一个参数（与「conv2d 负 padding 报 kernel larger than padded input」同形）。`batching.mbt` / `evaluate.mbt` / `confusion.mbt` / `regress.mbt` 一直各有这条判据，只有 `accum` 一族把它交给了下游的 `epoch_batches` | `train/accum.mbt`（另见 `train/accum_validated.mbt`） |
| `planning requires at least one backend` | 规划时传入空后端列表 | 至少给 `CpuRefBackend`，否则没有可分配的目标 | `ir/planner.mbt` |
| `needs \{n} elements, above the` | 形状的元素乘积超出 `Int32`（完整文案 `shape [...] needs N elements, above the 2147483647 limit`）：`zeros([65536, 65536])`、广播出 `[65536, 65536]` 的逐元素运算、声明该形状的图节点 | 张量用 `Int32` 寻址，超过就没有合法下标。缩小某一轴，或把数据切开分批处理；`0` 轴仍然合法（`[65536, 65536, 0]` 是空张量）。`0.1.316` 起 `ops/util.mbt` 的 `numel_of` 也按这一句拒（此前是 Int32 累乘、静默回绕成 0）；0.1.320 起 `tensor/view.mbt` 的私有 `numel_of` 同样（`reshape` 不再把越限目标放行给下游）。三份实现现在同一判据 | `core/shape.mbt`、`ir/graph.mbt`、`ops/util.mbt`、`tensor/view.mbt` |
| `uniform expects finite bounds, got low=` | `uniform` 的 `low` 或 `high` 是 `NaN` / `±Infinity`（完整文案带两侧取值） | 取有限边界；无穷区间没有可采样的分布。有限性先于大小顺序判定，因为 `NaN` 会让顺序比较两边都假 | `tensor/create.mbt` |
| `uniform expects low <= high, got low=` | `uniform` 的 `low > high`（完整文案带两侧取值） | 交换两个边界；`low == high` 是合法的单点区间，返回常量 | `tensor/create.mbt` |
| `cat needs at least one axis` | `cat` 收到 rank-0 输入 | 标量没有可拼接的轴；用 `concat` 或先 `unsqueeze` 补一维 | `tensor/view.mbt` |
| `cat requires equal dtypes` | `cat` 的输入 dtype 不同（如 `i32` 块拼 `f32` 块） | 结果只取第一个块的 dtype，混拼会静默截断（3.7 → 3）；先 `to_dtype` 对齐 | `tensor/view.mbt` |
| `cat requires equal devices` | `cat` 的输入分处不同设备 | 结果只落在第一个块的设备上，搬过去的块不再有来源；先 `to_device` 对齐 | `tensor/view.mbt` |
| `cat result needs` | 各块首轴之和超过 `numel_limit`（`2^31 - 1`，0.1.311 起拒）。消息形如 `cat result needs {N} rows in the first axis, above the {cap} limit` | 首轴曾是 `Int32` 累加：四个 `[2^30, 0]`（`numel` 为 0，实际不分配）拼起来的首轴本应 `2^32`，回绕成 `0`，而 `numel_of([0, 0])` 也是 `0`——缓冲区大小与回绕后的形状互相印证，`cat` 静默返回一个 `[0, 0]` 空张量。`@core.numel` 能拒这种形状，但它只看 `out_shape`，拿到的已是回绕值 | `tensor/view.mbt` |
| `concat result needs` | 拼接轴上 `a.shape[d] + b.shape[d]` 超过 `numel_limit`（`2^31 - 1`，0.1.313 起拒）。消息形如 `concat result needs {N} elements on axis {d}, above the {cap} limit` | 这条轴曾是 `Int32` 加法：两块各 `2^30` 行的空张量（`numel` 为 0）拼起来是 `2^31`，回绕成 `-2^31`，下游 `@core.numel` 报的是 `negative dimension in shape`——**用户看到「负维度」，真相是「首轴装不下」**，排查被带到错的方向。`cat`（`tensor/view.mbt`）在 0.1.311 修的是同一族的另一份实现，`concat` 这条当时没跟着改 | `ops/index.mbt` |
| `model weight entry slot \{n} is not an integer` | `model_from_json_string` 的某个 weight entry 的 `slot` 是 `0.5`、`-0.5`、`NaN` 或超出 `Int32` 范围（0.1.245 起）。同一判据 `n != n.floor()` 早在 `ir/serialize.mbt::ints_of` 里用于图文档的整数字段 | `slot` 是**输入槽号**，`Double::to_int` 会截断：`0.5` 与 `-0.5` 都变成槽 0。文件里写着一个本 bundle 不存在的槽号，却能装载成功，权重被绑到文档从未提过的输入上；`Model::new` 那道「负槽号必须拒」的检查在 JSON 这条路径上从未被执行过 | `ir/model.mbt` |
| `shape entries must be integers, got \{n}` | `@tensor.deserialize` 的 `shape` 数组里某项是小数（`2.5`、`0.5`、`-0.5`，0.1.334 起） | 张量文档是所有文档的底：模型权重、checkpoint、优化器状态、训练状态全都是张量文档。`"shape": [2.5]` 配两个 `data` 元素，截断成 `[2]` 之后与数据长度正好吻合，`checksum` 又只对 `data` 求和——两条防线都看不见它，文档于是装载成一个形状与它自己所述不同的张量；下次保存时 `2.5` 已抹成 `2`，文档原本写的是什么再也查不到。符号与乘积仍交给 `@core.numel`（`negative dimension in shape` 原句不动），这里只判整数性 | `tensor/format.mbt` |
| `data entry \{n} is not representable as \{dtype.to_str()}` | `@tensor.deserialize` 的 `data` 里某项是该文档 `dtype` 装不下而不失真的值（0.1.335 起）：`i32` / `i64` 收了小数，或 `bool` 收了 0、1 之外的值 | 文档自己写了 `dtype`，却给出一个该 dtype 存不住的值，这是文档自相矛盾。**`checksum` 看不见它**——checksum 是求和，截断往往不改和：`i32` 的 `[1.5, -1.5]` 截断前后都是 0，而篡改者写下的正是他预期的那个和。判据用 `DType::cast_value`（存储精度的唯一执行点），`cast_value(n) == n` 恰好就是「这个 dtype 装得下 n」。浮点 dtype 不判：`serialize` 写出的值已经是本 dtype 的精度，手写的 `f32` 文档写 `0.1` 历来是接受并取整的 | `tensor/format.mbt` |
| `fingerprint mismatch on load: data is reordered or corrupted` | `@tensor.deserialize` 里 `fingerprint` 字段存在且与数据重算的位置加权和不符（0.1.336 起）。字段缺失不报——旧版本文档仍能加载 | `checksum` 是求和，凡是**保住总和**的失真都在它量程外：`[1, 2]` 重排成 `[2, 1]` 仍是 3，换成 `[0, 3]` 还是 3，两种都装载成功，得到一个文档并未描述的张量。这是同一堵墙的第三次（0.1.334 的 `shape`、0.1.335 的 `dtype` 也藏在「和不变」后面）。位置加权把顺序分开：`[1, 2]` 得 5，`[2, 1]` 得 4，`[0, 3]` 得 6。写成**追加字段**而不是换掉 `checksum`，是为了让旧文档继续可读 | `tensor/format.mbt` |
| `fingerprint is present but not a number: a document that carries one must state it numerically` | `@tensor.deserialize` 里 `fingerprint` 字段存在，但它的值不是数字（字符串、`null`、数组等，0.1.340 起）。**字段整个缺失仍然放行** | 0.1.336 起 `fingerprint` 是重排检测，而 0.1.336 的实现对「字段存在但不是数字」是当作没有——等于一句话关掉检测：`"fingerprint":5` 改成 `"fingerprint":"x"`，再把 `data` 重排，装载成功、无任何提示。`checksum` 那边「非数字则重算」是 v0.1.32 之前的兼容窗口（见 `format_wbtest.mbt`），`fingerprint` 没有这段历史，所以从宽改严。**已知边界**：把字段整个删掉同样能绕过——存在性无法区分「旧文档」与「被剥掉字段的新文档」，那需要文档级版本号，本版没做 | `tensor/format.mbt` |
| `confusion_matrix class count changed between batches: \{classes} then \{width}` | `@train.confusion_matrix` 里某个批次的 logits 列数与首批不同（0.1.343 起） | 混淆矩阵的 `classes` 曾按批覆盖，矩阵用**最后一批**的宽度分配、`pairs` 却含前批的 `predicted`——前批的预测被放到一张它不曾存在的网格上。实测（S187）：`[2,2]` 批后接 `[2,3]` 批，4 个样本得到 3×3 矩阵、`classes()` 报 3、无任何提示。同族检查 `confusion_matrix visited no samples` 管「一个样本都没有」，本条管「样本有但类别数变了」 | `train/confusion.mbt` |

## 排查顺序

1. 先看前缀：`ShapeMismatch` 是形状对不上，`InvalidArgument` 是参数取值不合法，二者处理方式不同。
2. 再用消息正文定位到上表：形状类先打印 `shape` / `strides`，参数类先看调用点常量。
3. 若消息不在表内，用 `git grep '<消息片段>'` 找实现；找不到说明版本与文档不一致，按 `CHANGELOG.md` 对版本。