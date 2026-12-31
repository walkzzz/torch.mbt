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
| `scaled_dot_product_attention_4d expects [B, H, T, D] tensors, got` | 4-D 注意力收到任何 rank ≠ 4 的输入；消息里带三个实际形状 | 把 `[B, T, D]` 升到 `[B, H, T, D]`（单头就是 `[B, 1, T, D]`），或用 3-D 的 `scaled_dot_product_attention` | `ops/attention.mbt` |
| `attention key shape` | key 不是 `[B, H_kv, S, Dh]`（批次或头维与 query 不符）。完整文案形如 `attention key shape [1, 2, 3, 4] must be [1, 2, S, 2]`；GQA 允许 `H_kv` 整除 query 头数 | 先按 query 的 `[B, H, Dh]` 摆 key，只让 `S` 变；跨头维求注意力要先 `permute` | `ops/attention.mbt` |
| `attention value shape` | value 不是 `[B, H_kv, S, Dv]`：批次与头数须与 key 相同，`S` 必须与 key 相同，`Dv` 可以不同于 `Dh` | 值宽度自由，行数必须与 key 一致（每行一个 key）；GQA 时 value 头数须等于 key 头数 | `ops/attention.mbt` |
| `must be a multiple of key heads` | 4-D 注意力收到 GQA 形状但 query 头数 `H` 不整除 key 头数 `H_kv`（`H > 0` 且 `H_kv == 0` 也走这条；完整文案 `attention query heads 4 must be a multiple of key heads 3`） | 每个 KV 头按连续分组服务 `H / H_kv` 个 query 头，不整除时无法均分；改 `H_kv` 为 `H` 的约数，或把 query 头数调到能整除 | `ops/attention.mbt` |
| `attention query has 0 heads but key has` | query 头数为 0 但 key 头数非 0（完整文案 `attention query has 0 heads but key has 2 heads`） | 空头张量应与 key/value 同为 0 头；不要只把 query 的头轴清空 | `ops/attention.mbt` |
| `attention mask shape` | 掩码既不是 `[T, S]` 也不是 `[B, H, T, S]`，或尺寸对不上。两种文案：`... must be [3, 3]` 与 `... must be [1, 2, 3, 3]` | 只给要共享的部分：全体头共享写 `[T, S]`，逐头不同写 `[B, H, T, S]`；不接受 `[1, 1, T, S]` 这种「看起来像广播」的形状 | `ops/attention.mbt` |
| `attention mask must be [T, S] or [B, H, T, S], got rank` | 掩码 rank 是 3、1 或 0 | 同上；rank 1 的 `[S]` 掩码要自己 `reshape([1, S])` 并明确「哪一行都只是同一行」这件事 | `ops/attention.mbt` |
| `attention mask dtype` | 掩码是 `I32`/`I64`/`F16` 等第三类 dtype。完整文案形如 `attention mask dtype i32 must be bool or the score dtype f32` | 用 `BOOL`（非零 = 保留）或与分数同 dtype 的加性偏置（`-inf` 之类）；别的数值类型既不表示「保留/屏蔽」也不表示「加多少」 | `ops/attention.mbt` |
| `norm p must be at least 1` | `ops.norm` 收到 `p < 1`（含 `p = 0` 与 `-inf`）。完整文案形如 `norm p must be at least 1: a p-norm with p < 1 is not a norm (the triangle inequality fails) and its gradient at zero is unbounded, got 0.5` | 用 `p >= 1`：`p = 1` 是绝对值和、`p = 2` 是欧氏、`+inf` 是最大绝对值。「非零计数」（torch 的 `p = 0`）不是范数，要计数请用 `nonzero` 的长度 | `ops/norm_p.mbt` |
| `norm p must not be NaN` | `p` 是 `NaN`：任何比较都是 false，不显式判就一路算出 `NaN` 并把它当成「p 写错了」以外的东西 | 传一个确定的 `p`；`p` 常来自配置，校验放在读配置处 | `ops/norm_p.mbt` |
| `norm with p = inf over an empty dimension is undefined, got shape` | `p = +inf` 且归约轴长度为 0：空集没有最大值 | 有限 `p` 对空轴给 `0`（空集求和是 `0`）；要「空行是 0」就用 `p = 2`，或先判 `shape[dim] == 0` | `ops/norm_p.mbt` |
| `causal attention with T =` | `causal` 时 `T > S`：第 `S` 行之后没有任何可见 key。完整文案形如 `causal attention with T = 3 query rows over S = 2 keys leaves row 2 with no key` | 解码时 query 长度不该超过 key 长度；分块推理请把已见 token 拼进 key/value | `ops/attention.mbt` |
| `causal mask leaves query row` | 因果掩码把某一行屏蔽成空（库内自检，正常输入不会触发） | 报告给库维护者：这说明 `causal_block` 的边界算错了 | `ops/attention.mbt` |
| `attention mask leaves query row` | 掩码（与 `causal` 合取后）让某一行没有任何 key。软清单靠 `masked_fill` 填 `-1e30`，全屏蔽的行 softmax 会给均匀分布——等于用「什么都不看」算出一个看着合理的数，所以这里直接拒 | 检查 pad 掩码是否把整行都标掉了（空序列）；确实存在空行时，调用方应先剔除该样本再批量 | `ops/attention.mbt`、`ops/attention_prefill_fused.mbt` |
| `backward() needs a scalar output or an explicit seed: got shape` | 对一个非标量输出调用 `backward()`，且没有给上游梯度。完整文案形如 `backward() needs a scalar output or an explicit seed: got shape [2], which would be seeded with ones` | 要么先 `sum()` 成标量，要么用 `backward_with(seed)` 明说「我要的是 `seed · y` 的 VJP」。0.1.395 之前这里静默播 `ones`，于是 `mul(x, x).backward()` 给出的是 `d(sum)/dx`：训练照跑、loss 照降、梯度是另一个函数的梯度 | `tensor/autograd.mbt` |
| `backward seed of shape` | `backward_with(seed)` 的 seed 元素数或秩与输出不同；完整文案形如 `backward seed of shape {s} does not fit output of shape {y}`（`{s}` / `{y}` 是两边形状） | 让 seed 的形状等于输出形状（`ones(y.shape)` / `zeros(y.shape)`）；形状对不上时不会做隐式广播，因为广播后的 VJP 等于悄悄换了求和权重 | `tensor/autograd.mbt` |
| `matmul expects two rank-2 inputs` | IR 形状推断收到 rank ≠ 2 的 `matmul` | 高维批量乘法先用 `Reshape` 摊平，或改用 `Linear` | `ir/shape_infer.mbt` |
| `linear expects [..., in] and [in, out]` | `Linear` 权重不是 2 秩或末维不匹配 | 权重形状写 `[in, out]`；模块内部会转置 | `ir/shape_infer.mbt` |
| `linear_transposed needs a rank-2 weight, got rank` | `@ops.linear_transposed` 的权重不是 2 秩（0.1.431 起） | 这个入口把权重当 `[out, in]` **逐行顺序读**，靠「行连续」省掉一次物化转置；秩 3 的批量权重没有这样的行，读下去就是按错的步长爬内存，结果不对还不报错。要乘批量权重请摊平后走 `matmul` | `ops/matmul.mbt` |
| `linear_transposed needs at least one input axis` | 输入是 0 秩标量（0.1.431 起） | 末维就是被收缩的那一维；0 秩输入没有末维，取 `shape[-1]` 会越界，所以先拒。标量乘矩阵走 `matmul` 的广播，不走这条线性入口 | `ops/matmul.mbt` |
| `linear_transposed expects last dim` | 输入末维与权重 `[out, in]` 的 `in` 不符（0.1.431 起） | 行内积要求两边长度相等；不等时 `linear_row_into` 会读到行尾之外（`p < k` 只看权重那一侧），所以必须在进去之前挡住 | `ops/matmul.mbt` |
| `linear_transposed bias must be [` | 偏置不是 1 秩、或长度不等于 `out`（0.1.431 起） | 偏置按末轴广播；形状不对时 `add` 的广播会拒绝，但那时已经算完整个乘积——先把错误参数挡在 O(1) 的检查里，别让一次 typo 付一次 4.7 MB 的乘 | `ops/matmul.mbt` |
| `conv2d expects NCHW input and OIHW weight` | 卷积输入或核布局不是 NCHW / OIHW | 输入 `[N,C,H,W]`，核 `[O,I,kH,kW]` | `ir/shape_infer.mbt` |
| `max_pool2d kernel and stride must be >= 1` | 池化窗口或步长为 0 / 负数 | 窗口与步长都取正整数；要「不缩小」时用窗口 1 | `ir/shape_infer.mbt` |
| `narrow [` | `narrow` 的窗口越界：`start < 0`、`length < 0`，或 `start + length` 超过该轴长度。消息形如 `narrow [{start}, {end}) out of range for size {dim}`，其中 `{end}` 是 `start + length` 在 `Int64` 里的真值 | `start + length` 曾在 `Int32` 里算：`narrow(t, 0, 2147483647, 1)` 的上界回绕成 `-2^31`，判据通过，随后 `xdata[start * dim_stride]` 是越界读——`PanicError` 而不是 `TorchError`，调用方的 `try` 救不了。形状推断那侧抄的是同一句，两边**一起**放行（0.1.364 起两侧都用 `Int64`，消息里的上界也随之是真值 `2147483648`） | `ops/index.mbt`、`ir/shape_infer.mbt` |
| `pad result needs` | 单轴 padding 把该轴撑过 `numel_limit`（`2^31 - 1`，0.1.312 起执行侧拒；0.1.363 起形状推断用同一段 `Int64` 算术与同一句话）。消息形如 `pad result needs {N} elements on axis {k}, above the {cap} limit` | 单轴和曾是 `Int32` 加法：`pad(zeros([1,1,1]), [2147483647, 0])` 得 `2^31`，回绕成 `-2^31`，`numel_of` 跟着负，`Array::make` 的负长度以 `PanicError` 打死进程——调用方的 `try` 救不了，因为那不是 `TorchError`。推断侧晚修一版（0.1.363）时的表现是**接受**这张图并返回负数轴长（`[1, 1, -2147483648]`），下游 `numel` 为负，报出来的话与真实原因无关 | `ops/pad.mbt`、`ir/shape_infer.mbt` |
| `conv2d channel mismatch:` | 输入的通道数（`x[1]`）与权重的 `in_channels`（`w[1]`）不等。完整文案 `conv2d channel mismatch: 2 vs 1`（0.1.361 起形状推断也这么说，此前是 `conv2d channel mismatch: input 2, weight 1`） | 卷积把每个输出通道算成「对 `in_channels` 个通道求和」，两边不等意味着权重覆盖不到整条通道，多出来的那一层输入被静默丢掉。两条路各自的文案不同时，同一条错在装载期读一次、执行期再读一次，两次措辞不同会让人以为遇到两件事 | `ops/conv.mbt`、`ir/shape_infer.mbt` |
| `conv2d stride must be positive` | `conv2d` 的 `stride` 为 0 或负数（0.1.317 起在参数这一行报；0.1.360 之前形状推断说的是 `conv2d stride must be at least 1`） | 早先 0 会被下游当成「核比输入大」之外的东西：`stride = 0` 时 `(padded - k) / stride` 除零，`Int32` 上是 panic 而不是消息。判据留在参数行，是因为越界的就是调用方给的这个数 | `ops/conv.mbt`、`ir/shape_infer.mbt` |
| `conv2d padding must not be negative` | `conv2d` 的 `padding` 写成负数（0.1.317 起拒；0.1.361 起形状推断也拒）。负 padding 的语义是「裁掉边缘」而不是 pad，本实现不支持 | 此前它也不是被「不支持」拒的：`padding = -10` 让 `padded_h` 变成负数，撞上的是下游那句 `kernel larger than padded input`——**用户读到的是自己 kernel 写大了，真正的错在 padding 的符号上**，而 kernel 那一行他检查半天也是对的。同族的 `stride` 早在参数这一行报（`stride must be positive`），padding 缺了这一句。判据的价值不只在「挡住了」，还在指对了地方。**装载校验那一侧缺这条时更坏**：`padding = -1` 被算成合法的 `oh = 2`，图装载成功、第一次执行才被拒 | `ops/conv.mbt`、`ir/shape_infer.mbt` |
| `conv2d output needs` | 输出元素数超过 `numel_limit`（0.1.312 起拒；0.1.361 起形状推断用同一段 `Int64` 算术与同一句话）。消息形如 `conv2d output needs {N} elements, above the {cap} limit` | 输出尺寸原在 `Int32` 里算：`padding=1073741823` 让 `out_h` 成 `2^31-1`，`n*o*out_h*out_w` 回绕成 1，`Array::make` 拿到「合法」小长度而坐标按四十亿个位置算，越界写同样 `PanicError`。判据自己也必须防溢出：`out_h` 单独可达 `2^33`，连乘会在 `Int64` 里回绕成负数使 `> cap` 为假，所以逐步乘、越限即停。推断侧晚修一版（0.1.361）时的表现是 `padding = 2^30` 回绕成负数、报成 `conv2d window larger than padded input`——**原因被掉包成另一个参数** | `ops/conv.mbt`、`ir/shape_infer.mbt` |
| `conv2d kernel larger than padded input` | 卷积核在某一空间轴上大于补零后的输入（完整文案无数字；0.1.361 起形状推断用同一句 `InvalidArgument`，此前是 `ShapeMismatch: conv2d window larger than padded input`） | 这句话判的是「核放不进去」，所以必须排在输出尺寸除出来之前：先除后判会让 `padded - k < 0` 的商把 `out` 截成 1，越界读变成静默结果。两条路用两种错误类型时，写 `try ... catch ShapeMismatch` 的调用方在装载期抓不到它 | `ops/conv.mbt`、`ir/shape_infer.mbt` |
| `permute dims must be unique` | 置换参数里有重复维度 | 写成一个排列，例如 `[1, 0, 2]` | `ir/shape_infer.mbt` |
| `permute expects` | 置换的轴表长度与输入秩不符（完整文案 `permute expects 3 dims, got 2`，0.1.360 起执行侧也报这一句；此前执行路径走 `ops/index.mbt` 的 `permute expects 3 indices, got 2`） | 两侧对同一个坏轴表说法不同，读报错的人要为同一件事学两套词汇。判定次序一并对齐：先数轴、再判每个轴是不是整数——否则 `attrs = [0.5]` 这类输入在两条路上分别命中「轴表长度不对」与「轴不是整数」，同一张图两种解释 | `ir/shape_infer.mbt`、`ir/exec.mbt` |
| `cross_entropy expects [N, C] logits` | 交叉熵收到非 2 秩 logits | 先 `reshape([N, C])`，不要传 `[N, C, 1]` | `ops/loss.mbt` |
| `cross_entropy needs at least one sample` | 空批次（`N = 0`）上没有可平均的损失 | 空验证集不要算损失；要占位就返回 0 并跳过 `backward` | `ops/loss.mbt` |
| `cross_entropy needs at least one class` | `C = 0`：既没有 softmax 可取，也没有 `data[0]` 可读 | 检查 collate 后的类别轴；`[N, 0]` 通常意味着标签被一次过滤掉了 | `ops/loss.mbt` |
| `cross_entropy: every target is ignore_index; nothing to train on` | 整批标签都等于 `ignore_index`（默认 `-100`） | 这是「pad-only 的批次」：跳过该步，不要把它当成 loss=0 继续反向 | `ops/loss.mbt` |
| `nll_loss: every target is ignore_index; nothing to train on` | 同上，NLL 版本 | 同 `cross_entropy`：整批都是 padding 时没有可学的样本 | `ops/loss.mbt` |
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
| `topk k=\{k} out of range for size \{size}` | `topk` 的 `k` 不在 `[1, size]`；`k = size + 1` 也被拒（0.1.402 起这条校验收进统一入口，并补了边界用例） | 多要一个不存在的元素时不要靠截断，先按 `t.shape[axis]` 夹紧 `k`；`k = 0` 同样是越界，需要空结果请自己造空张量 | `ops/topk.mbt` |
| `repeat count \{r} is negative` | `repeat` 的计数列表里出现负数 | 平铺次数不能为负；不想复制就写 `1` | `ops/repeat.mbt`、`ops/repeat_fast_sprint296_wbtest.mbt` |
| `repeat needs at least \{rank} counts, got \{out_rank}` | `repeat` 的计数列表短于输入秩 | 少一个计数是 `reshape` 的语义，不是「补 1」。按右对齐补足计数：`[6]` 平铺成 `[2, 6]` 写 `[2, 1]` | `ops/repeat.mbt`、`ops/repeat_fast_sprint296_wbtest.mbt` |
| `expand cannot drop axes: source has` | `expand` 的目标形状秩小于输入秩 | `expand` 只加轴或拉伸 1，从不删轴；要减秩用 `reshape` / `squeeze` | `ops/repeat.mbt`、`ops/expand_fast_sprint299_wbtest.mbt` |
| `expand cannot widen axis \{k} from \{have} to \{want}` | 目标轴既不是源轴、也不能由 1 拉伸（`2 → 3`） | 只有长度 1 的轴可以变宽；`2 → 3` 需要采样规则，本库不提供 | `ops/repeat.mbt`、`ops/expand_fast_sprint299_wbtest.mbt` |
| `stack requires equal ranks` | `stack` 的元素秩不同 | 先对齐形状，或改用 `concat` | `ops/index.mbt` |
| `gather needs at least one axis` | rank-0 张量上调用 `gather` | 索引算子需要维度；用 `at([])` 取标量 | `ops/gather.mbt` |
| `dropout probability must be in [0, 1)` | `Dropout` 的 `p` 取 1 或负数 | 取 `[0, 1)`；要「全丢」请显式乘 0 | `nn/dropout.mbt` |
| `BatchNorm2d momentum must be in [0, 1], got` | `BatchNorm2d::new` / `BatchNorm1d::new` 的 `momentum` 越界（`1.5`、`-0.1`）或为 `NaN` | `momentum` 只在 `[0, 1]` 内有「滑动平均」的语义：`2.0` 是 `-old + 2 * new`，会一边变号一边发散；`-0.5` 把估计指向数据的反方向；`NaN` 一步就污染 `running_mean`（0.1.231 起构造即拒绝，此前每步都静默算出数据里没有的均值） | `nn/norm.mbt` |
| `BatchNorm2d eps must be finite and non-negative, got` | `BatchNorm2d::new` / `BatchNorm1d::new` 的 `eps` 为负数、`NaN` 或 `+inf`（0.1.235 起 `+inf` 也拒；`eps = 0.0` 仍合法） | `eps` 是 `var + eps` 在根号下的加数：负值让根号变虚数（`ops.sqrt` 如实报 `NaN`），`eval` 于是零除零、整层输出 `NaN`；`+inf` 让分母变 `inf`，train 与 eval 两条路径都把整层除成 0，而 running buffers 仍是**正确的统计值**——没有污染、没有 `NaN`，只有这一层不再传递信息 | `nn/norm.mbt` |
| `training state records \{step} steps` | `train.peek` / `load` 读到 `step < 0`、`+inf`、`>= 2^31` 或非整数（0.1.331 起加了上界，0.1.333 起加了整数性；此前判据是 `step < 0.0`，对 `+inf` 与小数都为假） | 计数在结构体里是 `Int32`，`to_int()` 把 `1e999` 与 `3e9` 都饱和成 `2147483647`。于是一次续训从「第 2147483647 步」开始，而所有读这个位置的调度器（`WarmupCosineLR` 的 `step / total`、`StepLR` 的 `step / step_size`）都按一个从未到达过的位置计算——学习率曲线静默错位，训练照常继续 | `train/training_state.mbt` |
| `training state records \{epoch} epochs` | 同上，`epoch` 字段（与 `step` 同一处、同一写法，0.1.331 一起改；0.1.333 起非整数同样被拒） | 同上：epoch 只增不减且进 `Int32`，饱和会把「第几轮」说成二十亿轮 | `train/training_state.mbt` |
| `training learning rate must be finite and positive` | `train.save` 的 `lr` 为 `NaN`、`+inf`、0 或负数（0.1.239 起非有限也拒；此前判据是 `lr <= 0.0`，对 `NaN` 与 `+inf` 都为假） | `lr` 以 JSON 数字写进文档，而 JSON 数字带不了 `NaN` / `±inf`：写出的是字符串哨兵 `"NaN"` / `"Infinity"`，读回用的 `document_number` 只收 `Json::Number`。于是 `save` 产出一份**自己读不回来**的检查点——第 1000 步的权重白存，恢复时才报 `IoError: training state has no numeric field lr`。`peek` 里同一个判据也改成正向写法 | `train/training_state.mbt` |
| `{what} learning rate must be positive` | `what` 为 `SGD` / `Adam` / `AdamW` / `RMSprop` / `Adagrad`；这些名字的构造器与 `set_learning_rate` 收到 `lr <= 0` 或 `NaN`（0.1.232 起拒 `NaN`；0.1.329 把七处判据收进一个 helper，消息本身不变） | 学习率必须为正；暂停训练用 `set_learning_rate` 之外的手段 | `optim/groups.mbt` |
| `{what} learning rate must be finite` | 同一批七处入口收到 `lr = +inf`（0.1.329 加）。此前判据是 `!(lr > 0.0)`，它对 `+inf` 为假，于是 `set_learning_rate(1.0 / 0.0)` 被接受、第一次更新把整张权重写成 `NaN` 或 `±inf` | 一个无穷步长不是「很大的学习率」，它是没有定义的更新；`+inf` 判在正值之后是为了让 0 与负数继续报上一句 | `optim/groups.mbt` |
| `optimizer state \{key}[\{i}][\{j}] is negative` | `key` 为 `v` / `square_avg` / `sum_squares`；`load_state_json` 读到负的二阶矩（0.1.330 起两条共用一个判据，此前只有 `square_avg` 有） | 二阶矩是平方梯度的累加，`step` 只会让它变大，负值不可能来自训练——它是被改过或由别的工具写的。Adam 拿 `sqrt(v_hat)` 当分母，负 `v` 让分母成 `NaN`，一步就把参数写成 `NaN`；`RMSprop` 一直拒同一个量，只是名字不同 | `optim/state.mbt` |
| `optimizer state records \{steps} steps` | `load_state_json` 读到 `steps < 0`、`+inf`、`>= 2^31` 或非整数（0.1.330 起加了上界，0.1.333 起加了整数性；此前判据是 `steps < 0.0`，对 `+inf` 与小数都为假） | `+inf.to_int()` 饱和成 `2147483647`：检查点自称跑了二十亿步，之后 Adam 的偏差修正恒为 1，步长与第一步相同，而这个状态写回 JSON 时还是合法的。整数性是同一处的另一半：`"steps": 1.9` 是合法 JSON 数字、有限、非负、远小于上界，`to_int()` 却直接截成 1——「第 1.9 步」被读成「第 1 步」，写回时 1.9 已经抹成 1，误差进了检查点文件而无处可查（0.1.333 修） | `optim/state.mbt` |
| `optimizer state records lr=\{lr}, which is not a usable learning rate` | `SGD` / `Adam` / `AdamW` / `RMSprop` / `Adagrad` 的 `load_state_json` 读到 `lr < 0` 或 `lr = +inf`（0.1.329 加）。`lr = 0.0` 仍合法 | 检查点里唯一的**可移动**超参是 `lr`（scheduler 会改它），所以它走的是直接赋值而不是 `require_close`；「可移动」被误当成「不必检查」。`-0.5` 让下一步反着走（`1.0 -> 1.5`），`+inf` 让下一步变 `-inf`，`0.0` 只冻住参数——最后这个是 cosine 的 `min_lr = 0` 终点，必须放行 | `optim/state.mbt` |
| `SGD momentum must be in [0, 1)` | `SGD::new` 的 `momentum` 为负、`>= 1` 或 `NaN` | 取 `[0, 1)`；`1.0` 是出去的一侧。`NaN` 只有在 0.1.232 起才被拒——此前 `momentum < 0 \|\| momentum >= 1` 两个比较对 `NaN` 都是假，速度缓冲一步成 `NaN`、之后每次更新都把参数写成 `NaN` | `optim/sgd.mbt` |
| `RMSprop alpha must be in [0, 1)` | `RMSprop::new` 的 `alpha` 为负、`>= 1` 或 `NaN` | 取 `[0, 1)`；`alpha` 是平方梯度的衰减系数 | `optim/rmsprop.mbt` |
| `RMSprop epsilon must be positive` | `RMSprop::new` 的 `eps` 为 0、负数或 `NaN` | 分母上的加数必须为正 | `optim/rmsprop.mbt` |
| `RMSprop weight decay must not be negative` | `RMSprop::new` 的 `weight_decay` 为负数或 `NaN` | 负的衰减等于把权重推向增长；不加正则给 `0.0` | `optim/rmsprop.mbt` |
| `RMSprop momentum must be in [0, 1)` | `RMSprop::new` 的 `momentum` 为负、`>= 1` 或 `NaN` | 取 `[0, 1)`；`NaN` 只有在 0.1.232 起才被拒 | `optim/rmsprop.mbt` |
| `Adagrad learning rate decay must not be negative` | `Adagrad::new` 的 `lr_decay` 为负数或 `NaN` | `step` 里的衰减率是 `lr / (1 + (step - 1) * lr_decay)`：负的 `lr_decay` 让分母在第 `1 - 1/lr_decay` 步变 0（`clr` 成 `+inf`）、之后变负（更新反向）。`NaN` 过同一个比较，第一步就把每个参数写成 `NaN`。恒定速率给 `0.0` | `optim/adagrad.mbt` |
| `Adagrad weight decay must not be negative` | `Adagrad::new` 的 `weight_decay` 为负数或 `NaN` | 同 `SGD` / `RMSprop`：L2 项进的是**梯度**，负系数把权重推向增长；而且它同时累加进 `sum_squares`，负衰减会让该坐标的速率永久性地被抬高 | `optim/adagrad.mbt` |
| `Adagrad epsilon must be positive` | `Adagrad::new` 的 `eps` 为 0、负数或 `NaN` | 分母上的加数必须为正；`eps = 0` 时梯度恒为 0 的坐标会 `0/0` 得 `NaN`，把参数写坏 | `optim/adagrad.mbt` |
| `Adagrad initial accumulator value must not be negative` | `Adagrad::new` 的 `initial_accumulator_value` 为负数或 `NaN` | 累加器是前一步的 `sqrt` 对象：负值让第一步 `sqrt(负数)` 成 `NaN`；`NaN` 起点之后每一步都是 `NaN`。预热给正数（常见 `0.1`），不做预热给 `0.0` | `optim/adagrad.mbt` |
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
| `KVCache needs at least one head, got` | `KVCache::new` 的 `heads` < 1（0.1.404 起） | 缓存按 `[B, H, S, Dh]` 存，`H = 0` 的缓存永远装不下一次 `append` | `nn/kvcache.mbt` |
| `KVCache needs a positive head_dim, got` | `KVCache::new` 的 `head_dim` < 1（0.1.404 起） | 同上；`Dh = 0` 让每一步的 key 都是空向量 | `nn/kvcache.mbt` |
| `KVCache::append expects [B, H, T, Dh] tensors, got` | `append` 收到 rank ≠ 4 的 k/v（0.1.404 起） | 传进来的是投影前的 `[B, T, D]` 时，先过 `to_heads`（`apply_cached` 已经做了） | `nn/kvcache.mbt` |
| `KVCache::append got` | 追加的 k/v 头数或头维与缓存不符（0.1.404 起）。完整文案形如 `KVCache::append got [2, 2, 1, 4] for a cache of 2 heads × 2` | 缓存归某一层所有；换层就要换缓存，不要指望它适应两种几何 | `nn/kvcache.mbt` |
| `KVCache::append needs matching key/value shapes, got` | k 与 v 的 `B`/`H`/`S` 不一致（0.1.404 起） | k 和 v 来自同一段输入，行数必须相同 | `nn/kvcache.mbt` |
| `KVCache batch` | 已缓存的批次与本次不匹配（0.1.404 起）；消息形如 `KVCache batch 1 cannot take a batch of 2` | 缓存不跨样本共享，多样本要各持一份 | `nn/kvcache.mbt` |
| `KVCache is empty, nothing to read` | 还没 `append` 就读 `keys()` / `values()`（0.1.404 起） | 先跑一次 `apply_cached`；空缓存上没有「空注意力」这种可回退的语义 | `nn/kvcache.mbt` |
| `cached attention mask must be` | `apply_cached` 的 `keep` 不是 `[past + T]` 的 1-D 布尔掩码（0.1.404 起）。完整文案形如 `cached attention mask must be [4] over all keys, got [2, 3]` | 掩码覆盖整条 key 轴；`[T, S]` 是 `apply` 的形状，不是这里的 | `nn/kvcache.mbt` |
| `cached attention leaves query row` | 掩码把某一行可见的 key 全挡掉了（0.1.404 起） | 该行无可注意力；softmax 会返回均匀分布，即「什么也没看」的平均值 | `nn/kvcache.mbt` |
| `RMSNorm needs a positive dim, got` | `RMSNorm::new` 的 `dim` 为 0 或负数（0.1.403 起） | `weight` 是 `[dim]`，`dim = 0` 建出来的层对任何输入都只能报「最后一个轴不对」，把建错层说成喂错数据。改成在构造处点名 | `nn/rmsnorm.mbt` |
| `RMSNorm eps must be finite and non-negative, got` | `RMSNorm::new` 的 `eps` 为负、`NaN` 或 `+inf`（0.1.403 起） | 负 `eps` 让根号下变负（`NaN`）、`+inf` 把整层压成 0；两者都在第一次 `apply` 才现形，而错的 `eps` 对这个层的整个生命周期都错，所以在构造处拒绝 | `nn/rmsnorm.mbt` |
| `RMSNorm expects a last axis of` | 喂给 `RMSNorm` 的张量最后一维不是构造时的 `dim`；消息里带实际形状 | 层的参数是 `[dim]`，只能乘在最后一维上；换维度就要换层，不要指望广播 | `nn/rmsnorm.mbt` |
| `RMSNorm needs at least one axis` | `RMSNorm::apply` 收到 rank 0 的标量（0.1.403 起） | 标量没有「最后一个轴」，归一化无从谈起。先 `reshape([1])` | `nn/rmsnorm.mbt` |
| `RoPE needs an even dim of at least 2, got` | `rope_theta` / `rope_table` 的 `dim` 为奇数或 < 1（0.1.403 起） | 旋转是**成对**的，奇维度最后一个槽没有搭档；参考实现同样拒绝，而不是让一个坐标不转、悄悄破坏相对位置性质 | `nn/rope.mbt` |
| `RoPE length must be non-negative, got` | `rope_table` 的 `len` 为负（0.1.403 起） | 负长度会让 `Array::make` 先炸在下游；这条把「长度是多少」直接报出来 | `nn/rope.mbt` |
| `RoPE offset must be non-negative, got` | `rope_table` / `apply_rope` 的 `offset` 为负（0.1.403 起；0.1.447 起 `apply_rope_fused` 同文案） | 负位置不是「从前面接」而是笔误；KV 缓存续写只用非负偏移 | `nn/rope.mbt`、`nn/rope_fused.mbt` |
| `RoPE expects at least a [T, dim] tensor, got` | `apply_rope` 收到 rank < 2 的输入（0.1.403 起） | `[T, dim]` 是下限：再往前的轴（batch / heads）会广播，秩不足以区分「序列」和「特征」 | `nn/rope.mbt` |
| `MultiheadAttention expects a [B, T, D] input, got` | `MultiheadAttention::apply` 收到 rank ≠ 3 的输入（0.1.403 起；此前文案是 `[1, T, D]` 且 `B > 1` 也被拒） | `[T, D]` 分不清 `T` 是批次还是序列，所以要求显式 `[1, T, D]`；`B` 现在随便给。老文案把「只支持单样本」当成契约说出去了，改文案就是在撤这条契约 | `nn/attention.mbt` |
| `MultiheadAttention expects a last axis of` | 输入最后一维 ≠ `heads * head_dim`（0.1.403 起单独成一条） | 这条以前混在形状插值里，读者只看到「形状不对」；点明期望宽度后，改 `embed_dim` 还是换输入一眼可分 | `nn/attention.mbt` |
| `MultiheadAttention needs a positive embed_dim, got` | `MultiheadAttention::new` 的 `embed_dim` 为 0 或负数（0.1.326 起） | 原有的 `embed_dim % heads != 0` 对 0 恒假——`0 % heads` 是 0，于是 0 被当成「能整除」放行，再落到 `Linear::new(0, 0)`。这条判据把名字还给调用者建错的那个参数 | `nn/attention.mbt` |
| `sampling logits need at least one axis` | `top_k_mask` / `top_p_mask` / `sample_greedy` / `sample_ids` 收到 rank-0 张量（0.1.406 起） | 标量没有「行」可抽；送进来的通常是 `sum()` 或 `mean()` 的结果，而调用方以为它是 `[1, V]`。这条判据与 `topk` / `sort` 的同名守卫一致 | `nn/sampling.mbt` |
| `top_k must be in` | `top_k_mask` 的 `k` 不在 `[1, V]`（0.1.406 起；完整文案 `top_k must be in [1, 3], got 4`） | `k = 0` 会让整行都被屏蔽，`k > V` 是「要的前 k 个比行还长」——两者都不是能算的请求。消息里带出 `V`，因为最常见的错法是把**词表大小**写成了别处的维度 | `nn/sampling.mbt` |
| `top_p must be a probability in (0, 1], got` | `top_p_mask` 的 `p` 不在 `(0, 1]`：0、负数、`NaN`、`Infinity` 都拒（0.1.406 起） | `p = 0` 看着像「只留 argmax」，但按字面意思是「质量覆盖 0」，把整行屏蔽掉会更符合算式；真正的边界语义由这里定下：`p → 0` 保留 argmax，不让空行流到下游变成「生成空白」 | `nn/sampling.mbt` |
| `temperature must be finite and positive, got` | `sample_ids` 的 `temperature` 为 0、负数、`NaN` 或 `Infinity`（0.1.406 起） | `T = 0` 对应 `1/T = inf`，softmax 在那个极限上是 one-hot，但**不是任何实数运算的取值**；贪心请走 `sample_greedy`，它是另一条路径 | `nn/sampling.mbt` |
| `sampling logits must not contain NaN, found one at flat index` | `sample_ids` 的 logits 里有 `NaN`（0.1.406 起；完整文案带 flat 下标） | `NaN` 比较恒假：argmax 会把它当成「不比当前大」而跳过，Gumbel 路径里 `NaN + g` 还是 `NaN`，两种写法都给一个**看起来正常**的 token。给下标是为了能定位到哪一层算出了 NaN | `nn/sampling.mbt` |
| `sample_ids needs one unmasked logit per row, row` | 某一行在掩码之后没有任何有限 logit（0.1.406 起；完整文案形如 `row 0 has none`） | 从前一版起掩码用 `-inf`；全 `-inf` 的行没有可采样项，静默返回 0 会把「这一层算坏了」显示成「模型偏爱第 0 个 token」 | `nn/sampling.mbt` |
| `MultiheadAttention kv_heads must be positive, got` | `MultiheadAttention::new_grouped` 的 `kv_heads` 为 0 或负数（0.1.405 起） | 0 会让 `kv_width = kv_heads * head_dim` 变成 0，`Linear::new(embed_dim, 0)` 出一张空权重，注意力退化成全零上下文却**不报错**；负数则先乘出负宽度。判据排在可整除性之前：`heads % 0` 在 MoonBit 里是未定义的除零，先拒掉 0 才不会让一个参数错误变成一次崩溃 | `nn/attention.mbt` |
| `must be divisible by kv_heads` | `MultiheadAttention::new_grouped` 的 `heads % kv_heads != 0`（0.1.405 起；完整文案 `heads 6 must be divisible by kv_heads 4`） | 不整除时 `group = heads / kv_heads` 是**截断除法**：`6 / 4` 得 1，于是 6 个 query 头里有 2 个没有任何 key 可读，展开后的形状却恰好是 `[B, 6, T, Dh]` —— 形状合法、数值是别的层的。判据点名两个参数，因为改哪一个都可能对 | `nn/attention.mbt` |
| `graph requires at least one input` | `Graph::new(0)` | 常量图也至少声明一个输入槽 | `ir/graph.mbt` |
| `is not an integer` | 索引张量里放了 `3.5` 或 `NaN`：`gather` 与 `embedding_gather` 都拒绝（完整文案 `gather index 3.5 is not an integer` / `embedding index NaN is not an integer`） | 索引张量存整数：`Double::to_int` 会把 `3.5` 截成 3、把 `NaN` 变成 0，等于静默读到另一行 | `ops/gather.mbt`、`ops/embed.mbt`、`cmd/stridedbench/main.mbt`（旧路由参照） |
| `must be an integer, got \{v}` | 图属性给了一个非整数：`softmax dim must be an integer, got 1.5`、`transpose dim0 must be an integer, got 0.5`。判据是 `v != v.floor()`，`NaN` 也落在这条（`NaN != NaN`） | 属性最后会落在一个轴、一个 stride 或一个 pool kernel 上。`Double::to_int` 会把 `1.5` 截成 1，图于是表达了一个构造者没有写下的意思 | `ir/attr.mbt` |
| `is outside the Int32 range` | 图属性的整数部分超出 `Int32`：`softmax dim 10000000000 is outside the Int32 range`、`conv2d stride 10000000000 ...`、`reshape target ...`、`take_rows index 4294967296 ...`。`inf` 也在这条（它的 `floor` 是它自己，整数检查放行） | `to_int` 不是检查型转换，它**饱和**：`2^32` 到达下游是 `2147483647`。判据若写在转换之后，测的是饱和器而不是用户的输入，消息也会回引一个调用者从未写过的数（这是 0.1.323 在 `ops/gather.mbt` 修过的同一件事，图属性这条路径当时还漏着） | `ir/attr.mbt` |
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
| `gradcheck failed for \{row.name()}: \{detail}` | `@gradcheck.assert_op_checks` / `assert_ops_check` 里某一行 `OpCheck` 不 ok（0.1.347 起 `assert_op_checks` 可单独调用并接受任意行表） | `detail` 有两种：该 op 产出了数值但误差超阈值时报 `max_abs=…, max_rel=…`；该 op 直接 raise 时报它自己的消息（此时 report 里的误差是 `empty_report` 的占位 0，打印它会把注意力引到错误的地方）。此消息此前从未被产出过——`assert_ops_check` 是唯一入口而真实表全过，两条 `detail` 分支都是零覆盖 | `gradcheck/ops_check.mbt` |
| `\{what} could not materialise \{n} output values: \{e.to_str()}` | 走不到：五个比较（`equal_mask` / `less` / `greater` / `less_equal` / `greater_equal`）经 `cmp_mask` 交给 `tracked_output` 的 `data` 长度就是 `numel_of(out_shape)`，且没有父节点，长度校验不会失败。留着是为了在 `tracked_output` 的约定变化时能就地读出问题形态；`{what}` 是调用方传进来的算子名（S258 把五次广播收成一处后，消息必须带上是哪个比较） | 把它当缺陷上报（附上元素数与内层原因）；这条本不该出现 | `ops/elementwise.mbt` |

| `slice_assign writes in place and builds no autograd edge, so it refuses tensors that require grad (dst id` | 任一侧 `requires_grad`（dst 或 src），0.1.458 起 | 这是给推理期缓冲用的就地写（KV cache 追加），它不建 tape：如果放一个需要梯度的张量进来，要么梯度静默断在这里（N-G12 的原样），要么写回旧图已读过的缓冲、`backward` 拿到一份改过的数据。拒绝比「看起来能用」便宜；训练路径继续用 `concat` | `tensor/slice_assign.mbt` |
| `slice_assign: dst rank` | 两侧秩不同 | 就地写只改 `dim` 这一段，秩不同就不是「同一块的前缀」，先 `reshape` / `unsqueeze` 对齐 | `tensor/slice_assign.mbt` |
| `out of range for rank` | `dim` 超出 `[-rank, rank)`（负值从右数） | 与 `narrow` / `gather` 同一口径的负轴规则；消息里给出原始 `dim` 与秩 | `tensor/slice_assign.mbt` |
| `on dst, and only dim` | 除 `dim` 外有维度不相等 | 只有被写的轴允许长度不同（`src.shape[dim] <= dst.shape[dim]`），其它轴必须逐维对上，否则「写进去的是一段」这件事没有定义 | `tensor/slice_assign.mbt` |
| `slice_assign: src writes` | `src.shape[dim] > dst.shape[dim]` | 源比目标还宽：不是越界偏移的问题，而是目标根本装不下，`ShapeMismatch` 与 `offset` 越界分成两条，便于调用方区分「我算错了位置」与「我算错了长度」 | `tensor/slice_assign.mbt` |
| `slice_assign: offset` | `offset < 0`，或 `offset + src.shape[dim] > dst.shape[dim]` | 写入区必须先落在界内：任何一条不满足都在**第一次写入之前**抛，不留半截写入。判定用 `Int64` 算和：`offset` 是 `Int32`，`2^31 - 1 + 3` 在 `Int32` 里回绕成负数，`offset + len > shape[d]` 于是为假（0.1.458 修，此前会带着回绕后的下标进拷贝循环） | `tensor/slice_assign.mbt` |
| `one of the tensors needed for gradient computation was modified in place after the graph was built (tensor #` | `Tensor::backward` / `backward_with` 在一张已经建好的图上调用，而图里某个父张量的缓冲区在**建图之后**被写过（0.1.398 起）：走 `set_at`、优化器 `step`、`mark_modified` 都算 | 改之前 `x.set_at([0], 10)` 之后 `backward` 照新值算、照旧图汇报：`grad[0]=20` 是「新缓冲区的导数」，却当作前向读到的那个值的梯度交给优化器。**比缺功能坏**——训练照跑、loss 照降、梯度是错的。计数器只覆盖库自己的写入口：`data[i] = v` 是对可变数组的直接写，MoonBit 没有写屏障，那条路必须由调用方补 `mark_modified()`（`limits.md` §1） | `tensor/autograd.mbt` |
| `); -1 means no padding row` | `Embedding::new(padding_idx=…)` 或 `embedding_gather(…, padding_idx=…)` 收到 `padding_idx < -1` 或 `>= 行数`（0.1.398 起）。消息形如 `Embedding padding_idx {i} outside [-1, {n}); -1 means no padding row` | `-1` 是「没有 padding 行」的哨兵值；`-2` 这类值不会等于任何索引，前向查表与反向散射都永远不命中——即一个**看起来装好了、永远不会触发**的保护。越界的正数同样不可能由索引产生，属于调用方笔误。判据放在构造点，`apply` 与 `embedding_gather` 两侧共用同一份语义 | `nn/embedding.mbt` |
| `embedding padding_idx` | `@ops.embedding_gather` 自己收到非法 `padding_idx`（同上一条判据，`nn` 之外的直调用路径，0.1.398 起） | `nn.Embedding` 是推荐入口，但 IR 的 `Embedding` 节点与 `gradcheck` 都直调这一步；只在模块层判会让绕过模块的调用把哨兵值原样传下去 | `ops/embed.mbt` |

| `has no backend: only cpu and wasm execute; the label is metadata, not a kernel` | `Tensor::to(device)` 的目标是 `CUDA(i)` / `NPU(i)`（0.1.399 起）。消息形如 `device cuda:0 has no backend: only cpu and wasm execute; the label is metadata, not a kernel` | 这条本来就该抛：`Device::CUDA` 从 0.1.x 起就有变体，`TorchError::BackendUnsupported` 也一直存在，但 `to` 从不检查——`to(CUDA(0))` 成功、`describe()` 显示 `cuda:0`、随后每个算子仍在 CPU 上算。用户以为在用 GPU，拿到更慢的 CPU 数字，没有任何提示。`from_data(device=...)` 仍接受标签：它是元数据（设备不匹配的检查、序列化都用它），被拦的是"用户要求的一次搬运" | `tensor/tensor.mbt` |
| `unknown device '` | `@tensor.deserialize` 的 `device` 字段既不是 `cpu` / `wasm`，也不匹配 `cuda:<非负整数>` / `npu:<非负整数>`（0.1.399 起解析上两个；`+`、`-`、空格、尾随字符、超出 `Int32` 的序数都仍然拒） | 写侧一直写 `Device::to_str` 的输出，读侧却只认 `cpu` / `wasm`：`.to(CUDA(0))` 过的张量存得下、读不回（改前 `probe6 #70` 写成功、`probe3 #44` 读失败）。同一份文件在写它的一侧合法、在读它的一侧损坏，报错却像"文件坏了"。序数按写侧能产出的取值精确认（前导零、正号都算不匹配），因为"接受比写侧更宽"会让手改的文档装成一个库永远不会写出的设备 | `tensor/format.mbt` |

| `loss reduction must be one of mean/sum/none, got '` | `cross_entropy` / `nll_loss` / `bce_loss` / `bce_with_logits_loss` / `mse_loss` 收到三种之外的 `reduction` 字符串（0.1.400 起）。消息形如 `loss reduction must be one of mean/sum/none, got 'average'` | 三种取值共用同一个未归约缓冲区，所以拼错一个字母不该"安静地按 mean 算"：损失的数值看着正常，而写作 `reduction="nones"` 的调用方以为拿到了逐样本损失、实际拿到标量，再按样本加权就把某一项的权重乘到了整批上。五个损失用同一句判据，调用方只需认出一次 | `ops/loss.mbt` |
| `bce_loss expects one target per prediction, got` | `bce_loss(pred, target)` 两侧元素数不同（0.1.400 起 `reduction` 参数与这句相邻，文案本身未变）。消息形如 `bce_loss expects one target per prediction, got 4 and 3` | 逻辑上只需同形，实现按 `numel` 判：`[2,2]` 的预测配 `[4]` 的目标在广播意义下也说得通，而这条路径不广播，接受它就等于按行序偷偷错配 | `ops/bce.mbt` |
| `bce_with_logits_loss expects one target per logit, got` | 同上，`bce_with_logits_loss` 侧的对应判据（0.1.400 起 `reduction` 参数与这句相邻，文案本身未变） | 与概率形式保持同一份契约：两个入口的元素数判据不能一个严一个宽，否则同一个批数据换一种形式就静默错配 | `ops/bce.mbt` |
| `bce_with_logits_loss needs at least one element` | `bce_with_logits_loss` 收到空张量（0.1.400 起与 `reduction` 相邻，文案本身未变） | `mean` 的零项均值是 `0.0/0.0` = `NaN`，会顺着 backward 污染每个参数且不报错；空集在求均值之前就拒掉 | `ops/bce.mbt` |

| `mask lives on a different device: ` | `select` / `where_` / `masked_fill` / `masked_select` 的掩码与数据不在同一设备上（0.1.401 起）。消息形如 `mask lives on a different device: cpu vs wasm` | 掩码的 dtype 放宽到 `BOOL`（S247）之后，设备成了唯一还需要一致的东西：缓冲区的读取是按扁平下标做的，跨设备的两个缓冲区在本仓没有搬运层，放过去就是读错内存。单独一句话而不是复用 `operands live on different devices`，因为前者说的是"掩码"，读报错的人不必先知道这里有一个掩码例外 | `ops/where_like.mbt` |

| `index_add needs at least one axis` | `@ops.index_add` 收到 0 维张量（0.1.407 起） | 0 维张量没有可累加的轴，`resolve_dim(0, 0)` 会落到末轴的正则化上：接受它等于给一个标量一个"第 0 行"，而那条路径的偏移计算在 `rank = 0` 时退化成对角线上的一段。拒绝在这里比在偏移表里拒绝清楚 | `ops/index_add.mbt` |
| `index_add expects src to have rank \{rank}, got \{src.rank()}` | `index_add(t, dim, index, src)` 的两侧秩不同（0.1.407 起） | `t` 与 `src` 只在 `dim` 上可以不同，秩不同时"哪一轴是 `dim`"对两侧不是同一件事；先拒绝，避免每个非 `dim` 轴的相等检查都各自错一次、报出 `src axis 0` 这种偏离真因的消息 | `ops/index_add.mbt` |
| `index_add requires equal dtypes` | 两侧 dtype 不同（0.1.407 起） | 直写 `t.data` 的累加不做类型提升，`f32` 的 `src` 加进 `f64` 的 `t` 会被 `data` 的 `Double` 存储掩盖成"精度够用"——反向还会把 `f64` 的梯度截成 `f32` 写回 `src.grad`，调用方看不出任何提示 | `ops/index_add.mbt` |
| `index_add requires equal devices` | 设备不匹配（0.1.407 起） | 直写 `t.data` 的累加不搬内存，本仓没有搬运层，跨设备的两个缓冲区放过去就是读错内存；与 `select` / `masked_fill` 的 `mask` 判据同一处理方式 | `ops/index_add.mbt` |
| `index_add needs \{blocks} source blocks on axis \{axis}, got \{src.shape[axis]}` | `index` 的长度与 `src.shape[dim]` 不等（0.1.407 起） | 块数由 `src` 决定（有多少行可以搬），`index` 决定它们各自去哪；少了哪个都会让一段 `src` 从未被读、或一次读到 `src` 之外——前者静默丢贡献（MoE 里等于某个 token 的 FFN 输出凭空消失），后者是越界读 | `ops/index_add.mbt` |
| `index_add expects src axis \{k} to be \{t.shape[k]}, got \{src.shape[k]} (only axis \{axis} may differ)` | 非 `dim` 轴不等（0.1.407 起） | 消息里点名**第一个**不相等的轴与它的两个尺寸，而不是打印两个形状：`[2,3,4]` 与 `[2,4,3]` 这种成对错位的形状，打印出来读者还要自己找哪一轴不对；另外数组的 `Show` 在本仓是 deprecated 项，`moon publish` 的 `--deny-warn` 会红 | `ops/index_add.mbt` |
| `index_add index \{index[k]} is out of range for axis \{axis} of size \{size}` | 下标解析后仍越界（0.1.407 起） | 负下标按 Python 习惯解析（`-1` 是最后一行）后再判范围，所以 `-4` 在 3 行的轴上被拒而 `-1` 通过。消息引用的是**调用方写的那个值**，不是解析后的值——否则 `-1` 越界时读者会看到 `index 3`，找不到自己写的位置。判据放在写入之前：坏下标若只表现为越界写，那就不是报错而是缓冲区越界 | `ops/index_add.mbt` |
| `tril_mask needs at least two axes` | `@ops.tril_mask` 收到 <2 维张量（0.1.407 起） | 三角只定义在最后两维上；1 维张量没有"行/列"可言，接受它就得编一个约定（当成 1×N 还是 N×1），而这个约定会静默改变掩码的方向 | `ops/index_add.mbt` |
| `causal_mask needs non-negative lengths, got \{t_len} and \{s_len}` | `@ops.causal_mask` 的任一长度为负（0.1.429 起；此前 `0` 也一并拒，消息是 `causal_mask needs positive lengths`） | 0.1.429 起 `0` 是合法形状：空批或"还没进过 key 的前缀"都真实存在，这时同形状的空掩码交给 `masked_fill` / `sdpa_4d` 是"没有位置要填"，而不是"每个 key 都被遮蔽"——后者只在 `T > 0` 而掩码为空时才成立，而那要求形状先对不上。负长度没有任何合法解释，仍然在造掩码之前拒掉 | `ops/index_add.mbt` |
| `matmul needs at least rank 2, got \{ar} and \{br}` | `@ops.matmul` 的任一操作数秩 < 2（0.1.408 起；此前 rank>2 也一并拒，消息是 `matmul expects rank-2 tensors`） | 0.1.408 起末两轴是收缩、左边是批，所以 3 维合法了；1 维张量仍然无矩阵可乘——它没有"行/列"，把 `[K]` 当 `[1,K]` 还是 `[K,1]` 是个约定，而这个约定会静默决定结果是行向量还是列向量 | `ops/matmul.mbt` |
| `matmul batch dimensions differ: \{abatch} vs \{bbatch}` | 两个操作数都是 rank>2 且批轴之积不等（0.1.408 起） | 批轴不等时逐批循环会读到另一侧之外（越界）或静默少算若干批。按**积**判而不是逐轴比：`[2,3,M,K]` 与 `[6,K,N]` 的批维在广播意义下可以对齐，逐轴比会把这种合法情形拒掉。消息给两个积，读者一眼能看出是不是"差一个 2" | `ops/matmul.mbt` |
| `repeat needs at least \{shape.length()} counts, got \{attrs.length()}` | `ir` 里 `Repeat` 节点的属性数少于输入秩（0.1.409 起） | 属性是右对齐的平铺计数，少于秩等于说「最左几轴不复制」，那是 `reshape` 不是 `repeat`；推断侧先拒，图在被接受时就报错，而不是等执行 | `ir/shape_infer.mbt` |
| `repeat count \{r} is negative` | `Repeat` 的某个计数为负（0.1.409 起） | 负计数没有「复制几次」的含义，`shape * r` 会给出负轴长，`numel` 跟着为负，报出来的话与真实原因无关 | `ir/shape_infer.mbt` |
| `repeat result needs \{grown} elements on axis \{i}, above the \{@core.numel_cap()} limit` | `Repeat` 某轴乘完计数后超过元素数上限（0.1.409 起） | 算术抬到 `Int64` 再比上限：`[65536,65536]` 类形状在 `Int32` 连乘会回绕成正数，超限就被读成合法轴长 | `ir/shape_infer.mbt` |
| `index_add expects src to have rank \{shape.length()}, got \{src.length()}` | 图里 `IndexAdd` 的 `src` 秩与 `t` 不同（0.1.410 起） | 散射按轴做，秩不同就没有「同一根轴」可言；执行侧说同一句话，图侧先拒是为了让装载期报错而不是等执行 | `ir/shape_infer.mbt` |
| `index_add expects src axis \{k} to be \{shape[k]}, got \{src[k]} (only axis \{d} may differ)` | `src` 与 `t` 在**非散射轴**上不等（0.1.410 起） | 非散射轴上 `src` 与 `t` 必须同形，否则加进去的那一块与目标每一行不同宽；被散射轴反而**允许**不同（`src` 的块数等于 index 长度，MoE 里往 2 行散 3 块是常态） | `ir/shape_infer.mbt` |
| `tril diagonal \{diag} outside [-\{cols}, \{rows}]` | 图里 `Tril` 的 `diagonal` 超出矩阵尺寸（0.1.410 起） | 出了 `[-cols, rows]` 掩码整体全 0 或全 1，写出 `1e9` 的人想问的不是这个；上界取 `rows`、下界取 `cols`，因为 `(r, c)` 只在这个带上才可能翻面 | `ir/shape_infer.mbt` |
| `tril needs at least rank 2` | 图里 `Tril` 收到 rank < 2 的输入（0.1.410 起） | 三角掩码由末两轴（行、列）定义，rank 0/1 上没有「下三角」；执行侧 `ops.tril_mask` 说 `tril_mask needs at least two axes`，图侧用同一判据的短句 | `ir/shape_infer.mbt` |

| `\{what} on a bool tensor is not defined: bool is a mask, not a number; convert it with to_dtype(f32) first` | 对 `BOOL` 张量调用 `add` / `sub` / `mul` / `div` / `neg` / `add_scalar` / `sub_scalar` / `mul_scalar` / `div_scalar`（0.1.413 起）；`what` 是调用名，五个数学一元核共用 `arithmetic` | 布尔存储曾经「塌成一个标志」并按 0/1 静默参与算术：`add(true, true)` 得 `1`（钳位）而不是 `2`，调用方看不出这不是数。本版改为入口拒绝并给出迁移路径——掩码要做算术先 `to_dtype(f32)`，那时结果 dtype 才说实话 | `ops/elementwise.mbt` |
| `causal_forbid_mask needs non-negative lengths, got \{t_len} and \{s_len}` | `ops.causal_forbid_mask` 的 `t_len` 或 `s_len` 为负（0.1.413 起；0.1.429 起 `0` 不再拒，消息由 `needs positive` 改为 `needs non-negative`） | 与 `causal_mask` 同一条规则、同一处守卫：长度为 0 给出同形状的空掩码（`masked_fill` 无可填之处，正是空序列该有的语义），负长度才拒。两个函数各自报自己的名字，这样调用方从消息就能定位是哪个极性 | `ops/index_add.mbt` |

| `one_hot needs an integer index tensor, got \{t.dtype.to_str()}` | `ops.one_hot` 的输入 dtype 不是 `I32` / `I64`（0.1.414 起） | 浮点下标只有靠 `to_int` 截断才能用：`1.5` 落进 1 号类、`NaN` 落进 0 号类，两者都在一张真实存在的类别上，调用方看不出下标本来不合法。整性守卫写在 `one_hot` 里不会亮（`I32` 构造期已截断），所以入口只拦浮点 dtype，这是唯一能拦的地方 | `ops/one_hot.mbt` |
| `one_hot needs a positive num_classes, got \{num_classes}` | `ops.one_hot` 的 `num_classes` 小于 1（0.1.414 起） | `num_classes = 0` 会产出一条宽度为 0 的类别轴：形状合法、元素为空，下游的 `argmax` 在这条轴上没有候选却不报错。零宽的类别轴没有意义，在入口拒 | `ops/one_hot.mbt` |
| `cumsum needs at least one axis` | `Cumsum` 节点收到 rank-0 输入（0.1.422 起） | 轴在属性里，rank 0 没有轴可扫；`dim_of` 在 rank 0 上只会说「dimension … out of range for rank 0」，那句话读起来像「轴号写错了」，而不是「这个张量没有轴」。所以先单独拒，再谈轴号 | `ir/shape_infer.mbt` |
| `one_hot needs a positive num_classes, got \{num_classes}` | `OneHot` 节点的 attr 0 小于 1（0.1.422 起） | 图里没有第二个操作数能带类数，宽度只能来自属性；`num_classes = 0` 会追加一条零宽轴（形状合法、元素为空），下游 `argmax` 在这条轴上没有候选却不报错。与 `ops.one_hot` 同一句话、两处各登记一行：反向门按源文件查 | `ir/shape_infer.mbt` |
| `one_hot index \{raw} outside [0, \{num_classes})` | `ops.one_hot` 的下标值小于 0 或不小于 `num_classes`（0.1.414 起） | 越界必须在转换**之前**判：`to_int` 是饱和而不是陷阱，先转再判等于在测饱和器，报出的数字也不是调用方写的那个（`inf` 会被报成一个巨大的整数）。同一口径见 `gather` / `embedding` | `ops/one_hot.mbt` |

| `nonzero needs at least one axis` | `ops.nonzero` 收到 rank-0 张量（0.1.415 起） | 标量没有坐标可报：返回 `[]` 是「一个没人能据此行动的问题的合法答案」，形状上却与 `[0, 0]` 混淆。坐标算子在入口拒，与 `index_select` / `index_add` 的 `needs at least one axis` 同一条判据 | `ops/nonzero.mbt` |
| `nonzero_indices needs at least one axis` | `ops.nonzero_indices` 收到 rank-0 张量（0.1.415 起） | 同 `nonzero`：下标列表为空与「没有轴」是两件事，先拒再谈取值 | `ops/nonzero.mbt` |
| `nonzero_indices needs a 1-D tensor or a [n, 1] column, got rank \{rank} with last axis \{t.shape[rank - 1]}` | `ops.nonzero_indices` 收到比单列更宽的张量（0.1.415 起） | 接受 `[n, 1]` 是因为 `narrow(mask, 1, j, 1)` 的真实形状如此，而非零正好是行号；`[n, e]` 若也接受就只能在「扁平下标」与「行号」之间猜一个，猜错的值仍然指向某个真实位置，读起来完全像对的。消息报 rank 与末轴长，而不是打印形状：数组 `Show` 在本仓是 deprecated 项 | `ops/nonzero.mbt` |
| `index_select needs at least one axis` | `ops.index_select` 收到 rank-0 张量（0.1.415 起） | 沿轴取片需要一根轴；标量上「取第 0 片」只有约定能定义，而约定会静默决定结果是标量还是长度 1 的向量 | `ops/nonzero.mbt` |
| `index_select index \{raw} outside [0, \{limit}) on axis \{d}` | `ops.index_select` 的下标解析负号后仍越界（0.1.415 起） | 负下标先按轴长解析（`-1` 是最后一片），再判范围；消息引用调用方写的值，`-3` 越界时报 `-3` 而非解析后的 `-1`——否则读者会去找一个自己没写过的数。判据在写入之前，坏下标不会变成越界写 | `ops/nonzero.mbt` |

| `index_select expects a rank-1 index tensor, got rank \{index.length()}` | 图里 `IndexSelect` 的索引张量秩不是 1（0.1.417 起） | 索引是「取哪些片」的列表；rank 2 就变成「按二维索引取片」，而它往哪个方向取没有定义，硬解释出来的结果仍指向真实位置，读起来完全像对的。形状规则里先拒，执行侧不会走到那条读形状的路径。与 `take_rows` 的同一条判据同一种句式，两条各报自己的名字 | `ir/shape_infer.mbt` |

| `index_select needs at least one axis` | 图里 `IndexSelect` 的数据张量是 rank-0（0.1.417 起）；eager 侧 `ops.index_select` 说同一句话（0.1.415 起） | 沿轴取片需要一根轴；标量上「取第 0 片」只有约定能定义，而约定会静默决定输出是标量还是长度 1 的向量。推断侧先拒，图在装载时就报错，而不是等执行读到空 `shape` | `ir/shape_infer.mbt` |

| `conv1d expects 3-D input and weight` | `ops.conv1d` 的输入或核不是 3 秩（0.1.421 起） | 一维卷积的契约是 `[N, C, L]` × `[O, C, K]`。4 秩输入不是「更通用」，而是「把哪两根轴当空间」没有定义；硬挑末两轴会静默给出与 `conv2d` 同名不同义的结果 | `ops/conv1d.mbt` |
| `conv1d stride must be positive` | `ops.conv1d` 的 `stride` 小于 1（0.1.421 起） | 与 `conv2d` 同一条判据：`stride = 0` 的 `(padded - k) / 0` 在 `Int` 上是除零，先拒。参数自己越界就在参数这一行报，不把读者引到下游的「核比输入大」 | `ops/conv1d.mbt` |
| `conv1d padding must not be negative` | `ops.conv1d` 的 `padding` 小于 0（0.1.421 起） | 负 padding 是「裁掉边缘」，不是 pad；本仓不支持裁边。不判的话它会撞在「核比补过的输入长」上，读者会去找一个自己没写过的核尺寸 | `ops/conv1d.mbt` |
| `conv1d kernel larger than padded input` | `ops.conv1d` 的核长超过 `L + 2·padding`（0.1.421 起） | 先判再除：核超出的量小于 `stride` 时，整除会截断成 1 个输出并读到补边之外。判据与 `conv2d` 同一处、同一顺序，只是报自己的名字 —— 调用方看到的是 `conv1d`，不是它内部委托的那一层 | `ops/conv1d.mbt` |
| `conv1d channel mismatch: \{c} vs \{c2}` | `ops.conv1d` 的输入通道数与核的第二维不等（0.1.421 起） | 与 `conv2d` 同一个 `ShapeMismatch` 错误类：这是形状对不上，不是参数越界。消息同时给两个数，读者不必回看形状 | `ops/conv1d.mbt` |
| `group_norm eps must be finite and non-negative, got \{eps}` | `ops.group_norm` 的 `eps` 为负、`NaN` 或 `+inf`（0.1.421 起） | `eps` 在开方号下：负数与 `NaN` 会把这个方差以下的整片张量变成 `NaN`，`+inf` 则把整片除成 0。层的守卫盖不到直接调 `ops.group_norm` 的那条门，所以入口自己判，与 `layer_norm` / `batch_norm` 同一句 | `ops/norm.mbt` |
| `group_norm expects at least a rank-2 tensor (batch, channels)` | `ops.group_norm` 收到 rank 0 或 rank 1（0.1.421 起） | 组是通道轴上的划分，rank 1 没有通道轴可以切；`eps` 与组数的判据都通过之后才判这一条，所以报的是形状而不是参数 | `ops/norm.mbt` |
| `group_norm num_groups must be positive, got \{num_groups}` | `ops.group_norm` 的 `num_groups` 小于 1（0.1.421 起） | `num_groups = 0` 会让 `C % 0` 除零；单独一句而不是复用它下面的「不整除」，因为这是参数自身越界，与通道数无关 | `ops/norm.mbt` |
| `group_norm num_groups must divide the channel count: \{c} channels into \{num_groups} groups` | `ops.group_norm` 的 `num_groups` 不整除通道数（0.1.421 起） | 报在 `num_groups` 上而不是让 `C` 报错：写错组数的人不该被告知去改输入形状。得数是 `C / G`，不整除时「最后一组少几个通道」没有定义 | `ops/norm.mbt` |
| `group_norm affine parameters must match channels: \{t.numel()} vs \{c}` | `ops.group_norm` 的 `gamma` 或 `beta` 元素数不等于通道数（0.1.421 起） | 仿射是**逐通道**的，但广播按尾轴对齐：长度写错的 `[L]` 会在 rank 3 上报形状错、在 rank 2 上恰好算对。入口先按元素数判，两个数都报 | `ops/norm.mbt` |
| `group_norm normalizes over an empty set: \{c} channels into \{num_groups} groups over \{rest} trailing elements` | `ops.group_norm` 的归一化集合为空（`C = 0` 或某条尾轴为 0，0.1.421 起） | 空集上均值是 `0/0`：不拒就是一张全 `NaN` 的输出，而它的形状完全合法，下游要到第一次 `clip_grad_norm` 才发现。`mean_dim` 自己会拒，但措辞指向 `mean_dim`；这里报出是哪两段乘积为零 | `ops/norm.mbt` |
| `unknown dtype tag \{tag} in a binary tensor` | 二元张量的 dtype 标签不在表内 | 标签是 1..7 的整数，读到别的数说明载荷不是这个版本写的；先报标签而不是拿它去猜 dtype | `tensor/binary.mbt` |
| `unknown device tag \{tag} in a binary tensor` | 二元张量的 device 标签不在表内 | 与 dtype 同一条理由：标签越界时拒绝，比落到某个默认设备更可查 | `tensor/binary.mbt` |
| `not a binary tensor: \{total} bytes is shorter than the 8-byte magic` | 载荷短于 8 字节的魔数 | 长度先判：再往下读会把越界读错当成长度不符 | `tensor/binary.mbt` |
| `not a binary tensor: expected magic '\{bin_tensor_magic}'` | 魔数不匹配 | 按字节比较而不是解码成字符串：`Bytes::to_unchecked_string` 只对来自字符串的字节安全 | `tensor/binary.mbt` |
| `binary tensor version \{version} is not \{bin_tensor_version}` | 二元张量版本不符 | 版本在魔数之后、其它字段之前判，旧写入方与损坏的载荷因此报的是版本而不是某个长度 | `tensor/binary.mbt` |
| `binary tensor is truncated before the dtype tag` | 载荷在 dtype 标签前结束 | 每个字段前都单独判长度，消息指出是哪一个字段，读者不必从总长度倒推 | `tensor/binary.mbt` |
| `binary tensor is truncated before the device tag` | 载荷在 device 标签前结束 | 理由同上：字段级截断有字段级的名字 | `tensor/binary.mbt` |
| `binary tensor is truncated before the rank` | 载荷在 rank 前结束 | rank 决定后面要读多少字节，缺它无法继续 | `tensor/binary.mbt` |
| `binary tensor has negative rank \{rank}` | rank 为负 | 全 0xFF 的四个字节读出 -1；负秩不是「空形状」，是写坏了 | `tensor/binary.mbt` |
| `binary tensor is truncated: rank \{rank} needs \{rank * 4} shape bytes` | 形状段长度不够 | 按 rank 反推的形状字节数先判，避免逐维读时才发现越界 | `tensor/binary.mbt` |
| `binary tensor has negative dimension \{d}` | 某一维为负 | 负维度会让 numel 变成负数，进而把长度校验算成负数比较 | `tensor/binary.mbt` |
| `binary tensor is truncated before the requires_grad flag` | 载荷在 requires_grad 标志前结束 | 字段级截断；标志缺省不能当 false 猜 | `tensor/binary.mbt` |
| `binary tensor is truncated before the name length` | 载荷在名字长度前结束 | 名字长度是变长段的第一个整数，缺它无法定位数据段 | `tensor/binary.mbt` |
| `binary tensor has negative name length \{name_len}` | 名字长度为负 | 负长度会被 `clamped_view` 夹成空段，名字静默丢失 | `tensor/binary.mbt` |
| `binary tensor is truncated: name needs \{name_len} bytes` | 名字段长度不够 | 与数据段同一口径：先判长度再切片 | `tensor/binary.mbt` |
| `binary tensor name is not valid utf-8` | 名字段不是合法 UTF-8 | 名字是唯一一段文本：解码失败就拒，而不是让坏的 `String` 流到下游 | `tensor/binary.mbt` |
| `binary tensor claims \{numel} values, more than one payload can hold` | 声明的元素数超过单个载荷上限 | `Bytes::length` 是 `Int32`，超限的声明不可能成立；先拒，避免按它去分配 | `tensor/binary.mbt` |
| `binary tensor is truncated before its data` | 数据段起点已越过载荷末尾 | 头部长度加起来比总长度还大时单独报一句，避免落到「数据字节数不符」的误导 | `tensor/binary.mbt` |
| `binary tensor holds \{remaining} data bytes, a \{@core.shape_to_str(shape)} \{dtype.to_str()} tensor needs \{numel * 8L}` | 数据段字节数与形状不符 | 同时报出实际与应有字节数：截断与多余尾字节是两种不同的损坏 | `tensor/binary.mbt` |
| `module '\{model.name()}' reports \{names.length()} parameter names for \{params.length()} parameters` | 模块报的名字数与张量数不等 | 两者必须一一对应；不等只能说明该模块的实现写错了，继续下去会按下标错配 | `nn/named.mbt` |
| `module '\{model.name()}' leaves parameter \{i} unnamed` | 某个参数没有名字 | 空名字会让两个槽位都以空串出现，按名装载时无法区分 | `nn/named.mbt` |
| `module '\{model.name()}' names two parameters '\{name}' (slots \{j} and \{i})` | 同一模块内两个参数重名 | 重名会让按名装载把同一个值写进两个槽位；报出两个下标，便于定位是哪一层拼错了路径 | `nn/named.mbt` |
| `state dict holds \{entries.length()} entries, module '\{model.name()}' has \{names.length()} parameters` | 状态条目数与参数量不等 | 数量先判：少一条与多一条都在写任何参数之前停下 | `nn/named.mbt` |
| `state dict holds two entries named '\{entry.0}'` | 状态里两个条目同名 | 查表 semantics 是「后者覆盖前者」；不拒就会静默丢掉一个条目 | `nn/named.mbt` |
| `state dict has no entry for '\{name}'` | 状态缺少某个参数名 | 按名找槽位必然有缺口的可能；报缺的那一个，而不是含糊的形状错 | `nn/named.mbt` |
| `state dict entry '\{name}' is \{@core.shape_to_str(tensor.shape)}, parameter is \{@core.shape_to_str(target.shape)}` | 条目的形状与参数不符 | 写进活张量前判形状；两个形状都报，读者不必回看 | `nn/named.mbt` |
| `not a module state: \{total} bytes is shorter than the 8-byte magic` | 状态载荷短于 8 字节 | 与张量载荷同一顺序：长度、魔数、版本、计数 | `nn/checkpoint.mbt` |
| `not a module state: expected magic '\{state_bin_magic}'` | 状态魔数不匹配 | 字节比较：切片不是来自字符串的 `Bytes`，解码成字符串不安全 | `nn/checkpoint.mbt` |
| `module state is truncated before the version and entry count` | 状态在版本与计数前结束 | 头部固定 16 字节，缺一段就无法解析 | `nn/checkpoint.mbt` |
| `module state version \{version} is not \{state_bin_version}` | 状态版本不符 | 版本先于计数判：否则新版本的计数会被旧读法当成条目数 | `nn/checkpoint.mbt` |
| `module state has negative entry count \{count}` | 条目计数为负 | 负数计数会让循环一次都不跑并报「尾字节」；报计数本身 | `nn/checkpoint.mbt` |
| `module state is truncated before an entry name` | 状态在条目名之前结束 | 循环里每个字段前单独判，消息指名字段 | `nn/checkpoint.mbt` |
| `module state has negative name length \{name_len}` | 条目名长度为负 | 负长度会被夹成空名字 | `nn/checkpoint.mbt` |
| `module state is truncated: an entry name needs \{name_len} bytes` | 条目名长度不够 | 与张量载荷同一口径：先判长度再切 | `nn/checkpoint.mbt` |
| `module state is truncated before an entry payload` | 状态在条目载荷前结束 | 名字读完、载荷长度没读到时单独报一句 | `nn/checkpoint.mbt` |
| `module state has negative payload length \{payload_len}` | 条目载荷长度为负 | 负长度会被夹成空段，`Tensor::from_bytes` 随后报魔数错，掩盖真正的原因 | `nn/checkpoint.mbt` |
| `module state is truncated: entry '\{name}' needs \{payload_len} bytes` | 条目载荷长度不够 | 报出条目名：一个坏条目不该让读者去数前面有几条 | `nn/checkpoint.mbt` |
| `module state entry name is not valid utf-8` | 条目名不是合法 UTF-8 | 键要参与查表，坏串不能进表 | `nn/checkpoint.mbt` |
| `module state has \{total - at} unused bytes after \{count} entries` | 条目读完后仍有剩余字节 | 多余尾字节通常意味着写入方版本不同或被拼接；静默忽略会让「读到哪」变得不可解释 | `nn/checkpoint.mbt` |

## 排查顺序

1. 先看前缀：`ShapeMismatch` 是形状对不上，`InvalidArgument` 是参数取值不合法，二者处理方式不同。
2. 再用消息正文定位到上表：形状类先打印 `shape` / `strides`，参数类先看调用点常量。
3. 若消息不在表内，用 `git grep '<消息片段>'` 找实现；找不到说明版本与文档不一致，按 `CHANGELOG.md` 对版本。
