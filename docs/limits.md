# 使用边界与已知限制

本页把「实测出来的边界」集中在一处：每条都指向仓库里能跑的证据文件，而不是凭印象的注意事项。
申报与验收时按这张表核对，比在读完整套文档后自己拼结论更省事。

## 1. 数值与 dtype

| 边界 | 行为 | 证据 |
|---|---|---|
| `F16` 只有 11 位有效位 | `0.1` 存成 `0.0999755859375`；`0.1 + 0.2` 一次取整后是 `0.300048828125` | `ops/mixed_precision_wbtest.mbt` |
| `BF16` 只有 8 位有效位 | `0.1` 存成 `0.10009765625`；`1234.5` 存成 `1232`；`matmul` 误差上界 `5e-3` | `ops/bf16_dtype_wbtest.mbt` |
| 非浮点 `softmax` | `I32` / `BOOL` 输入抛 `InvalidArgument: softmax expects a float dtype, got i32`，不做静默截断 | `ops/bf16_dtype_wbtest.mbt` |
| 存储饱和 | `1e39` 存进 f32 变 `Infinity`，不做 clamp | `ops/stable_at_scale_wbtest.mbt` |
| 跨后端 `exp` | `wasm`/`js` 的快速实现比 native libm 低 1 个 f32 ulp，故 softmax 断言宽度取 `1.5e-7` | `ops/stable_at_scale_wbtest.mbt` |
| `log` 的下限 | 非正输入返回有限下限 `-1e30`（f32 存成 `-1.0000000150474662e30`），**不是** `-inf`，与 PyTorch 不同：`-inf` 会让后续减法立刻变 `NaN`，有限下限让算术保持有定义 | `ops/empty_norm_wbtest.mbt`、`ops/elementwise.mbt` |
| 非有限输入的归一化 | `Infinity` 进入 `softmax` / `log_softmax` 时该切片全为 `NaN`（`max = Infinity`，`Inf - Inf` 不是数），不做 clamp；`log_softmax` 的 `exp` 饱和同理 | `ops/empty_norm_wbtest.mbt`、`ops/stable_at_scale_wbtest.mbt` |
| `NaN` 的归约语义 | 比较类归约**按 NaN 传播**：`max` / `min`（含 `Tensor::max_value` / `min_value`）、`argmax`、`row_argmax`、`max_pool2d` 只要输入里有一个 NaN 就给出 NaN（`argmax` 系列给出该 NaN 的索引），与 NaN 的位置无关。`NaN > m` 与 `NaN < m` 同时为假，只靠比较的扫描会让「同一个多重集换个顺序」得到不同的最大值（0.1.210 之前如此）；`softmax` 本来就是任意位置的 NaN 都进 `exp` 与求和，现在两边一致 | `ops/nan_best_wbtest.mbt`、`train/nan_row_argmax_wbtest.mbt` |
| `max_pool2d` 的窗口初值 | 窗口扫描从**窗口内第一个元素**起算，不用 `-1e308` 常量：全 NaN 窗口得 `NaN`（不是被夹成 `-inf`），全 `-inf` 窗口保持 `-inf`，梯度落在窗口内第一个最大值上（并列时也如此） | `ops/nan_best_wbtest.mbt` |
| `sqrt` 的定义域 | 负输入给 `NaN`（`sqrt(-1)`、`sqrt(-4)` 不再是 `0`），`sqrt(0) = 0` 且原点梯度取 `0`（`0.5 / sqrt(0)` 是无穷，这条零梯度是有意取的），负输入的梯度同样是 `NaN`，好让反向也暴露出定义域错误。此前的 `x <= 0 → 0` 守卫是为原点梯度写的，却把整个负半轴夹成了 `0`——一个跑飞的参数在每个开方处静默变成 0 | `ops/domain_edges_wbtest.mbt` |
| `relu` 的 `NaN` | `relu` 就是 `max(x, 0)`，与上面的归约口径一致：`relu(NaN) = NaN`（前向与梯度都是），不再走 `else` 分支夹成 `0`。若不做这一步，`relu` 会成为整个模型里唯一能把 NaN 吃掉的地方 | `ops/domain_edges_wbtest.mbt` |
| 索引张量必须是整数 | `gather` / `embedding_gather` 的索引张量存整数：`3.5`、`-0.5`、`NaN` 抛 `InvalidArgument: … is not an integer`；`+inf` 仍报 `IndexOutOfBounds`。不用 `to_int` 的截断兜底：它把 `3.5` 读成第 3 行、把 `NaN` 读成第 0 行，反向再把梯度累加到那一行 | `ops/embed_index_wbtest.mbt` |
| 批统计入口要 4 秩 | `BatchNorm2d::apply` 与 `BatchNorm2d::update_running` 都要求 4 秩输入（0.1.238）：`apply` 的 eval 分支此前会把 `[2,2]` 广播成 8 个元素的输出而不报错，`update_running` 直接读 `shape[3]`、传 rank-1 会 `RuntimeError: unreachable` 把整进程带走。`ops.batch_norm` 自己那句 `batch_norm expects a 4-D tensor` 保留（两扇门各自报自己的名字） | `nn/batchnorm_rank_sprint89_wbtest.mbt` |
| BCE 的 target 要有限 | `bce_loss` 与 `bce_with_logits_loss` 的 `target` 必须在闭区间 `[0, 1]` 内且不是 `NaN`（0.1.241）：判据从越界式改成正向，`NaN` 标签此前被两侧比较同时放过，此时 loss 整个变 `NaN`、梯度只坏对应的一项。同一目录下的 `cross_entropy` / `nll_loss` 早已靠 `raw != raw.floor()` 拦住 `NaN` 类别下标（0.1.228），概率标签这两扇门没有同等的第二道检查 | `ops/bce_target_nan_sprint92_wbtest.mbt` |
| 调度器地板要有限 | 三个带地板的调度器（`CosineAnnealingLR` 的 `[0, base]`、`WarmupCosineLR` 与 `ReduceLROnPlateau` 的 `[0, base)`）都拒 `NaN`（0.1.240）：判据从越界式改成正向，`min_lr = NaN` 此前被两侧比较同时放过，而余弦族每个 epoch 的速率都含 `min_lr`，epoch 0 之后全是 `NaN`；plateau 则在降到地板那一步把 `current` 变成 `NaN` | `optim/min_lr_nan_sprint91_wbtest.mbt` |
| 检查点里的 lr 必须有限 | `train.save` 的 `lr` 必须有限且为正（0.1.239）：`lr` 以 JSON 数字落盘，`NaN` / `+inf` 只能写成字符串哨兵，而 `peek` 的 `document_number` 只认 `Json::Number`，所以非有限的 `lr` 会写出一份**同版本自己读不回来**的训练文档。`peek` 侧同一个判据也改成正向写法，手改出来的 `"lr":"NaN"` 仍在恢复时报 `IoError` | `train/checkpoint_lr_sprint90_wbtest.mbt` |
| 预训练表必须是浮点 | `Embedding::load_table` 只收浮点表（`f32` / `f16` / `bf16`），`i32` / `i64` / `bool` 表抛 `InvalidArgument: Embedding table must hold floating-point values, got i32`。装载是逐元素拷贝，形状对了不代表语义对：整数表的 `1, 2, 3…` 会被当成向量装进权重，`apply` 之后给出一个看起来正常的输出（0.1.237 之前就是这样）。`f16` / `bf16` 表保留——它们的值在 `f32` 权重里精确可表示 | `nn/embedding_table_dtype_sprint88_wbtest.mbt` |
| 排序类接口的 `NaN` | `topk` / `row_topk` 是**比较排序**，不参与 NaN 传播：含 NaN 的行按类索引顺序退化排列，不要用它做 NaN 检测（用 `max` 或 `allclose`）。这条与上面的归约口径不同，是刻意留下的边界 | `ops/topk_edges_sprint13_wbtest.mbt` |
| 掩码的 dtype | `select` / `masked_fill` 把掩码与数据一起做 `check_compatible`，三者必须同 dtype：`BOOL` 掩码 + `F32` 数据抛 `DTypeMismatch: operands have different dtypes: bool vs f32`。掩码请用 `equal_mask` 产出的 `F32` `0/1` 张量（或 `1.0`/`0.0` 常量张量） | `ops/mask_dtype_wbtest.mbt` |
| `F16` / `BF16` 的指数范围 | `cast_value` 只按尾数位取整，不钳制指数：`f16(1e-9)` 保留 `1.000444171950221e-9`（真实 f16 下溢应为 `0`）、`bf16(1e39)` 保留约 `1e39`（真实 bf16 上溢应为 `inf`）；`F32` 走真正的 `Float`，所以 `f32(1e-320)` 是 `0`、`f32(1e39)` 是 `Infinity`。`NaN` 与 `±inf` 三种浮点 dtype 都原样保留（0.1.213 之前 `f16(inf)` 会变成 `NaN`：取整步长由 `log2(inf)` 算出，`inf / inf` 是 `NaN`） | `core/nonfinite_cast_wbtest.mbt` |
| 序列化里的非有限值 | `NaN` / `±inf` 在 JSON 里没有数字拼写，`serialize` 写成字符串 `"NaN"` / `"Infinity"` / `"-Infinity"`，`deserialize` 接受这三种拼写（其它字符串仍报 `data entries must be numbers`）。`checksum` 有限时按相对容差比较，非有限时要求完全相等（`NaN` 配 `NaN`），所以跑飞的权重能存能读 | `tensor/nonfinite_roundtrip_wbtest.mbt` |
| 非有限和的完整性检查 | `checksum` 是求和，含 `NaN` 的张量其和恒为 `NaN`：这类文档只能校验出「数据里仍有 NaN」，改掉其中一个有限元素查不出来。要逐元素校验请自己算指纹，不要依赖 `checksum` | `tensor/nonfinite_roundtrip_wbtest.mbt` |
| 优化器动量里的非有限值 | `Adam` 的 `m` / `v`、`SGD` 的 `velocity`、`RMSprop` 的 `square_avg` 与张量数据用同一套编码，跑飞后的状态可以 `state_json` → `load_state_json` 原样恢复（`NaN` 与 `±inf` 都在），继续 resume | `optim/nonfinite_state_wbtest.mbt` |
| 比较原语的非有限口径 | `allclose` / `Tolerance::allows` / `max_abs_diff` 先判「两个值相等」再判容差：`±inf` 与自己相等算通过，`+inf` 与 `-inf` 不通过，`NaN` 与任何值（含自己）都不通过，`-0` 与 `0` 相等。容差带 `atol + rtol*|b|` 在 `b` 为无穷时本身也是无穷，靠它判无穷会把异号无穷判成相等；两个相等的无穷相减是 `NaN`，靠它判相等会把真相等的无穷判成不等——所以非有限值必须在容差带之外单独裁决（0.1.214 之前这两条都反着来） | `tensor/compare_nonfinite_wbtest.mbt`、`core/tolerance_nonfinite_wbtest.mbt` |
| `max_abs_diff` 的 `NaN` 位 | 一处带 `NaN` 或一处不等无穷，`max_abs_diff` 返回 `Infinity` 而不是 `0`：`NaN > worst` 恒假，只求最大值的循环会把全 `NaN` 的缓冲报成 0 差——那是唯一一个读起来像「完全一致」的错答案。两个相等的无穷仍报 `0`（值相等，虽然 `inf - inf` 不是数）。`max_relative_error` 同口径 | `tensor/compare_nonfinite_wbtest.mbt`、`core/tolerance_nonfinite_wbtest.mbt` |
| `uniform` 的采样区间 | 生成器要求 `min < max`，所以区间先由 `uniform` 自己裁决，不把参数错误留给 `PanicError`：非有限边界（`NaN` / `±inf`）先拒——`NaN` 让顺序比较两边都假，`[Infinity, Infinity]` 又能通过顺序检查；`low > high` 之后拒，文案带两侧取值；`low == high` 是合法的单点区间，返回常量且不消耗随机流。判定先于空形状早退：参数错与有没有人听无关。合法区间的流与 `rand` 同种子逐位相同（0.1.215 之前三种输入都以 `PanicError`（`0xc0000409`）结束进程） | `tensor/uniform_bounds_sprint67_wbtest.mbt`、`tensor/create.mbt` |
| `argmax` 的下标 dtype | 下标是整数，所以不随输入 dtype 漂移：`argmax` 自 0.1.219 起返回 `i32` 的 rank-0 张量（此前用输入 dtype 存下标，`bool` 把非零折成 1，`argmax([0,0,1])` 答 1 而最大值在 2；`f16` 超过 2048 只能存偶数，4100 元素、最大在 4099 时答 4100，比最后一个合法下标还大）。`topk` 的下标一直是 `i32`、`row_argmax` 返回 `Array[Int32]`，`argmax` 原是唯一例外。`.data[0]` 仍是下标本身 | `ops/argmax_index_sprint70_wbtest.mbt` |

## 2. 形状与空输入

| 边界 | 行为 | 证据 |
|---|---|---|
| 形状推断的拒绝面 | 每个算子的拒绝文案前缀（`InvalidArgument` 取值非法 / `ShapeMismatch` 形状不符）与触发顺序：arity 先于布局，布局先于窗口；`avg_pool2d` 用 `k > side` 提前拒绝，`max_pool2d` 用输出尺寸判断 | `ir/shape_reject_sprint17_wbtest.mbt` |
| 空张量归约 | `mean` / `mean_dim` / `max` / `min` / `argmax` 抛带形状文案的 `InvalidArgument`；`sum` 返回加法单位元 `0` | `ops/empty_input_wbtest.mbt` |
| rank-0 张量 | 不能用 `get1(0)`（会 `IndexOutOfBounds`），改用 `sum_all()` 或 `rank()` 断言 | `ops/empty_input_wbtest.mbt` |
| 零宽维度的归一化 | `softmax` / `log_softmax` 的 `dim` 轴长为 0 时返回**同形空张量**（`[3,0]` → `[3,0]`，`F16` 保持 `f16`，反向梯度长度 0），不做除零；`ops` 直调、`nn.SoftmaxLayer`、IR `Softmax` 节点三条路径行为一致 | `ops/empty_norm_wbtest.mbt`、`nn/empty_softmax_wbtest.mbt`、`ir/empty_softmax_wbtest.mbt` |
| 零维广播 | `0` 与 `1` 广播得 `0`（不是 `1`）：空张量参与逐元素运算后仍为空，`[0,3]` 加 `[3]` 仍是 `[0,3]`；把 `0` 当最大值读会把空输入放大成非空输出并越界。`core/shape.mbt` 与 `ir/shape_infer.mbt` 各有一份规则，由 `ir/empty_broadcast_wbtest.mbt` 逐形状对齐 | `core/shape_wbtest.mbt`、`ops/empty_broadcast_wbtest.mbt`、`ir/empty_broadcast_wbtest.mbt` |
| 空批次归一化 | `layer_norm` 对 `[0,D]` 返回 `[0,D]`（逐行减均值是一条零维广播）；`batch_norm` 对 `[0,C,H,W]` 返回同形空张量。`layer_norm` 的末维为 0 仍拒绝：`ShapeMismatch: cannot infer shape [-1, 0]` | `ops/empty_broadcast_wbtest.mbt` |
| 空批次的注意力 | `scaled_dot_product_attention` 对 `B = 0` 返回同形的空张量（`[0, T, D]`，dtype 跟随 query），与 `conv2d` / 两种池化 / `matmul` / `softmax` / `batch_norm` / `layer_norm` / `concat` / `stack` / `GRU` 与 `LSTM` 单元一致；`S = 0`（没有键）同样返回 `[B, T, D]`。0.1.215 之前 `B = 0` 会走到 `heads[0]`，用 `PanicError` 结束进程——那是唯一一个把空批次当致命错误的算子，IR 图上的同一个形状同样可达 | `ops/attention_empty_batch_sprint66_wbtest.mbt`、`ir/attention_empty_batch_sprint66_wbtest.mbt` |
| `einsum` 的零尺寸标签 | 标签存在但尺寸为 0 时正常计算：自由轴为 0 得空输出（`[0,3]×[3,4]` → `[0,4]`），收缩轴为 0 得全 0（`[2,0]×[0,4]` → `[2,4]` 全零，与 `sum` 空集的加法单位元一致）；「标签不存在」是另一件事，文案保持 `output label 'z' is not in any operand` | `ops/einsum_empty_wbtest.mbt` |
| 损失的空集 | `cross_entropy` / `nll_loss` 对 `[0,C]` 抛 `InvalidArgument: … needs at least one sample`，对 `[N,0]` 抛 `… needs at least one class`，与 `bce_loss` 的 `needs at least one element` 同属“标量输出拒绝空集”；`nll_loss` 另校验 `target` 长度（`ShapeMismatch: … one target per sample`），不再越界读 | `ops/loss_empty_wbtest.mbt`、`ops/bce.mbt` |
| `topk` 的并列与满 k | 并列时低索引在前（稳定插入排序），两个方向都如此；`k == 行长` 返回整行有序 | `ops/topk_edges_sprint13_wbtest.mbt` |
| `topk` 的不可达守卫 | `k` 范围检查先于空行检查，`[2,0]` 上任何 `k` 都被拒；前导轴为 0 时 `outer` 恒为 0，`size == 0` 的坐标分支不执行 | `ops/topk_edges_sprint13_wbtest.mbt` |
| `avg_pool2d` / `max_pool2d` 的输出尺寸下界（已消除） | 0.1.335（S182）已删除 `out_h <= 0 || out_w <= 0` 守卫（两处，同一句话）。不可达：`kernel <= h`、`kernel <= w` 先拦截，`s = stride == 0 ? kernel : stride` 已被正数守卫拦住，故 `(h - kernel) / s + 1 >= 1`。「保留为自证」是当时的说法，代码里现在是注释（`ops/pool.mbt:30`）而不是守卫 | `ops/avg_pool_sprint19_wbtest.mbt`、`ops/pool.mbt` |
| `conv2d` 的形状乘积检查 | `@core.numel([n, c, h, w]) != input.numel()` 不可达：`Tensor::numel` 就是对同一组 `shape` 逐维相乘，两侧必然相等；该守卫保留为数据/形状不同步时的防御 | `ops/elementwise_guard_sprint52_wbtest.mbt` |
| `conv2d` 的输出尺寸下界（已消除） | 0.1.335（S182）已删除第二道 `out_h64 <= 0 || out_w64 <= 0`。第一道（`kernel larger than padded input`）在除法前拦截，`kh <= padded_h`、`kw <= padded_w`、`stride > 0` ⇒ 商非负 ⇒ `out_h64 >= 1`。留意这条与 `max_pool2d` 那条不是同一处：后者没有 padding | `ops/elementwise_guard_sprint52_wbtest.mbt`、`ops/conv.mbt` |
| `equal_mask` 的 `catch` 分支 | `tracked_output(data, out_shape, F32, device, [], ...)` 的 `data` 长度就是 `numel_of(out_shape)` 且没有父节点，`from_data` 的长度校验不会失败；该 `catch` 保留为防御 | `ops/elementwise_guard_sprint52_wbtest.mbt` |
| `broadcast_index_map` 的零 stride 分支（已消除） | 原先登记「`out_strides[od] == 0` 只在输出轴长为 0 时出现，该分支保留为除零防护」。0.1.345 已删除该分支（与 `@core.reduce_grad_to_shape` 一起，两处是同一份算术的拷贝）：`out_strides` 由 `out_shape` 推出，零 stride 蕴含 `numel(out_shape) == 0`，外层循环不进；广播由 `target[d] == 1` 处理，不需要 stride 探针。原地只留注释说明为什么没有这条分支 | `ops/broadcast_sprint20_wbtest.mbt`、`ops/util.mbt` |
| `Tensor::max_value` / `min_value` | 这两者签名不 `raise`，空张量上仍会 panic；守卫只能加在 `ops` 层，不要在裸 `Tensor` 上先调再判空 | `ops/reduce.mbt` |
| 负轴的口径 | 负轴一律从右数（`-1` 即末轴，`-rank` 即首轴）：`narrow` / `softmax` / `mean_dim` / `sum_dim` / `concat` / `stack` / `gather` 一直如此，`transpose` / `unsqueeze` / `flatten_from` 自 0.1.216 起补齐。`unsqueeze` 的窗口是 `[-rank-1, rank]`（`-rank-1` 与 `0` 都是前置）。越界文案不变。IR 的 `dim_of` 本来就是这么解析的，此前 eager 侧拒绝负轴会让「图声明得通、执行不通」：`Transpose(d0=-1)` 推断出 `[3,2]`，执行抛 `transpose dimension out of range` | `tensor/view_negative_axis_sprint67_wbtest.mbt`、`ops/transpose_negative_axis_grad_sprint67_wbtest.mbt`、`ir/transpose_negative_axis_sprint67_wbtest.mbt` |
| 元素数的上限 | 形状的元素乘积必须落在 `Int32` 内（`2^31 - 1`）：`data` 用 `Int32` 寻址，超过就没有合法下标，也不可能有正确的缓冲区。`numel` 用 `Int64` 累乘并在越限时抛 `InvalidArgument: shape [...] needs N elements, above the 2147483647 limit`，与 `negative dimension in shape` 同属构造前的拒绝。0 轴优先：`[65536, 65536, 0]` 仍是合法的空张量。广播也走这条：两个各 65536 元素的张量相加会声明 `[65536, 65536]`，`broadcast_shape` 在返回前问一次 `numel`。图上同一句话在 `add_node` 处就拒绝（0.1.216 之前乘积在 `Int32` 里回绕，`[65536, 65536]` 变成 `0`，得到「形状说四十亿、缓冲区为空」的张量，而 `from_data` 的长度校验用的是同一个回绕值所以查不出来） | `core/numel_limit_sprint68_wbtest.mbt`、`tensor/numel_limit_sprint68_wbtest.mbt`、`ops/broadcast_limit_sprint68_wbtest.mbt`、`ir/numel_limit_sprint68_wbtest.mbt` |
| 沿轴 0 拼接的口径 | `cat` 是唯一一个「只给值、不给语义」的拼接口，自 0.1.218 起与 `concat`/`stack` 对齐：① 各输入必须同 dtype（此前按第一个张量的 dtype 静默截断，`i32` 拼 `f32` 的 3.7 变 3）报 `DTypeMismatch: cat requires equal dtypes`；② 同 device，否则 `cat requires equal devices`；③ 秩至少为 1，rank-0 报 `cat needs at least one axis`（此前读 `shape[0]` 越过空数组，以 `PanicError` 结束进程）。块偏量按尾部乘积算，不再用 `numel / shape[0]`：首块轴 0 为 0 时旧写法得 0，所有后续块从 0 开始写，最后一个块胜出、其余留 0，而形状仍然正确。结果经 `tracked_output` 建，`requires_grad` 跟随输入（此前走 `from_data`，恒为 false，`backward()` 直接抛 `backward() called on a tensor that does not require grad`；`concat` 同一输入给 2，`cat` 给不到任何梯度）④ 首轴之和必须落在 `Int32` 内（0.1.311）：四个 `[2^30, 0]`（`numel` 为 0，不分配）加起来是 `2^32`，曾是 `Int32` 累加、回绕成 `0`，`numel_of([0, 0])` 也是 `0`，于是静默返回 `[0, 0]`；现在按 `Int64` 累加并抛 `InvalidArgument: cat result needs N rows in the first axis, above the 2147483647 limit` | `tensor/cat_chunks_sprint69_wbtest.mbt`、`tensor/cat_scalar_sprint69_wbtest.mbt`、`ops/cat_grad_sprint69_wbtest.mbt`、`tensor/cat_reshape_numel_sprint155_wbtest.mbt` |
| 初始化器的 `None` 分支 | `nn/init.mbt:180` 的 `None => @tensor.zeros(...)` 不可达，但理由不是「只有三种取值」——`Init` 有 **7 个变体**。准确的理由是：进入这条路径前 `match self` 已吃掉 `Zeros` 与 `Normal`，`uniform_bound` 又返回 `None`（只剩 `XavierNormal` / `KaimingNormal`），而这两者的 `normal_std` 都是 `Some`。是该层的第二级兜底，为新增变体留的位置 | `nn/init.mbt` |

## 3. 训练语义

| 边界 | 行为 | 证据 |
|---|---|---|
| 梯度累积与切片 | `Linear` / 逐元素层逐位等价（差 `0.0`）；训练态 `BatchNorm2d` 最大差 `0.758`，训练态 `Dropout` 元素差恒 `0`/`2.0`，二者**不等价** | `train/slice_equivalence_sprint5_wbtest.mbt` |
| 断点续训 | SGD(+Nesterov) / RMSprop / AdamW / 双参数 Adam / `ReduceLROnPlateau`+SGD 中断续跑均逐位相等（`.abs() == 0.0`） | `optim/resume_sprint4_wbtest.mbt` |
| 归一化的两条路径 | 训练态折叠批统计进 running buffers（`momentum` 加权），推理态只读 buffers；`rv=0` 时靠 `eps` 得到 `0` 而非 `NaN`；`LayerNorm` 常值行归零 | `nn/norm_eval_sprint14_wbtest.mbt` |
| 调度组合 | 组合是**乘积**不是替换：warmup `0.36` × plateau `0.5` = `0.18`，替换会给 `0.36` | `optim/schedule_combos_sprint6_wbtest.mbt` |
| `ReduceLROnPlateau` | `patience=1`、40 个恒定 metric 时 `reductions=19`，终值 `0.5^19 = 1.9073486328125e-6`；metric 每轮改善则 `reductions=0` | `optim/schedule_combos_sprint6_wbtest.mbt` |
| 训练文档写入侧的嵌入守卫（已消除） | 原先 `save` 有两处「曲线 / 调度器嵌入失败」的 `IoError`，靠「写出去再读回来」拼装文档，解析端与写入端同源故两条都不可达。0.1.288 起改为直接嵌入 JSON 值（`History::to_json` / `ReduceLROnPlateau::state_json_value`），两行随代码消失，不需要再登记为死代码。`_checkpoint_of` 的「缺 tensor 列表」也一并消除：取列表的动作收进唯一的 `document_tensors`，`peek` 与 `load` 共用，缺失时由 `peek` 用例覆盖 | `train/training_state_sections_sprint67_wbtest.mbt` |
| `seed_bytes` 的补零分支（已消除） | 原先登记「`pad < 0` 不可达，保留为长度上限变化时的自证」。0.1.348 起连守卫一起删除：种子折叠 `seed % 100000000` 被去掉（它既是碰撞源，也没换来定长——补点本身就是定长），`pad` 于是是 `let` 而非 `mut`。整数到十进制字符串是单射，`prefix(12) + 至多 11 字符（`-2147483648`）= 23 <= 32` | `tensor/seed_alias_wbtest.mbt` |
| 偏置种子的派生（已消除） | 原先 `Linear::new` / `Conv2d::new` 用 `if seed < 0 { -1 } else { seed + 1 }` 派生偏置种子，`seed = Int32::max` 时回绕成 `Int32::min`（负数）落进「不复现」哨兵，偏置从无种子固定流取值——`Linear(2, 2, seed=2147483647)` 与 `Linear(2, 2)` 的偏置逐位相同，而权重不同。0.1.354 起改由 `nn/seed.mbt` 的 `bias_seed_of` 在 `Int64` 里派生，溢出落到 `0` | `nn/seed_derive_sprint198_wbtest.mbt`、`nn/seed.mbt` |
| 复合层的默认种子常数（已消除） | 原先 `MultiheadAttention::new` 用 `if seed < 0 { 211 } else { seed }`、`TransformerBlock::new` 用 `307`，即「默认不复现」被一个固定常数顶替：两个默认构造的注意力逐位相同，且 `seed = 211` / `307` 是默认值的隐藏别名；`base + 2/+4/+6` 还会在 `Int32::max` 附近回绕成负数，三个子层掉进同一条无种子流。0.1.355 起由 `nn/seed.mbt` 的 `sub_layer_anchor`（负数→`1 + fresh_id()*13`）与 `sub_layer_seed`（`Int64` 加、对 `2^31 - 1` 取模）统一派生 | `nn/seed_compound_sprint199_wbtest.mbt`、`nn/seed.mbt` |
| `#cfg(not(target="native"))` 的两行 | `sin_turns` / `cos_turns` 的非 native 转发只在 wasm / wasm-gc / js 编译，native 覆盖率运行看不到它们；功能由这三个目标的测试运行覆盖，数字不计入 native 覆盖率 | `numerics/fast_log_sprint38_wbtest.mbt` |
| 算子内核的非 native 转发 | `ops/math_kernel.mbt` 的 `fast_tanh` / `fast_pow` 与同构的 `ops/exp_kernel.mbt` `approx_exp` 转发只在 wasm / wasm-gc / js 编译，native 覆盖率看不到；功能由三目标测试运行覆盖 | `ops/pow_kernel_sprint51_wbtest.mbt` |
| `assert_ops_check` 的行失败分支（已消除） | 原先登记「只有某行 `ok()=false` 才执行，而 `ops_check` 的 40 行全过且不接受外部行」。0.1.347 拆出 `pub fn assert_op_checks(rows)` 后，坏行可以被直接构造，两条 `detail` 分支都有用例（数值坏行 / 带 note 坏行） | `gradcheck/assert_ops_check_sprint191_wbtest.mbt` |
| `train_epoch_mse` 的空批跳过 | `count == 0 → continue` 不可达：`epoch_batches` 对空数据集返回空列表（已测），短尾批至少 1 个样本，`drop_last` 直接丢弃该批而非产出空批 | `train/regress_guards_sprint43_wbtest.mbt` |
| 混淆矩阵的预测类守卫（已消除） | 原先登记「`predicted < 0 或 >= classes` 不可达，保留为索引前的自证」。0.1.343 起删除：`classes` 改为首批定宽并拒绝批间变化，`row_argmax` 保证落在 `[0, shape[1])`，这行是本轮自己判据的下游，不是第二道 | `train/confusion_class_count_sprint187_wbtest.mbt` |
| 逐参数裁剪的缺失梯度分支 | `clip_grad_norm_per_param` 的 `if norm > max_norm` 内 `None => ()` 不可达：`grad_norms` 对无梯度参数报告 `0.0`，而入口已拒绝非正 `max_norm`（`!(max_norm > 0.0)`，NaN 也拒），`0.0 > max_norm` 恒假；该臂保留为防御。S195 合并了 `optim/guard_edges_sprint67_wbtest.mbt` 那条重复登记——同一处 `match params[i].grad` 被两个 sprint 各记了一次 | `optim/sgd_none_grad_sprint49_wbtest.mbt`、`optim/guard_edges_sprint67_wbtest.mbt` |

| 副本与链路 | 四个存储入口按「是否独立缓冲 / 是否接链路」分工，不再有两头最坏的组合：`detach` 共享缓冲、断链；`contiguous` 独立缓冲、断链；`to` 独立缓冲、接链路（同设备也可用）；`copy` 自 0.1.219 起独立缓冲、接链路。此前 `copy` 保留 `requires_grad=true` 却不挂闭包，副本是个「声称要梯度的叶子」——`backward()` 不报错、副本收下梯度、源张量什么也拿不到（`x.copy()` 后 `sum(...).backward()` 使 `x.grad` 保持 `None`）。`no_grad` 下 `copy` / `to` 都不记录；要独立缓冲且断链用 `detach().copy()`，直通估计用 `tracked_output` | `tensor/copy_tape_sprint70_wbtest.mbt`、`ops/copy_grad_sprint70_wbtest.mbt` |

| 检查点的 dtype | `load_parameters` 只要求张量个数与形状一致，dtype 可以不同：值按参数自己的 dtype 落盘（`f32` 训练 → `f16` 部署是常规用法，等同 PyTorch 的 `copy_`）。落进 `data` 的值经 `DType::cast_value` 舍入，所以 `f16` 参数里不会留下 `f32` 才表示得出的数——0.1.220 之前正是这样：形状对、不报错，但「存 → 装 → 再存」每轮都把 0.1 舍成 0.0999755859375，检查点不是不动点 | `nn/checkpoint_dtype_sprint71_wbtest.mbt` |

| 非有限梯度上的裁剪 | `clip_grad_norm` / `clip_grad_norm_per_param` **不缩放** `inf` 梯度：`max_norm / (inf + 1e-6) = 0`，缩放会把 `inf` 变成 `NaN`、把同一张量里有限的元素抹成 `0`（`1.0 * 0 = 0`），即恰在它该救场的爆炸场景里既没把范数压进预算，又毁掉还好的那部分；`per_param` 还会把这一项按 `max_norm` 记账、谎报"已裁到 1"。0.1.222 起非有限范数原样保留、如实返回 `inf`/`NaN`，由调用方决定丢步、清零或终止；因此**若调用方忽略返回值，下一步会写出 `±inf` 权重**（此前是 `NaN`）。`NaN` 梯度本来就原样穿过 | `optim/clip_nonfinite_sprint73_wbtest.mbt` |

| 非有限梯度的处置 | 四个训练驱动 + 11 个 `fit*` 包装都接受 `on_nonfinite~ : NonfiniteGrad`，取值 `Step`（默认，0.1.222 及之前的行为：照走，权重被污染）/ `SkipBatch`（不 step，该批不进 `loss`/`accuracy`/`grad_norm`/`samples`/`batches`，`skipped` 计数）/ `ZeroGrads`（把梯度**元素**清零后 step：该批统计照记，无动量时权重不动，动量/二阶矩照常衰减、weight decay 照常拉权重）。两个代价都在明面上：`SkipBatch` 让 `loss` 曲线出现"平的一段"，`ZeroGrads` 让优化器状态自己走一步。0.1.223 起报告的 `batches` 是**真正走过的步数**，不再等于批数。注意 0.1.223 那一版的 `ZeroGrads` 实际调的是 `@tensor.zero_grads`（把 `grad` 置空、优化器整段跳过），所以"动量照常衰减"当时并不成立，0.1.224 修复 | `train/nonfinite_policy_sprint74_wbtest.mbt`、`train/zerograds_momentum_sprint75_wbtest.mbt` |
| 清零与清空的区别 | `Tensor::zero_grads` / `Tensor::zero_grad` 把 `grad` 置 `None`（每批复位用，优化器会跳过该参数）；`Tensor::zero_grad_values` 把已有梯度的**值**填 0、`grad` 仍存在（"这一步梯度为零"用）。两者对动量、weight decay、Adam 矩的影响完全不同，混用会静默改变训练语义 | `tensor/autograd.mbt` |
| BatchNorm 的两个方差 | 前向归一化用**有偏**方差（除以 `count = N*H*W`），`running_var` 存**无偏**估计（除以 `count - 1`，与 `torch.nn.BatchNorm2d` 的 "running estimates ... unbiased variance estimate" 一致）。0.1.226 之前两处共用有偏那一份，`eval` 态激活因此被放大 `sqrt(count/(count-1))`（`count=2` 时 41%）。`count == 1` 无无偏估计，该批只折均值、不动 `running_var`（参考实现直接拒收整批） | `nn/batchnorm_unbiased_sprint77_wbtest.mbt` |
| 空批不折统计 | `BatchNorm2d::update_running` 对 `count = N*H*W == 0` 直接返回：`0.0 / 0.0` 是 `NaN`，混进 `running_mean` 就是单向注入（`cast_value(NaN)` 对每个 dtype 仍是 `NaN`），而 `running_var` 不动，于是层里并排放着「合理的方差」与「不是数的均值」，`eval` 读两者、把每个激活归一化成 `NaN`。训练那一步不报错：`ops.batch_norm` 只查秩与 `gamma`/`beta` 长度，`N = 0` 时算出的 `NaN` 落在空输出缓冲里、一处也没写，症状延后到下一次 `eval`。S77 的 `count == 1` 是同一句话的上一格（一个样本钉住均值、钉不住散布；零个样本什么都钉不住） | `nn/batchnorm_empty_batch_sprint81_wbtest.mbt` |
| 超参有值域，构造时即判 | `BatchNorm2d::new` / `BatchNorm1d::new` 的 `momentum` 必须落在 `[0, 1]`、`eps` 必须 `>= 0`，两者都拒绝 `NaN`（`!(x >= lo)` 对 `NaN` 为真，不需要单独分支）。`momentum` 是 `(1-m)*old + m*new` 的系数：`2.0` 是 `-old + 2*new`，超调又变号（`[1,3]`→4.0、`[5,5]`→6.0、`[1,1]`→-4.0），`-0.5` 指向数据反方向（→-1.0），`NaN` 一步污染 `running_mean`；`eps` 是根号下的加数，负值让根号变虚数、`eval` 零除零。问题不在某一批而在层的整个生命周期，所以构造即拒。`eps = 0.0` 仍合法（下溢护栏）。0.1.234 起 `LayerNorm` / `GroupNorm` 的 `eps` 也纳入同一条判据，并给 `LayerNorm` 的 `normalized_shape` 加了 `>= 1`；0.1.235 起三处判据从「非负」收紧成「**有限非负**」（`!(eps >= 0.0 && eps < inf)`）——`+inf` 此前被放行，它让 `sqrt(var + inf) = inf`，train 与 eval 都把整层除成 0，而 running buffers 仍是正确统计，属于「错值看着像正常值」。0.1.236 把同一条判据补到 `ops.layer_norm` / `ops.batch_norm` 的 `eps~` 入口——绕过 `nn` 层直接调 ops 时 `+inf` 同样把整批抹成 0，此前两个入口一处都没查 | `nn/batchnorm_params_sprint82_wbtest.mbt`、`nn/norm_eps_sprint85_wbtest.mbt`、`ops/norm_eps_sprint87_wbtest.mbt` |
| 区间要写成「在内才放行」 | 优化器包的所有值域判断都从「越界才报错」改成正向形式（0.1.232）：`if lr <= 0.0`、`if momentum < 0.0 \|\| momentum >= 1.0` 对 `NaN` 两侧比较都为 `false`，于是 `SGD::new(ps, 0.1, momentum=NaN)` 能构造成功、`step()` 一步就把每个参数写成 `NaN`。改后是 `!(lr > 0.0)`、`!(m >= 0.0 && m < 1.0)`，区间端点一个没动；`Adam` 的 `eps` / `weight_decay` 此前完全不查，一并补上。0.1.233 起 `nn/dropout` 的 `p`、五个调度器的 `base` / `gamma`、`ReduceLROnPlateau` 的 `base` / `factor`、`lr_scale` 的三个入口、`arange` 的 `step` 与 `EarlyStopping` 的 `min_delta` 也统一成同一形式（`arange` 此前会静默返回空张量） | `optim/nan_guard_sprint83_wbtest.mbt`、`nn/dropout_nan_sprint84_wbtest.mbt`、`tensor/arange_nan_sprint84_wbtest.mbt` |
| 快照回写要认形状 | `BestWeights::restore` 与 `ParameterAnchor::restore`/`matches` 按**形状**校验，不是元素个数：`[2,3]` 与 `[3,2]` 都是 6 个值，按个数放行等于把参数转置着铺进去（大小对、含义错）。0.1.227 之前写的正是 `numel`，而两处 docstring 一直在说"checks the parameter shapes"。两处回写都经 `DType::cast_value`，所以同形状跨 dtype 交接（`f32` 训练 → `f16` 部署）落地的是目标 dtype 表示得出的数，与 `load_parameters` 同一条规矩 | `train/snapshot_shape_sprint78_wbtest.mbt` |
| 类别下标必须整 | `cross_entropy` / `nll_loss` 的目标先判整性（`raw != raw.floor()` → `InvalidArgument`）、再判范围（`0 <= raw < C` → `IndexOutOfBounds`），两次都拿原值比，最后才 `to_int`。0.1.228 之前检查跑在截断之后，`1.5` 变成第 1 类、`-0.5` 与 `NaN` 都被读成第 0 类且不报错。`ops/embed` 与 `ops/gather` 早就是这个口径 | `ops/loss_index_sprint79_wbtest.mbt` |
| 指标读标签也要整 | `accuracy` / `top_k_accuracy` / `confusion_matrix` 经 `train` 包内的 `whole_class` 读标签：先 `raw != raw.floor()` → `InvalidArgument "<what> target class <raw> is not an integer"`，再按 `Int32` 上界防御，最后 `to_int`。指标做的是**相等比较**，截断不会报错、只会把结果算高：0.1.229 之前 `accuracy([0], [-0.5])` 返回 `1.0`（`-0.5` 截成 0，正好等于预测）。**范围不在这里判**——`accuracy` 不知道类别数，`confusion_matrix` 自己判 `outside [0, C)`。`epoch_run.mbt::targets_i32` 保留直读：它的三个调用者都先在同一批标签上算过损失 | `train/label_index_sprint80_wbtest.mbt` |
| bundle 的槽号也要整 | `model_from_json_string` 在读 weight entry 的 `slot` 时，于 `to_int` **之前**判整性（`n != n.floor()` 或超出 `Int32` → `IoError "model weight entry slot <n> is not an integer"`），与 `ir/serialize.mbt::ints_of` 判图文档整数字段是同一句。0.1.245 之前是裸的 `n.to_int()`：`0.5` 与 `-0.5` 都被截成槽 0。当两个输入**同形状**时（`add`、逐元素之类），装载完全成功、没有形状告警，权重被绑到文档从未提过的输入上——正是 `Model::new` 那句 "loads silently and produces plausible garbage" 要防的事，而它那道「负槽号必须拒」的检查在 JSON 这条路径上从未被执行过。判据不能只加在范围上：`-0.5` 截断后落在合法区间里 | `ir/model_slot_integral_sprint96_wbtest.mbt` |
| 单类输出没有分类信号 | `cross_entropy` 在 `C == 1` 时 softmax 恒为 1，loss 恒 0、梯度恒 0，于是 `fit` 一个参数都不动而 `loss` 一直报 0。0.1.344 踩到：写 `Linear(2, 1)` + 全 0 目标的 fixture 想验证「自定义优化器确实被驱动」，`steps == 2`、`seen == 4`（四次都拿到了梯度），但参数分毫未变——换 `@optim.SGD` 做对照组同样不动，实测 `grad0 == 0`。**不加判据**：`C == 1` 在合法用法里存在（二分类用单 logit + sigmoid），把它当错误会误伤。真正的教训在 fixture：验证「step 被调用」不能只看步数，要断言参数变化；且验证训练链路时输出类别数必须 > 1 | `train/custom_optimizer_sprint188_wbtest.mbt` |
| `fit(seed=)` 管批序，不管模型 | `seed` 只决定每个 epoch 的批序（`base + row`），不进模型：随机层各自持有自己的流。`Dropout::new(p)` 每个实例从全局计数器派生一条新流，因此「同一个 `fit(seed=42)` 跑两次得到同一组权重」在模型含无种子 dropout 时**不成立**（实测两次权重分叉）。S193 之前这条边界被掩盖：当时所有 `Dropout` 共享同一条固定流，两次运行碰巧一致——可复现是碰撞的副产品。要重放就给层也带上种子（`Dropout::new(p, seed=…)`，与 `Linear::new` 同约定），此时权重逐位相同。没有在 `Module` trait 上加 `reseed`，因为「重置某层随机流」不是模型属性，且会给所有外部 impl 增加一个语义可疑的方法 | `train/dropout_repro_sprint194_wbtest.mbt` |

## 4. 部署与后端

| 边界 | 行为 | 证据 |
|---|---|---|
| 权重方向 | `nn.Linear` 存 `[out, in]`，导出到 IR 必须转置；`nn.Conv2d` 存 `[out, in, k, k]`，与 `ops.conv2d` 同序，**不转置** | `examples/conv_bundle.mbt` |
| 池化算子 | `max_pool2d` 与 `avg_pool2d` 形状相同但结果不同，每个模型文档各自声明 `OpKind` | `examples/conv_bundle_wbtest.mbt` |
| wasm 后端子集 | 40 个算子中声明 33 个，排除 7 个（`argmax` / `conv2d` / 两个池化 / `batch_norm` / `cross_entropy` / `einsum`），5 条理由；重计算算子的成本 wasm 高于 `cpu-ref`（`matmul` 为 `384` vs `256`） | `ir/backend_contract_sprint15_wbtest.mbt` |
| 模型包推理 | 重载后的权重不带梯度历史，`execute` 不建 tape；本机 `bundle/eager` 为 `0.54x`（native）/ `0.80x`（wasm） | `cmd/convbench` |
| WASM 算子子集 | `WasmBackend` 声明 33 个算子；`Conv2d` / `MaxPool2d` / `AvgPool2d` / `BatchNorm` / `CrossEntropy` / `Einsum` / `ArgMax` **不在** WASM 声明内，走 CPU reference | `ir/wasm_subset_wbtest.mbt` |
| 内存峰值 | `cmd/memcheck` 读 OS 工作集，仅在 native 目标有意义 | `cmd/memcheck` |
| 图节点越界守卫（已消除） | 0.1.345（S185）已删掉 `Graph::infer_shapes` 里「读到尚未定义的值」那一道：`Graph::add_node` 在追加节点时就以 `IndexOutOfBounds: node input \{idx} is not yet defined` 拒绝了同一个引用，而 `Graph` 只能经 `add_node` 长出来。原文写「该分支不可达」，读起来像分支还在，实际只剩一段注释 | `ir/shape_refusal_sprint30_wbtest.mbt`、`ir/shape_infer.mbt` |
| 池化窗口（已消除） | 0.1.345（S185）已删掉 `avg_pool2d` 在 `ir/shape_infer.mbt` 里的第二道 `oh < 1 || ow < 1`，理由与 `MaxPool2d` 那段相同（`k <= x[2]`、`k <= x[3]` 已在除法前拦截）。注意这与 `ops` 包里的两道是**不同位置的同一条算术**：ops 侧在 0.1.335（S182）删，形状推断侧在 0.1.345（S185）删。原文只说了「因此不可达」，没说守卫已经不在了 | `ir/shape_infer.mbt` |
| 训练文档的嵌入与重包装（已消除） | 同一件事的第二处登记。0.1.288 起 `save` 不再把曲线与调度器序列化成字符串再解析回来，两条 `catch` 连同它们要防的往返一起删掉了；`_checkpoint_of` 改为接收已取到的 tensor 列表，缺列表只剩 `document_tensors` 一个拒绝点，由 `peek` 的既有用例走到 | `train/training_state_sections_sprint67_wbtest.mbt` |
| 空批次守卫 | `train_epoch` / `train_epoch_accum` / `train_epoch_mse_accum` 里「批次为空则跳过」的分支不可达：批次由 `epoch_batches` 产出，只在 `start < stop` 时压入，空批次不会出现；守卫留给未来的批次来源 | `train/accum_epoch_run_sprint54_wbtest.mbt` |
| einsum 零维分解 | `einsum_decompose` 里「某一维为 0 时坐标取 0」的分支不可达：任一无量纲为 0 都会让收缩或输出的连乘结果为 0，调用前的循环不进入 | `ops/einsum_norm_guard_sprint53_wbtest.mbt` |
| 性能门禁的判定分辨率 | PC-3 的逐项阈值是 `max(1.35, 该项实测重复性)`，重复性 = 同次采集 N 份输出的 `max/min`，封顶 `2.0`。本机 0.1.221 录到的重复性 native 1.27–1.86×、wasm 1.15–1.45×，所以**比这更细的单项绝对回归在这台机器上测不出来**；要卡更细只能噪声受控环境或双版本同机 A/B。超天花板、半数以上同时超预算、采样数与基线不一致三种情况一律判「不可判定」而不是「通过」 | `scripts/check_perf_commit.mjs --self-test`（14 例）、`docs/perf-commitment.md` §0/§3 |

## 5. 文档与示例

| 边界 | 行为 | 证据 |
|---|---|---|
| README 的三行前向 | 与 `examples/minimal.mbt` 的标记区间逐字一致，由 CI 拦截漂移 | `scripts/check_quickstart.mjs` |
| 基准数字 | 只用于同机 A/B；跨机、跨工具链版本不可比，不设回归门 | `docs/benchmarks.md` |
| 覆盖率口径 | 全仓 60% + 仅库包 80%；`cmd/` 可执行程序不参与库包口径 | `docs/acceptance.md` 第 7 节 |

## 6. 明确不做

`nn → ir` 的通用下沉重构、无状态调度器的状态持久化、为尚无 lowered kernel 的算子声称 WASM 支持。
这三条写在 [docs/roadmap.md](roadmap.md) 的「风险与不做的事」里，改动它们需要单列 Sprint，而不是
顺手加一行声明。