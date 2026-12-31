# MTorch 架构设计

本文说明 `walkzzz/torch` 的分层职责、关键数据结构、自动求导与后端规划的执行语义，
以及首期实现中的显式取舍。需求口径以根目录 `MTorch需求规格说明书.md` 为准。

## 1. 分层与依赖

```
core   ← tensor ← ops ← nn ← optim
                 ↑
                 ir ─┘（IR 解释执行复用 ops 内核）
examples / cmd/main 依赖以上全部
sysinfo / cmd/memcheck 独立旁路：只读 OS 进程内存，供性能度量使用
```

依赖方向单一，`core` 不依赖任何业务包；`ir` 只通过 `ops` 与 `tensor` 的公开 API
执行，不直接触碰内核实现。`sysinfo` 是度量用的旁路包（native-only），
不进入训练与推理路径。

| 层 | 职责 | 不负责 |
| --- | --- | --- |
| `core` | dtype/device/layout 枚举、形状与步长工具、错误类型、梯度开关 | 数据存储 |
| `tensor` | 连续 buffer、创建、视图物化、序列化、反向传播调度 | 算子数学 |
| `ops` | 算子前向 + 反向闭包、形状/广播校验 | 参数管理 |
| `nn` | 模块组合、参数枚举、train/eval 状态 | 优化算法 |
| `optim` | 参数更新规则、学习率调度、梯度裁剪 | 建图 |
| `gradcheck` | 用中心差分复核手写反向 | 测试工具（可被下游调用） |
| `train` | 参数 + 优化器状态 + 进度打成一个文档 | `nn`、`optim` |
| `ir` | 图 IR、静态形状推断与校验、`Backend` trait、带切换代价的 DP 规划、计划驱动执行、精度模拟 | 厂商私有算子 |
| `numerics` | 标量超越函数（`fast_ln`、`fast_exp`/`approx_exp`、`fast_tanh`、`fast_pow`、`sin_turns`/`cos_turns`）；`ops` 内的 `exp_kernel`/`math_kernel` 按目标挑选实现 | 张量与形状逻辑 |
| `sysinfo` | 进程工作集 / 峰值工作集（C stub + 平台 API） | 张量内存核算 |

## 2. 张量表示

```moonbit
pub struct Tensor {
  id : Int                      // 全局自增，用于拓扑去重
  shape : Array[Int]
  strides : Array[Int]          // row-major，仅作元数据
  data : Array[Double]          // 统一以 f64 承载，写入时按 dtype 舍入
  dtype : DType
  device : Device
  mut requires_grad : Bool
  mut grad : Array[Double]?
  mut grad_fn : ((Array[Double]) -> Unit)?
  mut parents : Array[Tensor]
  mut name : String
}
```

设计要点：

1. **统一 f64 承载 + dtype 舍入**。所有内核在 f64 上计算，写回时经
   `DType::cast_value` 舍入到声明精度（F32 用 `Float::from_double`，
   F16/BF16 按 mantissa 位数手写指数舍入）。这让同一份内核同时服务
   F32/F16/BF16，并使“低精度”成为可测试的属性而非编译期分支。
   **代价写在明处**：dtype 是存贮位宽而不是内核位宽——所有 dtype 共用同一条 f64 内核，
   `F32` 不省内存也不比 `F64` 快（下游实测甚至慢 ~17%，issue #3）；要提速只能换内核（issue #2）。
2. **视图一律物化**。`reshape/transpose/flatten` 复制 buffer 并记录新步长，
   `strides` 只是元数据。V0.1 以此换取实现简单与语义确定；反向闭包直接对
   `g` 做逆变换（转置回去 / 按原形状回灌），因此梯度仍然正确。
3. **梯度以 `Array[Double]` 存放**，`grad` 为 `None` 表示尚未累积。

## 3. 自动微分

- 建图：`tracked_output` 检查“任一父节点 `requires_grad` 且梯度模式开启”，
  成立时记录 `parents` 与 `grad_fn`。
- 反向：`backward()` 以种子全 1 启动，按 `id` 去重做 DFS 后序得到逆拓扑序，
  依次调用每个节点的 `grad_fn`；`acc_grad` 负责首次写入与后续累加。
- 梯度只写进 `requires_grad` 为真的张量：未追踪的操作数在反向里等价于常量，
  即使它挂在一个受追踪算子的下方也不会被写入——这是 `freeze` 能真正冻结一层的前提，
  否则优化器仍会从 `p.grad` 里读到梯度并把冻结参数挪走。
- 广播：二元逐元素算子在反向时把 `g` 按 `broadcast_index_map` 散射回各操作数
  形状并累加，避免生成显式 expand 节点。
- 归约：`sum_dim/mean_dim` 前向按 keepdim 与否分别映射输出索引；反向按同映射
  把 `g` 广播回输入形状。
- 关闭建图：`core.no_grad(f)` 在异常路径用 `errdefer` 恢复原状态。

## 4. 算子契约（`ops`）

每个算子必须满足：

1. 校验 dtype/device 一致（`check_compatible`），形状不匹配抛 `ShapeMismatch`；
2. 只在叶子/中间张量上写入新 buffer，不复用输入 buffer；
3. 反向闭包只依赖前向缓存（输入值、输出值、argmax 等），不重跑前向；
4. 所有可能失败的路径返回 `TorchError`，不使用 panic。

重量级算子（`conv2d`、`max_pool2d`、`batch_norm`、`cross_entropy`）手写前向与
反向；组合型算子（`layer_norm`、`mse_loss`、`mean_dim`、`scaled_dot_product_attention`）由基础算子组合，
梯度交给自动微分传播，降低出错面。

`rms_norm`（0.1.461）是组合型里的第三种形态：**无梯度时走一条逐位等价的融合路**
（一趟读缓冲、写一个输出），需要梯度时回落到与它逐位相同的组合式，让反向继续由
自动微分拼。两条路的取整点必须一一对应，`ops/rms_norm_wbtest.mbt` 用 `atol = 0` 钉住；
这条形态值得推广的条件是「调用频次高 + 组合式的中间张量与输入同形」（解码循环里的
归一化就是典型）。内核只有这一份：`nn.RMSNorm::apply` 直接调它，层的两个检查（秩、末轴）留在层里。

`matmul` 是唯一的例外：反向不再组合基础算子，而是复用前向内核。内核约定
“输出 `[m, n] = ad[m, kk] · btd[n, kk]ᵀ`，两侧均行主序，右操作数行跨度为 `ld`
（`ld ≥ kk`）”，于是

| 调用 | 左 | 右（`ld`） | 输出 |
| --- | --- | --- | --- |
| 前向 `A·B` | `a`（`kk = k`） | `Bᵀ`（`ld = k`） | `[m, n]` |
| 反向 `dA` | `g`（`kk = n`） | `b` 本身（`ld = n`） | `[m, k]` |
| 反向 `dB` | `Aᵀ`（`kk = m`） | `Gᵀ`（`ld = m`） | `[k, n]` |

内核内部按 4×4 输出分块，块内 16 个累加器、每次 `k` 步只加载 4+4 个元素；内层读与写回用
`unsafe_get`/`unsafe_set`，索引由 `i + 4 <= m`、`j + 4 <= n`、`p < k` 三个循环条件保证；
`m`/`n` 不被 4 整除时边缘退化为带 4 路累加的点积。

## 5. 图 IR 与后端

### 5.1 算子词汇表

`OpKind` 是唯一的后端间契约，共 61 个原语（含 `reduce_sum/reduce_max/reduce_min/argmax/reduce_mean/reduce_sum_dim`、
`reshape/transpose`、`conv2d/max_pool2d/avg_pool2d`、`layer_norm/batch_norm`、
`linear/cross_entropy`、`scaled_dot_product_attention`（`Sdpa`，三操作数，输出形状取 query）、`embedding`、`clamp/permute/narrow/stack/concat/silu`、`top_k/top_k_index/select`、`einsum/gather/take_rows`）。IR 中**禁止**出现厂商私有算子；后端在 `lower` 阶段
自行翻译。

`stack` 在 IR 中是二元算子：n 路拼接 lower 成一棵二元树，从而保持 `arity` 为常量、
后端操作数处理统一。

### 5.2 图结构

```moonbit
pub struct Node { id : Int; op : OpKind; inputs : Array[Int]; shape : Array[Int]; attrs : Array[Double] }
pub struct Graph { nodes : Array[Node]; input_count : Int; outputs : Array[Int] }
```

值编号规则：`0 .. input_count-1` 为外部输入，`input_count + i` 为第 `i` 个节点的
输出。`add_node` 校验算子元数（`OpKind::arity`）、输入已定义、维度非负，
从构造上保证图是 DAG 且无悬空引用。`attrs` 承载标量属性：softmax/reduce 的
`dim`、reshape 的目标形状、conv 的 `stride/padding`、norm 的 `eps`。

### 5.3 静态形状推断

`add_node` 里的 `shape` 是调用方的**声明**，不是推断结果，所以另有一套
`OpKind::infer_shape(input_shapes, attrs)` 按算子语义重算输出形状，
`Graph::infer_shapes(input_shapes)` 从头到尾推一遍，`Graph::verify(input_shapes)`
把推断值与声明值逐节点比对，不一致时报出节点号、算子、声明与推断两个形状。

`Graph::retarget(input_shapes)` 复用同一条计算链换批次：它以新输入形状跑一遍推断，
再用推断值作为新图的声明形状，算子/操作数/`attrs` 原样复制。因此「同一权重图服务多个
batch」只需重定向一次，不必重建图；而带固定目标的 `reshape` 会把元素数矛盾暴露在
推断阶段，不会静默拷贝错数量的数据。

规则与 `ops` 对齐，包括容易被忽略的几处：`sum`/`max`/`min`/`argmax`/`cross_entropy` 产出 rank-0（`argmax` 报的是扁平下标，并列取首次出现）；`sum_dim`/`mean_dim` 共用同一条降维规则（`keepdim` 时该轴置 1，`dim` 可为负）；
`linear` 的 IR 权重是 `[in, out]`（`ops.linear` 就是 `matmul(x, w)`，与
`nn.Linear` 参数的 `[out, in]` 相反）；`conv2d` 权重 `[O, C, KH, KW]`、输出按
`(H + 2p - K)/s + 1` 向下取整；`max_pool2d` 的 `stride = 0` 表示取 `k`；
广播按右对齐、`1` 可拉伸；`embedding` 要求权重 rank-2，输出形状是
`indices.shape ++ [dim]`（索引可以是 rank-1 也可以是任意批次维度）。窗口大于输入、通道不匹配、维度越界都在这里报错，
而不是留到内核里算出错误结果。`reshape` 还要求目标形状的元素数与输入一致——
视图是物化的，`[2, 3]` 声明成 `[3, 3]` 在内核里只会静默地拷 6 个数进去，
所以在推断阶段就按元素数拒绝。

`verify` 是显式调用而非 `execute` 内建：一次执行多一层全图校验不划算，而建图
阶段本来就该早查。

元数与 `execute` 读取的操作数必须一致，这一条靠形状推断查不出来（图本身合法，
错在执行期）。`Linear` 与 `LayerNorm` 都曾声明为更少的操作数而在 `execute` 里
索引第三个操作数，因此 `ir/op_coverage_wbtest.mbt` 对全部 61 个 `OpKind` 各建一个
最小图并真正执行一遍——新增算子必须在这里补用例。

每个用例还钉住三句话的一致性：**声明的形状 = `infer_shape` 推出的形状 = 内核实际
产出的形状**，且这张图必须能通过 `verify`（与读文档同一条校验路径）。三个值分属
三份代码，任何一处漂移都会让测试红掉，而不是让某个下游读者拿到一个秩对、长度错的
张量。

### 5.4 Backend trait

```moonbit
pub(open) trait Backend {
  name(Self) -> String
  supports_op(Self, OpKind) -> Bool
  estimate_cost(Self, OpKind, Array[Int]) -> Double
  lower(Self, Graph) -> String raise TorchError
}
```

- `CpuRefBackend`：全算子支持，代价 = 输出元素数 × 1（计算密集算子 ×4），
  作为跨后端正确性基准。
- `WasmBackend`：声明「无需新 kernel 即可低级化」的算子集合（52 个），`matmul` 代价更高，
  用来触发真实的后端切换。集合写成**带理由的排除表**（`WasmBackend::unsupported_reason`），
  `supports_op` 由它派生：只搬数据不造数的算子（`transpose`/`permute`/`narrow`/`concat`/
  `stack`/`embedding`）在 f32 模拟下是**精确**的，因此属于子集；`softmax` 就是
  exp/sum/div 的组合、`layer_norm` 是逐行的均值/方差/rsqrt/affine 组合，两者此前漏掉均属疏忽。剩下 9 个（`argmax` 串行扫描、`conv2d`/
  `max_pool2d`/`avg_pool2d` 窗口循环、`batch_norm` 跨批归一化与运行统计、
  `cross_entropy` 融合核、`einsum` 一般收缩、`sort`/`argsort` 缺一趟稳定比较扫描）各自写明理由。
  测试遍历全部 61 个 `OpKind`，
  断言每个要么被声明、要么带着非空理由——新增算子不能「悄悄不支持」。

### 5.5 规划算法

规划是**逐节点动态规划**，不是贪心：贪心按单节点代价选后端会忽略切换代价，
在「某个算子便宜 1.8、切换一次贵 2.0」时反而比全放一个后端更贵。

```
kernel[i][b] = estimate_cost(b, op_i) if b.supports_op(op_i) else -1
if any node has all kernel[i][b] == -1: raise BackendUnsupported
if switch_cost < 0: raise InvalidArgument
best[0][b] = kernel[0][b]
best[i][b] = kernel[i][b] + min(best[i-1][b], min_{b'!=b} best[i-1][b'] + switch_cost)
assignment = argmin_b best[N-1][b]
```

复杂度 `O(N·B²)`；地址表与 `prev` 一起保存，回溯得到每个节点的后端。并列时取列表中
靠前的后端，保证计划确定性。`segments` 由相邻 assignment 压缩得到，
`boundary_copies` 即切换次数，`total_cost` = 末行最优值（含切换代价）。

节点 id 是 `input_count + 位置`，因此 `ExecPlan::backend_of(node_id)` 按 id 查表
而不是按位置取数组：图带输入时直接用位置会读到邻节点的后端、节点 id 更大会越界——
这两个错误都在早期版本里出现过，现在由 `ir/reduce_wbtest.mbt` 的偏移用例钉住。

`plan(graph, backends)` 是 `switch_cost = 0.0` 的薄包装（等价于原贪心结果，
保持既有调用方与演示不变），`plan_with(graph, backends, switch_cost=..)` 暴露切换代价，
供「多后端协同」调参。空图直接返回空计划。segments 与 boundary_copies 是后续插入
设备间拷贝、做子图融合的依据；当前 `lower` 返回文本程序，便于在无代码生成器时验证语义。

`ExecPlan::audit(graph, backends)` 校验「计划是否真的能在这组后端上执行」：节点数是否
匹配、节点 id 是否都指向真实节点、每个 assignment 名的后端是否在传入列表中、该后端是否
`supports_op` 对应算子、segments 是否按顺序铺满 assignment、`boundary_copies` 是否等于段数
减一。返回问题列表（空表即通过），`is_executable` 是它的布尔包装。这一层是必要的：
`execute_with_plan` 默认按解释器逐节点算，不看 assignment，因此一份手搓或过期的计划
会「跑得通」但并不合法——审计把这种静默不一致变成可检测的结论。

### 5.6 执行与精度模拟

`execute(graph, inputs, dtype=F32)` 逐节点调用 `ops` 内核，并在每个节点后把结果
舍入到 `dtype`。因此：

- 同一张图可以分别在 F32 与 F16 下执行，用于验证容差矩阵；
- 解释器与 eager 路径共享内核，测试可直接对拍（`ir/ir_wbtest.mbt` 中 MLP 图
  对拍误差 < 1e-6）。

精度模拟只作用于浮点档位：`cast_to` 遇到整数/布尔张量直接放行。下标类输出（`TopKIndex`）
若被重标成 F32，读端拿到的是元素类型错误的张量——数值也许还等于原值，但 `dtype`
字段已经骗人，而这类错误在整型截断前不会显形。
`execute_with_plan(graph, inputs, plan, dtype=F32)` 是**按计划执行**：段内节点仍走
同一解释器，段边界把下一段要读、且由前段产生的值物化到新缓冲区（图输入本就在所有
后端可用，不参与搬运），并返回 `PlannedRun{outputs, transfers, tensors_copied}`。
返回值同时带 `segments: Array[RunSegment]`（每段的 `backend`/节点数/输出元素数/入口搬运
元素数），`copied_elements` 是全部边界的元素总量：转移次数衡量调度抖动，元素量衡量真实
带宽成本，例如 20 段计划搬 19 次、每次 16 个元素即 304 个元素。
`transfers` 必须等于 `plan.boundary_copies()`——两者一致即证明计划与图在节点数、
顺序、分段上没有漂移；`tensors_copied` 可以大于 `transfers`（一次切换可能搬多个值）。
计划缺节点、分段不连续或节点顺序错位均在执行前抛 `InvalidArgument`，
因此 `execute_with_plan` 不会静默地跑一个与计划不符的图。数值结果与 `execute` 逐位一致，
差别只在调度与搬运计数。

`segment_dtypes~` 让每段声明自己的精度（长度必须等于段数，否则 `InvalidArgument`）。
段内节点结果按本段精度舍入，段边界搬运时按**接收段**精度转换——这正是后端点
（如 F16 推理段）在真实设备上会发生的转换点。读取跨段值时也按本段精度再转一次，
`cast_to` 在精度相同时是空操作；因此图输入不必预先生成两份。混合精度运行的结果与
纯 F32 的差必须落在容差矩阵的 F16 档（`rtol 1e-2 / atol 1e-3`）内，`exec_plan_wbtest`
同时断言「确实有差异」与「差异在界内」，避免只测出一个恒等实现。

`timed~` 默认关闭；打开后 `RunSegment.elapsed_us` 记录该段墙钟耗时，`PlannedRun.elapsed_us`
记录整轮耗时（含边界搬运），单位微秒，`describe_segments()` 会为每段追加毫秒列。
计时只读时钟、不改算术：定时运行与不计时运行逐位一致，不计时运行所有耗时字段为 0。
整轮耗时 ≥ 各段之和，差额即段间记账与输出收集开销——这条不等式也是断言的落点。

`strict~` 配合 `backends~` 会在执行前跑一次 `audit`：把节点分给一个从未声明该算子的
后端时抛 `InvalidArgument`（错误消息带第一条问题），而不是继续按解释器算。默认关闭，
因为只用计划做调度实验的调用方不必携带后端列表。

### 5.7 图优化：死节点消除

建图是增量的，`set_outputs` 可以把任一已有节点设为输出；此后那些不再被任何输出
依赖的节点就成了死代码。它们会占计划槽位、参与后端选择、被执行分派，但没有任何人
读取结果。`Graph::prune()` 返回一张只含「输出可达节点」的新图：

- `input_count` 不变（输入槽对外语义固定），节点按定义顺序重编号，id 仍从
  `input_count` 连续递增，因此新图天然拓扑有序，可直接 `verify`/`plan`/执行；
- 输出为空表时按「最后一个节点是输出」处理，与 `execute` 的读取规则一致；
- 原图不被修改，调用方可以保留完整图、只对某个视图做规划；
- 输出直接引用输入槽（恒等图）时，结果是一张零节点图，`execute` 读输入槽即得结果。

`Graph::dead_node_count()` 只做一次可达性计数、不建新图，用于在真正剪枝前判断是否
值得剪。两者共用同一套遍历方向（从输出沿 `inputs` 反向走），因此计数与剪枝结果
恒等：`size() - dead_node_count() == prune().size()`。

死节点消除不改变数值：`prune` 只删节点、不改 `op`/`shape`/`attrs`，剪枝前后的
`execute` 输出逐位相同（`prune_wbtest` 断言）。它也不修复「输出指向输入」之外的
形状问题——那是 `infer_shapes`/`verify` 的职责。

### 5.7.1 `einsum` 的属性编码

`einsum` 的语义是字符串（`"ij,jk->ik"`）。自 `mtorch-graph/2` 起它直接写在节点的
`text` 字段里：保存下来的模型读起来就是人写的那一行，不需要任何解码。
数值编码（三组、每组前置长度，即 `[nA, a…, nB, b…, nOut, out…]`）只保留两个用途：
读 `mtorch-graph/1` 旧文档，以及把 spec 递给 `ops` 内核——内核收的还是字符串，
所以解析器仍然只有一个（内核的），语义也只有一份。新写入的文档不再产生这串数字。

形状规则独立于内核：按标签建维表，共享标签必须同维（否则 `ShapeMismatch`），
同一操作数内重复标签是未实现的对角形式（`InvalidArgument`），输出里出现任何
操作数都没有的标签同样拒绝；输出为空表示全收缩成标量，是合法情形。
`einsum` 不进 wasm 子集——真正的 WASM kernel 要覆盖整个一般收缩，规划器会把它
切到 `cpu-ref`，这一点由 `exec_plan_wbtest` 的分段断言钉住。

### 5.8 图持久化

`Graph::to_json(input_shapes~)` 把图写成带 `mtorch-graph/2` 标签的文档，
`graph_from_json` 读回。文档里带输入形状、每个节点的算子名/操作数/声明形状/属性
（以及需要时的 `text`）与输出列表，因此读者不需要知道图是怎么搭出来的。

版本策略是「读旧写新」：写端固定产出 `/2`，读端同时接受 `/2` 与 `/1`，其余标签
一律拒绝。旧文档里 `einsum` 的字符码属性在 `Node::spec` 里回退解码，因此一份
没有重新导出过的 `mtorch-graph/1` 模型仍然能执行（`serialize_wbtest` 有对拍用例）。

两个约束让它不只是「存一遍再读回来」：

1. **写之前校验**。`to_json` 先跑一次 `verify(input_shapes)`，声明形状与算子语义
   矛盾的图不会被写成文件——否则错误会从建图期推迟到某个下游读者的执行期。
2. **读时再校验**。`graph_from_json` 建完图后用文档自带的输入形状重跑
   `verify`，并且拒绝四种损坏：格式标签既不是 `/2` 也不是 `/1`、算子名不认识、
   元数不符（`add` 只给一个操作数）、缺字段（无 `nodes`/`inputs`）。手改过的
   形状会在这里被形状推断抓住，而不是变成一个长度正确、数值错误的张量。

算子名用 `OpKind::parse` 反解，与 `OpKind::to_str` 成对维护：新增算子两处都要改，
否则文档里的名字会被拒绝（`serialize_wbtest` 的未知算子用例钉住这条）。

权重刻意不进图文档。结构稳定、权重每步都在变，混在一起会让每次保存都重写一遍
结构，也让「换一组权重跑同一张图」变成解析成本；权重走 `Tensor::serialize`、
训练状态走优化器的 `mtorch-optimizer/1`，三者各自独立。

`Graph::node(id)` 按值 id 查节点，而节点 id 从 `input_count` 起编号——早期实现
直接用 id 下标 `nodes` 数组，任何多输入图都会读到相邻节点或越界；该函数此前没有
调用方，所以缺陷一直没暴露。序列化测试是第一个调用方，现在由它钉住偏移语义。
### 5.9 模型包

图文档只有结构，`Model` 把结构与权重打成一个 `mtorch-model/1` 文档，这才是真正
发出去的产物：读端不需要知道模型是怎么搭的，只调 `forward`。

输入槽按角色划分。`weight_slots` 列出的槽由包内权重填充，其余槽按槽号升序由
`forward` 的实参填充。这个划分是显式的而不是「前几个是数据、后面是权重」的位置
约定——位置约定在权重排在前面时会把乘法两侧弄反，而错的形状仍可能恰好相乘成功，
于是错误会一路静默到输出。装载时逐槽检查：槽号在图范围内、不重复、
每个权重的形状与对应槽的输入形状完全一致，最后再跑一次 `graph.verify`。

权重用 `Tensor::to_json` 内嵌，因而继承校验和：手改数值会在 `deserialize` 阶段
被拒，不会得到一个「能跑但算错」的模型。文档大小是结构加权重的总量（示例 MLP
为 1.6 KB），换权重不必重写结构，反之亦然。

### 5.10 训练产物如何离开模块

`nn` 的层与 `Model` 的权重槽对参数布局的约定相反：`nn.Linear` 存 `[out, in]`
（前向做 `x @ wᵀ`），IR 的 `Linear` 节点沿用 `ops.linear` 的口径存 `[in, out]`
（前向做 `matmul(x, w)`）。两条路径各自内部自洽，边界只有一处，就在导出时：
`examples/export.mbt` 用 `weight().transpose(0, 1)` 完成这一次转换，此后模块对象
与它的参数都不再参与。

这一步是导出唯一可能静默出错的地方——漏掉转置，形状在方阵下仍能相乘，包也能
正常装载、正常返回，只是答案错了。因此验收不看损失曲线，只看两件事：重载后的
`forward` 与训练时的模块输出逐位相同，且换一组训练步数（即换一组权重）后仍然
逐位相同。前者覆盖布局，后者覆盖「包确实带着当次的权重」而不是某个缓存值。

导出闭环也是首期验收里「CPU reference 后端 + 可交付产物」的最小证明：训练用
eager 路径，服务用图上路径，两者之间的全部契约就是这份文档。
### 5.11 参数初始化策略

层的构造函数原先各自硬编码一条规则：`U(-1/√fan_in, 1/√fan_in)`，也就是 PyTorch 对
`Linear`/`Conv2d` 的默认（`a = √5` 的 kaiming uniform）。这是一条好默认，但它是唯一
的选择；而深栈迟早要主动换：默认保持的是「扇入归一化后方差大致恒定」，一旦有
残差连接或非 ReLU 激活，这个假设就不再成立。

`nn/init.mbt` 把这条规则提成 `Init`，`Linear::new`、`Conv2d::new` 增加 `init~` 参数，
`Default` 与原实现逐位一致（同一 seed 得到同一组数），因此这是一次纯加法。每个变体
只写标准差，均匀分布的半宽由 `√3 · σ` 推出——把半宽和标准差分开写，就是两者发生漂移的
原因。

| 变体 | 标准差 | 均匀半宽 |
| --- | --- | --- |
| `Default` | `1/√(3·fan_in)` | `1/√fan_in` |
| `XavierUniform` / `XavierNormal` | `√(2/(fan_in+fan_out))` | `√(6/(fan_in+fan_out))` |
| `KaimingUniform(g)` / `KaimingNormal(g)` | `g·√(2/fan_in)` | `g·√(6/fan_in)` |
| `Normal(μ, σ)` | `σ` | — |
| `Zeros` | 0 | — |

`fan_in`/`fan_out` 由 `Init::fans` 从形状推出（卷积把空间尺寸折进两侧），也可以由调用
方直接传入——带 `groups` 的卷积真实扇入不等于形状乘积，这一点留给知道真相的一侧。

测试不靠「看起来差不多」：半宽与闭式解逐位比对，实现的方差与闭式标准差比对，样本量取到
估计量自身相对误差（约 `1/√(2n)`）比容差小一个数量级。写这套测试时立刻抓到一个实现
错误——kaiming 的半宽写成了 `g·6/√fan_in` 而不是 `g·√6/√fan_in`，量纲上差一个 `√fan_in`；
只有拿闭式解硬比才会暴露。

### 5.12 第三种意见：中心差分

`ops` 里每个算子的反向都是手写的，测试拿它跟闭式解或第二份实现对拍——两者有一个
共同的盲区：如果「错的」是同一处约定，两边会一致地错，测试全绿。中心差分对着前向
本身做，与前向、与闭式解都不共享代码，因此能看见那两类测试看不见的错误。

`gradcheck` 因此是发布包里的公共 API 而不是测试目录里的工具：下游写自定义算子时，
要做的正是同一件事。`check` 要求标量输出（多元素输出没有唯一的上游梯度，静默取
`data[0]` 会得到看似合理的错答案），报告同时给最大绝对误差与最大相对误差，并且
**取最坏值而不是均值**——均值是让单个坏元素藏在许多好元素后面的标准办法。

步长不能无限小：前向在 f32 上算，`1e-4` 以下截断误差的收益会被求值时的舍入吃掉，
默认 `1e-3` 让两类误差同量级。`self_check()` 用一组定点样本对 tanh/sigmoid/silu/
`mul`/mse 出报告——它同时是跨目标自检：native / wasm / js 的 f32 舍入不同，一个在
native 正确的导数可能在另一目标上漂移，而四个目标的测试都在跑同一份样本。

### 5.13 一个文档装下一次训练

参数检查点有两套落盘口径，按「要不要名字」区分：`mtorch-checkpoint/1` 是按 `parameters()`
位置排列的 JSON，装载要求同一份模块定义；`mtorch-state-bin/1`（`nn/named.mbt` + `nn/checkpoint.mbt`）
逐条带路径（`0.weight`），装载按名字找槽位，因此插层不会错位。路径由 `Module::parameter_names` 给出
——只有容器能拼出孩子的路径。单个张量的字节格式是 `mtorch-tensor-bin/1`（`tensor/binary.mbt`），
两种载荷都以 `Bytes` 交付，落盘留给调用方。

参数检查点（`mtorch-checkpoint/1`）与优化器状态（`mtorch-optimizer/1`）刻意分开放
在各自的包里，因为它们的变化频率不同：结构稳定、权重每步都在变、矩估计又各自一套。
但「续训」需要的是**三者与时间点一起**：只装回参数与矩，却把 `step` 从 0 重新数，
调度器就会把学习率打回预热起点，而权重已经是训练中段的——这种错误不会报错，只会
让续训的那条曲线悄悄偏离直跑的那条。

`train` 因此只做一件事：把两者套进 `mtorch-training/1`，并把 `step` / `epoch` / `lr`
写在同级字段里。内层格式原样保留（嵌套的检查点与优化器 payload 仍可单独读出），所以
这个包是**胶水而不是新格式**：读 `mtorch-optimizer/1` 的工具不需要改。`peek` 让调用方
在**不构建模型**的前提下回答「这是第几步、当时速率多少」，因为重建模型本身有代价
（随机初始化、设备放置），不该为了看一眼元数据就付。

`load` 的顺序是有意的：先校验参数个数，再写参数，最后才恢复优化器状态。个数不符在
写任何东西之前就拒绝，避免「一半参数被覆盖」的中间态；优化器种类不符由内层
`load_state_json` 报出，错误信息里带具体种类（`optimizer state is adam but this
optimizer is sgd`），而不是模糊的形状错误。`optim.OptimizerState` trait 的存在是为了让
`save`/`load` 的签名不出现三个具体类型——它转调既有的 `state_json`/`load_state_json`，
不改变那些方法的行为。

## 6. 数值一致性策略

| dtype | rtol | atol | 用途 |
| --- | --- | --- | --- |
| F32 | 1e-4 | 1e-5 | 默认训练/推理精度 |
| F16 | 1e-2 | 1e-3 | 低精度推理路径 |
| BF16 | 5e-2 | 5e-3 | 极低精度推理路径 |

容差矩阵的唯一实现在 `core/tolerance.mbt`：`DT`DType::tolerance()` 返回该精度档的 `Tolerance{rtol, atol}`，`Tolerance::allows(expected, actual)` 用 `|Δ| ≤ atol + rtol·|expected|` 判定，整数/布尔档的 `rtol` 与 `atol` 均为 0（要求精确相等）。测试里不再各自写死 1e-2/1e-3，`ir/ir_wbtest.mbt` 的 F16 对拍已改为从 `@core.DType::F16.tolerance()` 取值，基准与文档共用同一组数字。
`max_relative_error(expected, actual)` 给出两个等长缓冲区的最坏相对误差（以 `max(|e|, 1)` 为尺度），用于把「差多少」写进断言消息而不是只给布尔结果。

一致性测试分两类：

1. **IR vs eager**：同一图结构分别走解释器与手写 eager 组合，逐元素比较；
2. **精度 vs 精度**：同一图在 F32/F16 下执行，按上表断言。

## 7. 模块与优化器

- `Module` trait：`forward / parameters / set_training / name`。trait 方法只能经
  `&Module` 调用，因此每个模块另提供 inherent 方法（如 `Linear::apply`、
  `Sequential::params`）便于直接使用。
- `Sequential` 持有 `Array[&Module]`，`forward` 串联、`parameters` 拼接、
  `set_training` 广播到子模块。
- `Identity` 是零参数、值直通的占位模块：把「可选分支关闭」和「真的接一个空层」写成同一种形状，
  `Sequential` 描述、参数计数与检查点因此都可比较。
- `ModuleList` 同样聚合参数与训练态，但保留下标：`apply_at` 只跑其中一块（残差塔、逐层探测），
  `get`/`set_at` 在构造后仍可定位与替换；越界下标抛 `InvalidArgument` 而非回绕，避免把数据路由到错的层。
- `SGD` 支持 momentum/weight decay/Nesterov，`RMSprop` 用梯度平方的滑动平均做归一化（`eps` 在开方外，零梯度坐标位移严格为 0，与 PyTorch 一致），`Adam` 维护一阶二阶矩并按
  `1-β^t` 做偏差修正，`AdamW` 复用 `Adam` 结构并以 `decoupled_decay` 开关
  区分解耦衰减与 L2 正则。
- `clip_grad_norm` 先求全局 L2 范数，再原地缩放；`clip_grad_norm_per_param` 逐个参数裁剪后返回
  `sqrt(Σ min(norm_i, max_norm)²)`（与 PyTorch 的逐参数语义一致，避免一个爆炸层拖小其余层的学习步长）；
  `clip_grad_value` 逐元素截断。
- `lr_scale`：逐参数学习率乘子（缺省空数组即全 1，且不引入任何额外乘法）；fine-tune 时把主干与头部写成不同倍率，
  调度只改写基准 `lr`，组间比例因此保持不变。
- 学习率调度（`StepLR` / `ExponentialLR` / `CosineAnnealingLR` / `LinearWarmup` / `WarmupCosineLR`）是与优化器解耦的纯 `epoch -> lr` 对象：只读遍历不改变训练状态，可用同一对象分别驱动 `SGD` 与 `Adam`，每轮由调用方 `opt.set_learning_rate(sched.lr(epoch))` 推入。`CosineAnnealingLR` 单周期在 `t_max` 后钳在 `min_lr`，不回升。

## 8. 关键取舍

| 取舍 | 选择 | 理由 |
| --- | --- | --- |
| 视图 | 物化 | 避免 strided kernel 的复杂度，先保证语义与梯度正确 |
| 矩阵乘 | 右操作数先转置，再走 4×4 分块内核（内层无检查访存） | 两侧都按行连续读；16 个累加器复用 8 次加载，越界检查由循环条件保证，反向复用同一内核 |
| 存储 | f64 + dtype 舍入 | 一套内核覆盖多精度，低精度可测试 |
| 张量创建 | 直接接管缓冲区（`from_owned`） | 创建期不再整块复制；主语句已独占数组，无需防御性拷贝 |
| 多后端规划 | 逐节点贪心 → `(node, backend)` 动态规划，切换代价可配 | 贪心看不到跨节点影响：便宜算子与便宜切换并存时会做出比单后端更贵的计划；DP 仍为 `O(N·B²)`，`switch_cost=0` 时与贪心同解 |
| 超越函数 | 同包分派，native 用 `libm`、wasm/js 用多项式；`pow` 先折叠常数指数 | 跨包调用在 native 不内联（已在 softmax 上实测退化）；`exp`/`tanh` 的 `libm` 在 native 更快，`pow` 折叠在两端都更快 |
| 建图 | 闭包 `grad_fn` | 无需全局 tape，节点生命周期由引用计数管理 |
| IR 接入 | 独立子系统 + 对拍 | 首期先验证 IR 语义，再替换 eager 执行路径 |
| WASM 后端 | 精度模拟 + 子集声明 | 在无 codegen 时仍能验证规划、切段与容差 |

## 9. 扩展指南

新增算子：在 `core` 无需改动；在 `ir/op.mbt` 增加 `OpKind` 分支与元数；
在 `ops` 实现前向/反向；在 `ir/exec.mbt` 增加解释分支；在 `backend.mbt` 按需
声明支持；补有限差分测试。

新增后端：实现 `Backend` 四方法，声明 `supports_op` 子集与代价模型，即可被
`plan` 选中；边界拷贝与子图融合由规划层统一处理。

### `matmul` 的两条前向路线

`ops/matmul.mbt` 里有两条路，按左操作数的行数分：`m <= 64` 走 `matvec_into`（不建转置副本，
按右操作数自己的行读，八行一组进流水线，内层读与输出读改写用 `unsafe_get`/`unsafe_set`），
`m >= 65` 走 tiled 内核（4x4 寄存器分块，右操作数先转置成顺排副本，代价由 `m` 摊薄，内层同样无检查访存）。

为什么分界在 64 而不是 2：tiled 内核的成本在 `m` 小时几乎是**常数**——一次 `K * N` 的转置（768²
权重 4.7 MB）加一遍分块走查，`m = 2` 与 `m = 8` 都是 4.6–5.5 ms；而 `matvec_into` 每行各读一遍
权重却跑到 22 GB/s，逐行的总成本随 `m` 线性上涨，两者在 `m = 128` 附近交叉。取 64 是交叉点的
一半（`m = 64` 仍有 1.2 倍余量），把「小批量推理」的整段留在快路上。

反向**不跟前向分**：`dB = Aᵀ @ G` 要累加 `m` 个整矩阵更新，逐行重读权重在那里是错的，所以
`m >= 2` 的反向一律走 tiled 内核（`dA = G @ Bᵀ` 用未转置的 `b`，`dB` 两侧各转置一次）；
`m == 1` 的反向才有专用形式：`dA` 用 `row_dots_into` 按右操作数的行做点积，`dB` 是外积。
批量路径的 `m == 1` 分支连转置 scratch 都不分配，`m <= 64` 分支按「批次偏移 + 行偏移」各调一次
`matvec_into`。

和式都沿 `p` 单调累加，八行块只是把八项乘加写进同一条左结合链，因此 `m = 1` 与 `m <= 64` 的前向
与 `m = 1` 内核**逐位一致**；`matvec` 与 tiled 两条路线之间只在累加器的合并方式上不同，容差 `1e-12`。

tiled 内核的 4×4 分块高度是量出来的：5×4（20 个累加器）与 6×4 / 8×4 在同一进程里交替跑
（同一形状取多轮最小），相对 4×4 没有稳定收益，8×4 在窄 `n` 以外的形状还会变慢（寄存器溢出）。
保留 4×4，把内层 8 次读与 16 次写回换成 `unsafe_get` / `unsafe_set`——它们由三层循环条件
（`i + 4 <= m`、`j + 4 <= n`、`p < k`）限定在缓冲区内——同进程 A/B 从 3.4–4.8 升到 5.2–6.9 GFLOP/s
（内核），整条 `matmul` 六个形状全部变快。数据乱序、余数边界与批量偏移由
`ops/matmul_unchecked_tile_sprint275_wbtest.mbt` 的四条用例守住。

单行的 `matvec_into` 在 0.1.431 也换成同样的无检查访问：八行块与余数循环的读、以及输出
`out[o_off + j]` 的读改写，索引由 `p + 8 <= kk`、`p < kk`、`j < n` 与调用方偏移保证。wasm 上
`[64,64]@[64,64]` 436 → 245 µs、`[1,768]@[768,768]` 712 → 428 µs；native 后者 336 → 168 µs。
这样 tiled 与逐行两条路在 wasm 上同步变快，PC-1 的 `matmul` 缩放比从 2.90 回到 4.64
（承诺带 [4,12.5]，native 10.57 也在带内）。四条边界用例在
`ops/matvec_unchecked_sprint276_wbtest.mbt`。

`nn.Linear::apply` 走 `ops.linear_transposed(x, weight, bias)`：权重按 `[out, in]` 直接读，
不物化 `weight.t()`。仅当本次调用不建图（`@core.is_grad_enabled()` 为假或两个操作数都不要求
梯度）时走拷贝免费路：输入行数在 `1..32` 时逐行调用八输出一组的 `linear_row_into`（八个独立
累加器，`p` 升序）；`rows >= 65` 时直接把 `[out, in]` 权重交给 4x4 `matmul_kernel_into`
（该布局就是它期待的转置右操作数 `btd`），跳过转置副本与中间缓冲；`rows == 0`、`33..64`
或需要记录时回退 `matmul(x, weight.t())`，保留原 tape。快路输出与 `matmul(x, weight.t())`
逐位相同；`33..64` 留在回退是因为 `matvec` 的 8 项更新与 tiled 内核末位会重新结合（差
1 ulp），且 wasm 64 行行内核慢于已转置 `matvec`（0.84×）。判据在
`ops/linear_transposed_rows_sprint278_wbtest.mbt` 与
`ops/linear_tiled_rows_sprint280_wbtest.mbt`。

## 10. 测试矩阵

| 层 | 测试文件 | 覆盖点 |
| --- | --- | --- |
| 根包 | `torch_wbtest.mbt` | 版本与容差元数据 |
| `core` | `tolerance_wbtest.mbt`、`nonfinite_cast_wbtest.mbt`、`tolerance_nonfinite_wbtest.mbt`、`numel_limit_sprint68_wbtest.mbt`、`cat_chunks_sprint69_wbtest.mbt`、`cat_scalar_sprint69_wbtest.mbt`、`copy_tape_sprint70_wbtest.mbt` | 5 项：容差矩阵取值（F32/F16/BF16 与整数档）、`allows` 的相对/绝对项组合与双侧、整数档零容差、`cast_value` 在各精度档落在界内且幂等、`max_relative_error` 取最坏元素与长度不符报错；非有限值 3 项：三种浮点 dtype 保留 `±inf` 与 `NaN`（0.1.213 之前 `f16(inf)` 变 `NaN`）、指数范围不钳制的现状被钉住；比较口径 4 项（0.1.214）：`±inf` 只与自己相容、异号无穷不相容、`NaN` 与任何值（含自己）都不相容、有限带宽不变（含 `I32` 零容差）、`max_relative_error` 遇无穷或 `NaN` 返回 `inf`；元素数上限 6 项（0.1.217）：`[65536, 65536]` 报真实乘积 `4294967296` 而不是回绕成 0、`[46341, 46341]` 越限一分也拒、`[46340, 46340]` 与 `[]` 照常返回、`0` 轴优先（`[65536, 65536, 0]` = 0）、负轴仍是第一句拒绝、广播 `[65536,1]×[1,65536]` 被同一句拦下且合法广播与 `ShapeMismatch` 不受影响 |
| `numerics` | `fastmath_wbtest.mbt`、`exp_wbtest.mbt`、`fastmath2_wbtest.mbt`、`precision_bounds_sprint76_wbtest.mbt` | 14 项：`fast_ln` 精度（含次正规与特殊值）、turn 制 sin/cos、`fast_exp`/`approx_exp` 精度、`fast_tanh` 全域误差与饱和/符号、`fast_pow` 相对误差与 IEEE 特殊值、各核特殊值一致性；精度口径 4 项（0.1.225：`approx_exp` 相对误差 ≤ 1.7e-7（实测 1.61e-7，最差点 `x=-2.43`）、`fast_tanh` 绝对误差 ≤ 6.5e-8（实测 6.20e-8，最差点 `x=0.52`）、`fast_exp` 相对误差 ≤ 1e-11（实测 9.4e-12，`x=-595.76`）、`0.25` 接缝两侧与参考值差 < 6.5e-8） |
| `tensor` | `create_wbtest.mbt`、`nonfinite_roundtrip_wbtest.mbt`、`compare_nonfinite_wbtest.mbt`、`uniform_bounds_sprint67_wbtest.mbt`、`view_negative_axis_sprint67_wbtest.mbt`、`numel_limit_sprint68_wbtest.mbt`、`cat_chunks_sprint69_wbtest.mbt`、`cat_scalar_sprint69_wbtest.mbt`、`copy_tape_sprint70_wbtest.mbt`、`arange_nan_sprint84_wbtest.mbt` | 5 项：`randn` 均值/方差/±1σ 占比、`rand` 均匀性、定种可复现；非有限往返 5 项：`NaN`/`±inf` 的 `serialize`→`deserialize`、三种 dtype 保持、`checksum` 的 NaN 双向不可互换、未知字符串仍拒；比较口径 5 项（0.1.214）：相等的无穷算近、异号无穷不近、`NaN` 永不近、`NaN` 位让 `max_abs_diff` 返回 `inf`、相等无穷差为 0 且有限值仍走容差带；采样区间 5 项（0.1.216）：反向区间报错而非 `PanicError`（含空形状先校验）、非有限边界先于顺序判定（`NaN`/`±inf`/`[inf,inf]`）、`low == high` 返回常量且保 dtype、合法区间与 `rand` 同种子逐位相同、`device~` 补齐；负轴 3 项（0.1.216）：`transpose(-1,0)`/`(-2,-1)` 与正写逐位相同且 `-3` 仍拒、`unsqueeze` 的 `[-rank-1, rank]` 窗口、`flatten_from` 的负起点；元素数上限 4 项（0.1.217）：构造器拒绝 `[65536,65536]` 与回绕成 65536 的 `[65536,65537]`、`from_data` 先报形状而真长度不符仍报长度、`reshape` 无从夹带、`[65536,65536,0]` 空张量仍可用；`cat` 5 项（0.1.218）：空首块时逐块落位（两块与四块）、`[0, 3]` 的尾部乘积是 3 而不是 0、rank-0 报 `cat needs at least one axis` 而不是越界读、dtype 与 device 混用各自拒绝、`requires_grad` 跟随输入、单块结果仍是副本；`copy` 3 项（0.1.219）：副本接链路（`graph_size=2`、源仍是叶子）、`no_grad` 下不记录、独立缓冲改副本不回流源；`arange` 的 `NaN` 步长 2 项（0.1.233：构造即拒而不是静默返回空张量、`step = 2.0` 仍给 5 个元素且零宽区间仍合法） |
| `ops` | `ops_wbtest.mbt`、`ops_grad_wbtest.mbt`、`matvec_sprint270_wbtest.mbt`、`matmul_rows_sprint273_wbtest.mbt`（八行流水线与 `m <= 64` 行路：与手写 `p` 升序求和各 `1` 项、逐位比对边界与批量偏移）、`ops_index_wbtest.mbt`、`attention_wbtest.mbt`、`einsum_wbtest.mbt`、`bmm_wbtest.mbt`、`select_wbtest.mbt`、`broadcast_limit_sprint68_wbtest.mbt`、`cat_grad_sprint69_wbtest.mbt`、`copy_grad_sprint70_wbtest.mbt`、`argmax_index_sprint70_wbtest.mbt`、`loss_index_sprint79_wbtest.mbt`、`norm_eps_sprint87_wbtest.mbt`、`bce_target_nan_sprint92_wbtest.mbt` | 75 项：元数据、广播、matmul（含分块边缘）、激活/softmax、conv、pool、norm、loss、no_grad、序列化 + 7 项组合算子有限差分校验 + `clamp`/`permute`/`narrow`/`stack`/`avg_pool2d` 的值、梯度路由与越界拒绝（含 `max_pool2d`/`conv2d` 窗口大于输入的回归）、`pad` 的逐轴填充值与反向裁剪、奇数长度/负值/轴数超限拒绝、`topk` 的逐行取值与下标顺序（含取最小）、梯度只落在被选位置、k 越界拒绝、`scatter_add` 的重复下标累加与 `t`/`src` 梯度分流、越界与长度/形状拒绝、`einsum` 与 `matmul` 的一致性、批量收缩、外积、两个操作数的梯度回填与 spec 拒绝、`bmm` 与逐批 `matmul` 的一致性、矩形批、两个操作数的梯度与秩/批/内维拒绝、`select` 的分支梯度与列广播、`masked_fill` 的按掩码填充与梯度分流、dtype 拒绝、`bce_loss` 的手算值与梯度符号、饱和预测下损失与梯度仍有界、数值梯度对拍、`bce_with_logits_loss` 的闭式梯度与稳定形式、两种形式在非饱和区间一致、尺寸不符与目标越界拒绝 、`attention_empty_batch_sprint66_wbtest.mbt`（空批注意力 2 项，0.1.215：`B = 0` 返回 `[0,T,D]` 而不是 `PanicError`、空输出保持 query 的 dtype）、`transpose_negative_axis_grad_sprint67_wbtest.mbt`（负轴转置的梯度路由 1 项，0.1.216：`sum(x^T * w)` 对 `x` 的梯度是 `w^T`，形状回到输入布局）、`broadcast_limit_sprint68_wbtest.mbt`（广播的元素数上限 2 项，0.1.217：`add`/`mul` 在 `[65536,1]×[1,65536]` 上报 `needs 4294967296 elements`、合法的 `[65536,1]×[1,2]` 照旧得 `[65536,2]`）、`cat_grad_sprint69_wbtest.mbt`（`cat` 的梯度 2 项，0.1.218：`sum(cat([x,x]))` 对 `x` 的梯度是 `2,2,2`（与 `concat` 一致）、两块带不同权重时按块切分回填 `10,20` 与 `30,40`）、`copy_grad_sprint70_wbtest.mbt`（副本的梯度 2 项，0.1.219：`sum(x.copy())` 使 `x.grad=[1,1,1]`、`sum(mul(x.copy(), w))` 回填 `[10,20]`）、`argmax_index_sprint70_wbtest.mbt`（下标 dtype 1 项，0.1.219：`bool`/`f16`/`i32`/`f32` 输入一律回 `i32`，`bool[0,0,1]` 回 2 而非 1、f16 4100 元素最大在 4099 回 4099 而非 4100）；损失函数的类别下标 4 项（0.1.228：`cross_entropy` 对 `1.5` 报 `target class 1.5 is not an integer` 而不是取第 1 类、`-0.5` 不再变成第 0 类、`nll_loss` 同样两条、`NaN` 目标不被读成第 0 类）、`eps` 值域 2 项（0.1.236：`layer_norm` / `batch_norm` 对 `NaN`、`-1`、`+inf` 各报 `... eps must be finite and non-negative, got ...`，`eps = 0.0` 仍给 `-1.2247, 0, 1.2247` 与 `-1, -1, 1, 1`，默认 `1e-5` 仍归一化）；BCE 目标 2 项（0.1.241：`bce_loss` 与 `bce_with_logits_loss` 对 `NaN` 标签各报`… targets must be in [0, 1], got NaN`，闭区间的两个端点 `0.0` / `1.0` 仍给原来的 loss 与梯度（`p = 0.8` 时 `-ln 0.8` 与 `-ln 0.2`、梯度 `-1.25`；logits 形式 `ln 2` 与 `sigmoid(0) - t` 的 `±0.5`），`1.5` / `+inf` 仍被拒） |
| `nn` | `nn_wbtest.mbt`、`freeze_wbtest.mbt`、`init_wbtest.mbt`、`container_wbtest.mbt`、`compare_nonfinite_wbtest.mbt`、`batchnorm_unbiased_sprint77_wbtest.mbt`、`batchnorm_empty_batch_sprint81_wbtest.mbt`、`batchnorm_params_sprint82_wbtest.mbt`、`dropout_nan_sprint84_wbtest.mbt`、`norm_eps_sprint85_wbtest.mbt`、`eps_inf_sprint86_wbtest.mbt`、`embedding_table_dtype_sprint88_wbtest.mbt`、`batchnorm_rank_sprint89_wbtest.mbt` | 74 项：Linear/Conv2d 形状、Sequential、Dropout、Embedding 梯度（含重复行累加、`load_table` 与越界/空批/零行拒绝）、检查点往返（两个不同种子模型装载后逐元素一致）与截断/异形/异格式/坏 JSON 拒绝）、`checkpoint_dtype_sprint71_wbtest.mbt`（装载值域 2 项，0.1.220：f32 的 0.1/0.2 装进 f16 参数后是 0.0999755859375/0.199951171875、装载后再存出的文档与把它再装进一个同 dtype 模块后存出的逐字节相同）、BatchNorm 切换、LayerNorm、运行统计与通道主序参考值逐通道对齐（含 momentum=1 的均值/方差定值）、滑动方差无偏口径 5 项（0.1.226：`running_var` 折的是 `accs/(count-1)` 而不是归一化用的 `accs/count`，2 个值 [3,5] 折出 2.0、momentum=0.5 混成 1.5、eval 用 `1/sqrt(2)` 归一化、`count==1` 只折均值不动方差、[1,2,3,4] 得 5/3 而与 1.25 差 >0.1）、空批的零样本语义 4 项（0.1.230：`apply(zeros([0,1,1,2]))` 之后 `running_mean` 仍是 0.0 而不是 `NaN`、空批之后的 `eval` 仍给 `±1/√2`、`H = 0` 的 `[1,1,0,2]` 同样不折、非空批照旧折出 2.0/2.0）、超参值域 6 项（0.1.231：`momentum` 的 `1.5` / `-0.1` / `NaN` 与 `eps` 的 `-1` / `NaN` 在构造时即报 `InvalidArgument`、`BatchNorm1d` 继承同一句；闭区间 `0` 与 `1`、`eps = 0.0` 与默认值仍可用且折出旧值）、`Dropout` 的 `p = NaN` 2 项（0.1.233：构造即拒而不是让遮罩比较恒假、`p = 0.0` 仍合法且 `p = 1.0` 仍在外）、归一化层的 `eps` 与 `normalized_shape` 4 项（0.1.234：`LayerNorm` 的 `eps` 拒 `NaN` 与负数、`normalized_shape` 拒 0 与负数、`GroupNorm` 的 `eps` 同；`eps = 0.0` 仍给出实测的 `-1.2247447967529297`，`GroupNorm` 默认 `1e-5` 仍给出 `-0.9999799728393555`）、`eps = +inf` 2 项（0.1.235：四个类都拒 `+inf`、`0.0` / `1e-12` / `1e-3` 仍构造且 `eps = 0` 的一批仍给 `-1, 1`）、momentum=0 冻结统计、eval 态按累计统计归一化、统计更新不改动输入批次、多头注意力形状/参数梯度/头数整除与批维校验、分组归一化的分组均值/方差与参数梯度、组数不能整除通道/通道数或 rank 不符的拒绝、Transformer 块形状/参数梯度覆盖/手写 SGD 降低 MSE/嵌入宽度不符拒绝、GRU 单步的状态更新与四参数梯度覆盖、隐式零状态与显式零状态逐位一致、输入/状态形状不符拒绝、LSTM 双状态更新与四参数梯度覆盖（含单元状态回传）、隐式零状态与显式零状态逐位一致、状态/输入形状不符拒绝、冻结层的权重在训练后逐位不变而其余层确实移动、可训练参数计数随冻结/解冻变化（差值与首层参数量相等）、冻结的操作数在受追踪算子下不写梯度而相邻操作数照常拿到梯度；比较口径 2 项（0.1.214）：含 `±inf` 的模型经 `save_parameters`→`load_parameters` 后 `same_parameters` 为 `true`、把权重翻成异号无穷必须为 `false`；预训练表的 dtype 2 项（0.1.237：`i32` / `i64` / `bool` 表在 `load_table` 处报 `must hold floating-point values` 且权重不被写入、`f32` 表逐位相等且 `apply` 回填正确、`f16` 表装入后 dtype 仍是 `f32` 而值是取整后的 `0.0999755859375`）；批统计的秩 3 项（0.1.238：eval 态 `[2,2]` / `[4,2]` 都报 `BatchNorm2d expects a 4-D tensor` 而不是广播出更多元素、`update_running` 对 rank-1/2/3 报 `running statistics need a 4-D tensor` 且不写入统计、rank-4 的 train 与 eval 仍给 `-1, 1` 与 `running_mean = 1.5`）； |
| `optim` | `optim_wbtest.mbt`、`scheduler_wbtest.mbt`、`warmup_wbtest.mbt`、`rmsprop_wbtest.mbt`、`state_wbtest.mbt`、`nonfinite_state_wbtest.mbt`、`clip_nonfinite_sprint73_wbtest.mbt`、`nan_guard_sprint83_wbtest.mbt`、`schedulers_nan_sprint84_wbtest.mbt`、`min_lr_nan_sprint91_wbtest.mbt` | 51 项：SGD 收敛、momentum+wd、Adam/AdamW 闭式单步、梯度清零、全局裁剪、逐参数裁剪（各自封顶/小梯度不动/非正上限被拒）、非法超参 + 3 个调度器的取值与边界、非法超参、调度器驱动更新量、预热与余弦预热；非有限梯度上的裁剪 4 项（`inf` 不缩放且如实返回范数、`per_param` 不谎报、`NaN` 原样穿过、有限照旧裁）、非有限状态 3 项：Adam 的 `m`/`v` 与 SGD 的 `velocity` 带 `NaN`/`inf` 往返、非数字缓冲仍拒的取值/单调性/退化与非法参数、RMSprop 首步与梯度尺度无关（等于 `lr/√(1-α)`）、稳态步长收敛到 `lr`、momentum 累积放大、零梯度严格不动、weight decay 拉向零、状态往返后走步逐位一致、跨种类与异形缓冲区拒绝、5 组非法超参拒绝、优化器状态 JSON 往返（Adam 六步与 3+3 步恢复逐位相同、SGD 动量缓冲往返逐位相同、跨优化器种类拒绝、参数个数不符拒绝、坏 JSON 与错 tag 拒绝、学习率随笔记录恢复）、`NaN` 穿不过区间 6 项（0.1.232：SGD 的 `lr`/`momentum`、RMSprop 的五条边界、Adam 与 AdamW 的 `betas`/`eps`/`weight_decay` 在构造与 `set_learning_rate` 处都拒 `NaN`，两个裁剪上限同理；`momentum = 0` 与既有全部合法值仍能构造）、调度器与 `lr_scale` 的 `NaN` 5 项（0.1.233：`StepLR`/`ExponentialLR` 的 `base` 与 `gamma`、`ReduceLROnPlateau` 的 `base` 与 `factor`、`uniform_lr_scale` 与 `grouped_lr_scale` 的缩放值都拒 `NaN`；`gamma = 1.0` 与 `factor = 0.1` 等既有值仍能构造）；调度器地板 2 项（0.1.240：`CosineAnnealingLR` / `WarmupCosineLR` / `ReduceLROnPlateau` 的 `min_lr = NaN` 都报各自那句 `min_lr must be in [0, base…)`；`min_lr == base` 在闭区间的余弦上仍合法并给出恒定的 `1.0`，在半开的两处仍被拒，`0.1` 与 `0.0` 仍给出原来的数值） |
| `train` | `training_state_wbtest.mbt`、`nonfinite_policy_sprint74_wbtest.mbt`、`zerograds_momentum_sprint75_wbtest.mbt`、`snapshot_shape_sprint78_wbtest.mbt`、`label_index_sprint80_wbtest.mbt`、`early_stop_nan_sprint84_wbtest.mbt`、`checkpoint_lr_sprint90_wbtest.mbt` | 28 项：保存后元数据（step/epoch/lr/张量数）正确、重建模块装载后参数逐位一致、中途断开再续训与直跑参数差为 0、`peek` 不改动模型、装载到不同大小模块按张量数拒绝且不写入、跨优化器种类拒绝并报出种类、非法 step/lr 与外来格式/坏 JSON 拒绝 ；非有限梯度的处置 7 项（0.1.223：`on_nonfinite` 的三种取值在四个驱动上——溢出批被丢弃且权重逐位不动、默认仍照走、清零后进报告不进权重、`NaN` 梯度同样拦截、累加驱动按逻辑批整体丢、`fit` 不再在 `history` 追加处死掉、标志名往返且错拼为 `None`）；`ZeroGrads` 在动量/weight decay/Adam 下的真实位移 4 项（0.1.224：动量把权重推到 `lr*momentum*v`、`SkipBatch` 对照冻结、L2 仍拉权重、Adam 矩衰减且权重继续动）；快照回写的形状与 dtype 4 项（0.1.227：`[2,3]` 快照写进 `[3,2]` 被 `InvalidArgument` 拒绝且目标仍是全 0、`ParameterAnchor` 同一句拒绝且 `matches` 答 `false`、`f32` 的 `0.1` 回写进 `f16` 参数落地 `0.0999755859375`（`BestWeights` 与 anchor 两侧）、同形状回写与源逐位相等）标签读取要整 4 项（0.1.229：`accuracy` 对 `-0.5` 与 `1.5` 各报 `target class … is not an integer` 而不是算成命中/未中、`top_k_accuracy` 对 `-0.25` 同一句、`confusion_matrix` 对 `-0.5` 同一句；整数标签四条路径的数值不变）；早停容差 1 项（0.1.233：`min_delta = NaN` 构造即拒，`0.0` 仍合法且 `patience = 2` 的计数仍照旧）；检查点的 lr 2 项（0.1.239：`save` 对 `NaN` / `+inf` / `0.0` / `-1.0` 都报 `training learning rate must be finite and positive`，不再写出 `peek` 读不回来的文档；`0.1` / `1.0e-4` / `3.0` 三个有限值往返后 `peek` 的 `lr` 逐位相等，而 `"lr":"NaN"` 的旧文档仍在恢复时报 `IoError: training state has no numeric field lr`） |
| `ir`（子集声明） | `wasm_subset_wbtest.mbt` | 5 项：54 个 `OpKind` 逐个断言「被声明」或「有非空理由」（49 / 9 计数）、纯搬运算子与 `softmax` 被声明、movement 图（matmul→transpose→softmax→narrow→concat→stack）在 wasm 上单段且与 cpu-ref 逐位一致、`embedding` gather 单段执行、被排除的 `conv2d` 仍然切段且理由可读 |
| `gradcheck` | `gradcheck_wbtest.mbt`、`ops_check_wbtest.mbt`、`vjp_wbtest.mbt`、`module_check_wbtest.mbt` | 4 项（扩展目录：20 行全部通过、行数下限、`assert_ops_check` 计数、零容差被报为失败、名字唯一）+ 原 6 项：tanh/sigmoid/silu、乘积与复合、mse 与中心差分一致（atol 1e-3）、数值侧自身经 `d(3x)/dx = 3` 标定、非标量输出/无梯度输入/空输入被拒、报告取最坏值而非均值 |
| `ir` | `ir_wbtest.mbt`、`shape_wbtest.mbt`、`op_coverage_wbtest.mbt`、`planner_wbtest.mbt`、`exec_plan_wbtest.mbt`、`view_wbtest.mbt`、`reduce_wbtest.mbt`、`embed_wbtest.mbt`、`retarget_wbtest.mbt`、`prune_wbtest.mbt`、`audit_wbtest.mbt`、`serialize_wbtest.mbt`、`model_wbtest.mbt`、`einsum_wbtest.mbt` | 99 项：IR/eager 对拍、后端切段、无后端拒绝、F32/F16 一致性、非法图、`Linear` 带 bias 执行、全 35 个 `OpKind` 可执行性、形状推断与声明不符/广播不兼容/卷积窗口过大/维度越界的报错、DP 规划在切换代价下减少分段/无后端拒绝/空图与负代价、按计划执行与 eager 逐位一致/搬运计数自洽/F16 精度/计划与图不符的拒绝、段级记录的节点/元素/搬运量核算、`reshape`+`transpose` 视图链与 eager 逐位一致/rank-3 轴交换/元素数不匹配被拒/低精度路径、分段精度 f32/f16 混排落在容差内、段精度表与段数不符被拒、`sum_dim`/`mean_dim` 的 keepdim 与 eager 逐值一致、负 dim、keepdim 形状声明错误被拒、`embedding` 的 rank-1/rank-2 索引输出形状与 eager 一致、越界索引报错、重复索引梯度累加、全局 `max`/`min`/`argmax` 与 eager 一致且为 rank-0、并列最大值取首个下标、非标量声明被拒、`wasm` 声明 `max`/`min` 但不声明 `argmax` 因而在计划中被切到 `cpu-ref`、节点 id 带输入槽偏移时计划查询仍正确且未知 id 报错、`retarget` 按新 batch 重推声明形状且原图不变、新输入不匹配时报形状错、`reshape` 固定目标下元素数变化被拒、重定向后的图按计划执行结果与 eager 一致、不计时的耗时字段全为 0 且描述里无耗时列、定时运行与不计时逐位一致且整轮耗时不少于各段之和、单段 `matmul` 定时运行耗时非负且被整轮覆盖、剪枝删掉无输出依赖的节点并保持 id 连续/剪枝前后 `execute` 逐位一致/剪枝后计划仍可执行/隐式末节点输出形式下剪枝正确/原图不变且剪枝幂等/输出即输入时剪成零节点图、计划审计对规划器产物无问题/未知后端名与不支持算子各自报错/严格执行拒绝非法计划而宽松执行仍能跑/边界计数不一致被审计/严格执行缺后端列表被拒、BF16 执行落在 5e-2/5e-3 档内且相对误差不小于同图 F16（证明低精度确实生效）、同一张图分别规划到 `cpu-ref`、`wasm` 与两者混排时输出逐位相同（跨后端一致性、`select` 的三操作数广播与不可广播拒绝、`silu → select → dim-sum` 在图上的跨后端一致且无边界搬运）、图文档往返后 `describe()` 与执行结果逐位一致、文档带标签且自描述输入形状、属性往返后生效、声明形状与算子语义矛盾被拒、未知算子与错格式标签被拒、元数不足与缺字段被拒、`Graph::node` 对输入槽 id 报错、模型包往返后 `forward` 逐位一致、权重按槽位绑定（权重占 0 号槽、数据占 1 号槽时乘积仍正确）、权重形状与槽位不符被拒、重复槽位与错格式标签被拒、数据输入个数不符被拒、`Sdpa` 在 IR 里与 eager 核逐位一致（输出取 query 的 `[B,T,D]`）、特征宽度不符与 rank 不符被拒、`cpu-ref`/`wasm`/混排三种计划下注意力输出逐位一致且落在值行的凸组合区间内、注意力图文档往返后仍逐位一致（算子名反解覆盖新算子）、`TopKIndex` 与 eager `topk` 的下标逐项一致（含取最小）、输出保持 `i32` 不被精度舍入改写、k 越界被拒、`cpu-ref`/`wasm` 两种计划下下标逐位相同且 dtype 不变、`Einsum` 的 spec 编解码往返（含标量输出 `ij,ij->`）、五种畸形 spec 在编码期被拒、图上的收缩与 `einsum`/`matmul` 逐位一致、批量与外积/单侧归约的形状推断、共享标签维不一致与输出命名不存在的标签被拒、收缩图文档往返后逐位一致、`einsum` 在只有 `wasm` 时无后端可用、混排计划下被切到 `cpu-ref` 且结果与纯 `cpu-ref` 逐位相同 、`attention_empty_batch_sprint66_wbtest.mbt`（空批注意力 2 项，0.1.215：图上的 `Sdpa` 以 `[0,T,D]` 执行、空形状经文档往返不变）、`transpose_negative_axis_sprint67_wbtest.mbt`（负轴转置 2 项，0.1.216：声明 `[2,3]` 的 `[-1,0]` 转置被 `ShapeMismatch` 拒绝（推断确实解析了负轴）、声明 `[3,2]` 的图执行结果等于 eager 且 `[-2,-1]` 经文档往返后仍能执行）、`numel_limit_sprint68_wbtest.mbt`（元素数上限 3 项，0.1.217：`add_node` 在声明处拒绝不可索引的形状、带该形状的文档加载失败、合法图照旧执行） |
| 基准 | `cmd/bench` | 7 项吞吐 + 延迟分位数 / 冷启动 / 图编译输出，5 项统计与测量函数单测（`metrics_wbtest.mbt`，0.1.223 起含 `plan_iterations` 的轮长决策），见 `docs/benchmarks.md` |
| 内存 | `sysinfo`、`cmd/memcheck` | 无单测（平台 API 直读，native-only）；作为 13.3 内存峰值的数据来源 |
| `examples` | `mlp.mbt`、`cnn.mbt`、`graph_wbtest.mbt`、`attention.mbt`、`resume.mbt`、`binary.mbt`、`export.mbt` | 19 项：训练损失下降、余弦退火端到端（首末学习率 + 收敛）、CNN 推理、784-128-10 + 交叉熵的 MNIST 形态收敛、卷积核梯度、MLP 的 IR 图与 eager 逐位一致、按计划执行跨后端边界后仍逐位一致、F16 图推理落在容差内、GRU 序列分类从 ≤65% 训练到 ≥90%（任务需整段序列才能判定）、步数与建模时不符被拒、二分类在可分的教师投影上从 ≤75% 训练到 ≥95% 且损失减半（断言真正下降而不只是数值一致）、更长的训练不会比更短的差、训练后的模型经模型包往返仍给出逐位相同的预测（布局跨 `[out,in]` / `[in,out]` 由导出端一次性对齐）、不同训练步数导出的是各自的权重 |

`moon check --deny-warn` 作为 CI 门禁；`moon test --target all` 在
native / wasm / wasm-gc / js 四个目标下均为 1436/1436 通过（0.1.393 实测），`--release` 复测通过。
