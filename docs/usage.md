# 使用指南

从零到可部署模型的最短路径。文中每个阶段都对应 `examples/quickstart.mbt` 里的同名步骤，
括号里的数字是 `examples/quickstart_wbtest.mbt` 断言的值，也是 `moon run cmd/main` 输出的
`[quickstart]` 段。文档与代码同一次提交更改，不会各自漂移。

版本：`0.1.472`。模块名 `walkzzz/torch`。

## 1. 安装与接入

```
moon add walkzzz/torch@0.1.472
```

包的划分与依赖方向是单向的：`core` → `tensor` → `ops` → `nn` / `optim` → `ir`。
`nn` 与 `optim` 互不依赖，`ir` 只依赖 `ops` 与 `tensor`，因此可以只用张量层而不引入
整个框架。在 `moon.pkg` 里按需引入：

```
import {
  "walkzzz/torch/core",
  "walkzzz/torch/tensor",
  "walkzzz/torch/ops",
  "walkzzz/torch/nn",
  "walkzzz/torch/optim",
  "walkzzz/torch/ir",
}
```

`mooncakes.io` 上还会发布每个包自动生成的 `.mbti` 接口文件，签名以它为准。

## 2. 张量

张量是「数据 + 形状 + dtype + device + requires_grad」。构造函数都是包级函数，
只有从既有数组构造是方法：

```
let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
let zeros = @tensor.zeros([3, 4])          // 全零
let noise = @tensor.randn([2, 3], seed=7)  // 标准正态，seed 固定后可复现
let x = @tensor.scalar(3.0, requires_grad=true)
let total = @ops.sum(a)                    // 标量张量，total.data[0] == 10
```

- `shape`、`data`、`dtype`、`device`、`requires_grad` 都是公开字段，直接读，不是方法。
- 用 `to_string()` 观察：`Tensor<f32>[2, 2] cpu data=[1, 2, 3, 4]`。
- 默认 dtype 是 `F32`，默认 device 是 `CPU`。dtype 在构造时给（`dtype=@core.F64`），
  `Tensor::to(device)` 只换设备、不改 dtype，需要换精度就重建一次。
- **dtype 是存贮位宽，不是内核位宽**：`data` 是 `Array[Double]`，算子在 f64 里算，写回时才按
  dtype 舍入一次。所以 `F32` 只决定「值怎么舍入」，既不省内存也不提速——要更快得靠内核优化（SIMD），
  不是把 dtype 改成 `f32`。判据与实测见 `docs/limits.md` §1 与 `ops/dtype_storage_width_sprint272_wbtest.mbt`。
- `strides` 目前是**声明的**连续布局，不是可变的物理视图：`transpose`/`reshape`
  会产出连续副本。对自动微分与推理没有影响，对「零拷贝视图」有影响的场景需要注意。

形状编辑有四个，都写在 `tensor/view.mbt`：

```
let x = @tensor.randn([2, 3], seed=7)
x.reshape([-1, 2]).shape        // [3, 2]，-1 只能出现一次，必须整除
x.unsqueeze(1).shape            // [2, 1, 3]，插在哪一维就写哪一维，可等于秩
@tensor.randn([1, 2, 1], seed=8).squeeze().shape   // [2]，去掉所有单位维
@tensor.cat([x, @tensor.randn([1, 3], seed=9)]).shape   // [3, 3]
```

- `reshape` 的 `-1` 推断有四条拒绝路径：出现两个 `-1`、剩余元素数除不尽、已知维为 0、
  元素总数与目标不符。四种都抛 `TorchError`，消息里带形状，例如
  `cannot reshape [2, 3] into [4]`。
- `unsqueeze` 的 `dim` 取 `0..=rank`；`squeeze` 没有参数，去掉**所有**大小为 1 的维，
  无单位维的张量原样返回（不会变成标量）。
- `cat` 只沿第 0 维拼，要求秩相同、且第 1 维之后逐维相同；不一致时抛
  `cat requires equal trailing dimensions`。只比秩是不够的：拷贝按整块缓冲区走，
  尾维不同会写出错位的行，而形状看上去完全合法。
- 这些视图都挂在自动微分图上：`reshape` 之后 `backward()`，梯度会原样回传到源张量。

## 3. 自动微分

前向过程中每个参与运算且 `requires_grad` 的张量都会记住反向闭包，`backward` 从输出
逆拓扑遍历，把梯度**累加**到 `.grad`（不是覆盖）：

```
let x = @tensor.scalar(3.0, requires_grad=true)
let y = @ops.mul(x, x)
y.backward()
match x.grad_tensor() {
  Some(g) => println(g.data[0].to_string())   // 6
  None => println("no grad")
}
```

- 同一张量被多次使用会正确累加（`x` 出现在两处，梯度是 `2x` 而不是 `x`）。
- 推理或只想看前向时，用 `@core.no_grad(() => { ... })` 关掉记录：闭包内产出的张量
  不再挂反向节点，也不会写梯度。
- `backward` 只能从需要梯度的张量调用，否则抛 `TorchError`；标量输出不是必需的，
  非标量输出调用 `backward` 时用全 1 作为上游梯度。

## 4. 层与优化器

```
let first = @nn.Linear::new(2, 2, seed=1)
let second = @nn.Linear::new(2, 1, seed=2)
let stack = @nn.Sequential::new([
  (first : &@nn.Module),
  (@nn.ReLU::new() : &@nn.Module),
  (second : &@nn.Module),
])
let opt = @optim.SGD::new(stack.params(), 0.1)
let loss = @ops.mse_loss(stack.apply(input), target)
opt.zero_grad()
loss.backward()
opt.step()
```

`moon run cmd/main` 的输出（一步 SGD，`lr=0.1`）：

```
one SGD step: loss 0.24483291804790497 -> 0.22196342051029205
```

要点：

- `Linear::new(in, out, bias~, seed~, init~)`。`nn.Linear` 的权重是 `[out, in]`，
  前向是 `x @ wᵀ + b`；`seed >= 0` 时初始化可复现，`seed = -1`（默认）用的是**固定流**
  而非熵源：同一个 seed 永远得到同一组数，两次 `seed = -1` 的调用彼此也相同。要真正换一
  组初始化，必须显式给不同的非负 seed。
- `seed` 的派生只在 `1e8` 以内互不相同：`tensor/create.mbt` 用 `seed % 100000000` 造种子
  字节，所以 `seed` 与 `seed + 100000000` 产生同一条随机流（`seed=1` 与 `seed=100000001`
  的 `randn` 逐元素相等）。用 run 序号当 seed 时，不要把编号跨度取到 `1e8` 以上。
- 训练循环永远是四行：前向、`zero_grad`、`backward`、`step`。`zero_grad` 必须在
  `backward` 之前——梯度是累加的，漏掉就会跨步累加。
- 优化器：`SGD`（momentum / weight_decay / nesterov）、`Adam`、`AdamW`、`RMSprop`、`Adagrad`；
  学习率调度 `StepLR` / `ExponentialLR` / `CosineAnnealingLR` / `LinearWarmup` /
  `WarmupCosineLR` 是纯对象，每步手动推进：`opt.set_learning_rate(sched.lr(step))`。
  `RMSprop` 的速率是**步长**而非梯度乘子（首步约为 `lr/√(1-alpha)`），因此量级取 1e-2 一类，`alpha~` 默认 0.99、`momentum~` 默认 0。\n  `WarmupCosineLR::new(base, warmup~, t_max~, min_lr~)` 在 `warmup` 个 epoch 内从
  `base/warmup` 线性升到 `base`，之后余弦退到 `min_lr`，接缝处连续。
- 梯度裁剪：`clip_grad_norm`（全局）、`clip_grad_norm_per_param`、`clip_grad_value`。
- 训练/推理切换：`set_training(false)`，影响 `Dropout` 与 `BatchNorm2d` 的统计更新。`BatchNorm1d` 是同一状态的另一个入口（`train(false)` / `is_training()`），接受 `[N, C]` 与 `[N, C, L]`，内部按 `[N, C, 1, L]` 走同一套 2-D 核，因此统计量与 `BatchNorm2d` 逐位一致。
- `Dropout`：`p` 取 `[0, 1)`，`p=1` 被拒绝而不是让 `1/(1-p)` 除出无穷；训练模式把
  存活单元乘以 `1/(1-p)`，推理模式与 `p=0` 都**原样返回同一个张量**（不复制、不消耗随机
  数）。每层持有**自己的**随机流并在每次前向推进，所以连续两次前向的 mask 不同，同一模型里
  两个 `Dropout` 层也互不相同（0.1.349 之前两者都从 `chacha8()` 的固定起点出发，遮罩逐位
  相同，等于把两层 dropout 退化成一层的两倍）。`Dropout::new(p, seed=…)` 与 `Linear::new`
  同约定：`seed >= 0` 复现同一串 mask，默认 `-1` 每实例派生一条新流；随机流不写进检查点，
  续训时该层从自己的起点重新抽取。
- 参数保存：`save_parameters` / `load_parameters`（`mtorch-checkpoint/1`）；
  优化器状态 `state_json` / `load_state_json`（`mtorch-optimizer/1`），用于断点续训。
- 推理用的 f32 权重层：`@nn.F32Linear::new(weight, bias~)` 或 `@nn.F32Linear::from_linear(trained)`
  （0.1.472 起）。权重按 4 字节/元素存贮、**不在** `parameters()` 里，前向走
  `@ops.linear_transposed_f32`（累加也在 f32，`in = 768` 时与 f64 路径相对差 ~1e-6）。
  语义与形状规则和 `Linear` 完全一致（`[B, T, C] -> [B, T, out]`），所以替换只是换构造那一行：

  ```
  let infer = @nn.F32Linear::from_linear(trained_linear)
  let y = infer.apply(x)          // 与 trained_linear.apply(x) 同形状，差在 f32 舍入
  ```

  两个边界：① 权重是常量，改 `trained_linear` 的权重不会反映到 `infer`（两层存贮宽度不同，
  刻意不共享）；② `x.requires_grad` 且梯度启用时直接报
  `linear_transposed_f32 needs a detached input`，不静默断链——这一层是推理专用。

## 5. 图：显式表达同一计算

`ir` 把前向写成可检查、可序列化、可跨后端规划的数据结构。节点按拓扑序添加，
参数作为**图的输入**而不是常量，因此每步训练后不需要重建图：

```
let g = @ir.Graph::new(5)                  // 5 个输入槽
let first = g.add_node(@ir.Linear, [0, 1, 2], [2, 2])
let act = g.add_node(@ir.Relu, [first], [2, 2])
let out = g.add_node(@ir.Linear, [act, 3, 4], [2, 1])
ignore(g.set_outputs([out]))
let cpu : &@ir.Backend = @ir.CpuRefBackend::new()
let plan = @ir.plan(g, [cpu])              // 规划：哪些段用哪个后端
let run = @ir.execute_with_plan(g, [x, w1, b1, w2, b2], plan)
```

- `Graph::verify` 会按 `infer_shape` 逐节点校验声明形状，不一致即拒绝。
- `plan` 按后端能力切段；`WasmBackend.supports_op` 是白名单，不在其中的算子会落到
  `cpu-ref`，段边界自动搬运。混排结果与纯 `cpu-ref` **逐位相同**。
- `ir` 的 `Linear` 权重是 `[in, out]`（`matmul(x, w) + b`），与 `nn.Linear` 的
  `[out, in]` 相反，跨过去时用 `weight().transpose(0, 1)` 对齐一次。
- 图文档格式是 `mtorch-graph/2`（写端固定 `/2`，读端兼容 `/1`）：`to_json_string()` 与 `graph_from_json_string()` 往返，
  读端用文档自带的 `inputs` 重跑 `verify`，未知算子、未知 tag、缺字段、元数不足都会拒绝。

## 6. 导出与部署

图只有结构，`Model` 才是发出去的产物：结构 + 按槽绑定的权重，一个 `mtorch-model/1` 文档。

```
let model = @ir.Model::new(graph, input_shapes=shapes,
  weight_slots=[1, 2, 3, 4], weights=[w1, b1, w2, b2])
let text = model.to_json_string()          // 890 字节（quickstart 的两层小网络）
let served = @ir.model_from_json_string(text)
let y = served.forward([input])[0]         // 只传数据输入，权重从包里来
```

装载时逐槽检查：槽号在图范围内、不重复、每个权重形状与槽位输入形状一致，最后再
`graph.verify`。权重用 `Tensor::to_json` 内嵌，继承校验和，手改数值会在反序列化时被拒。

`examples/export.mbt` 是完整的闭环：Adam 训练 → 导出 → 重载 → 预测与训练时模块
**逐位相同**（最大绝对差 0）。布局差异只在这一个位置处理，模块对象此后不再参与。

## 7. 参数初始化

`Linear` 与 `Conv2d` 接受 `init~`，默认是 PyTorch 同款 `U(-1/√fan_in, 1/√fan_in)`：

```
let l1 = @nn.Linear::new(512, 512, seed=1)                          // Default
let l2 = @nn.Linear::new(512, 512, seed=1, init=@nn.Init::xavier_uniform())
let l3 = @nn.Linear::new(512, 512, seed=1, init=@nn.Init::kaiming_normal())
let l4 = @nn.Linear::new(512, 512, seed=1, init=@nn.Init::normal(mean=0.0, std=0.02))
```

| 变体 | 标准差 | 均匀半宽 |
| --- | --- | --- |
| `Default` | `1/√(3·fan_in)` | `1/√fan_in` |
| `XavierUniform` / `XavierNormal` | `√(2/(fan_in+fan_out))` | `√(6/(fan_in+fan_out))` |
| `KaimingUniform(g)` / `KaimingNormal(g)` | `g·√(2/fan_in)` | `g·√(6/fan_in)` |
| `Normal(μ, σ)` | `σ` | — |
| `Zeros` | 0 | — |

`Init::fans(shape)` 给出 `(fan_in, fan_out)`；带 `groups` 的卷积需要真实扇入时，
用 `Init::tensor(shape, fan_in=..., fan_out=...)` 自己传。

## 8. 断点续训

参数检查点与优化器状态是两个文档，各有各的用途；但续训需要两者加「第几步」一起。
`train` 把它们打成一个 `mtorch-training/1` 文档：

```
let payload = @train.save((model : &@nn.Module), (opt : &@optim.OptimizerState),
                          step=1200, epoch=12, lr=opt.learning_rate())
// 之后（可能是另一个进程）
let peeked = @train.peek(payload)         // 不需要构建模型就能看第几步、速率多少
println("resume at step \{peeked.step()} lr=\{peeked.lr()}")
let state = @train.load((fresh : &@nn.Module), (fresh_opt : &@optim.OptimizerState), payload)
```

- `load` 就地写参数，所以先构造优化器、再 `load` 也可以；顺序是先校验张量个数与**每个
  张量的形状**、再写参数、最后恢复优化器状态。任何一项不符都在第一次写入之前退出，
  不会留下「只覆盖了一半」的模型。
- 优化器种类不符由内层状态校验报出（`optimizer state is adam but this optimizer is sgd`）。
- 速率随文档走。用调度器续训时，用 `peeked.epoch()` 继续驱动 `sched.lr(epoch)`，
  而不是从 0 重新数——否则学习率会跳回预热起点。
- 只要参数不带优化器状态，直接用 `nn.save_parameters`；只要优化器状态，
  用 `opt.state_json()`。`train` 只是两者的组合。

## 8.5 损失函数

三个损失都是包级函数，前向与反向成对给出：

```
let logits = @tensor.randn([4, 3], seed=11, requires_grad=true)
let labels = @tensor.Tensor::from_data([0.0, 2.0, 1.0, 0.0], [4])
@ops.cross_entropy(logits, labels).data[0]        // [N, C] logits + [N] 类别

let log_probs = @tensor.Tensor::from_data([-0.6931, -0.6931], [1, 2])
@ops.nll_loss(log_probs, @tensor.Tensor::from_data([1.0], [1])).data[0]   // 0.6931...
```

- `cross_entropy` 在行内先减最大值再取指数，`[1000, 0]` 这种行不会溢出；梯度是
  `(softmax - onehot) / N`。
- `nll_loss` 吃的是**对数概率**，梯度只在目标类上非零（`-1/N`），其余位置恰为 0。
  它不检查输入是否真的是对数概率，`nll_loss(softmax(x), ...)` 不会报错但数值无意义。
- 五个损失（`cross_entropy` / `nll_loss` / `bce_loss` / `bce_with_logits_loss` /
  `mse_loss`）默认取平均，`reduction=` 可以改：

```
let per = @ops.cross_entropy(logits, labels, reduction="none")   // [4]，逐样本
let weighted = @ops.mul(per, @tensor.Tensor::from_data([1.0, 0.5, 2.0, 1.0], [4]))
@ops.sum(weighted).backward()       // 每行按自己的权重缩放，不是整批乘同一个数

@ops.cross_entropy(logits, labels, reduction="sum").data[0]      // 不除，用于按 token 数自己归一
```

  `"none"` 下实现给出的是**未归约值**：`ignore_index` 的位置是 `0.0`（不是 `NaN`，也不会
  污染整批）；反向对每一项用**它自己的**上游值缩放——这正是按样本加权的意义，只取
  `g[0]` 的梯度会让第一项之后全错。拼错的取值抛 `InvalidArgument`，不会静默按 `mean` 算。

## 8.6 随机种子

```
@tensor.manual_seed(1234)
let a = @tensor.rand([4])          // 全局流第一次抽样
let b = @tensor.rand([4])          // 第二次：与 a 不同，但重放 1234 会按同样顺序再来
@tensor.manual_seed(1234)
assert_eq(@tensor.rand([4]).data, a.data)

let (base, offset) = @tensor.seed_state()      // (1234, 2)
@tensor.set_seed_state(base, offset)            // 续训时把"流的位置"一起恢复
```

- `manual_seed` 之后，未显式传 `seed` 的 `rand` / `randn` / `uniform` 都从**同一个**全局流
  取数并前进一格，所以调用顺序会影响结果（与 PyTorch 一致）。要互不相关的流就显式传
  `seed=`，它不受全局位置影响。
- `seed_state` 一定要连 `offset` 一起存：只恢复种子、位置归零，会把已经消费过的批次
  再抽一遍——每个 epoch 都是同一批数据，loss 曲线正常下降，模型在过拟合它。
- 不调 `manual_seed` 时，`seed=-1` 走的是一条**固定流**（`chacha8()` 不带 key 的结果）：
  两次调用、两个进程都一样。这是从 0.1.x 起就有的行为，不是"随机"；`clear_seed()` 退回这条。

## 8.7 选择、排序与切分

```
let scores = @tensor.randn([4, 3], seed=3, requires_grad=true)
let mask = @ops.equal_mask(scores, @tensor.zeros([4, 3]))    // F32 的 1.0 / 0.0
@ops.where_(mask, scores, @ops.full_like(scores, fill_value=-1.0))  // 逐元素

let sorted = @ops.sort(scores, dim=1, descending=true)       // .values / .indices
let order = @ops.argsort(scores, dim=1)                      // I32 下标

let picked = @ops.masked_select(scores, mask)                // 1-D，只含被选中的元素
let pieces = @ops.chunk(scores, 3, dim=0)                     // 2+1+1，不丢尾巴
let cols = @ops.split(scores, [1, 2], dim=1)                  // 尺寸之和必须等于该轴
@ops.zeros_like(scores)                                       // 同 shape/dtype/device，无历史
```

- `where_` 的尾部下划线是因为 `where` 是保留字。掩码可以是 `BOOL`（`a > b` 的结果）或与
  数据同 dtype；`I32` 掩码配 `F32` 数据会被拒绝。
- `sort` / `argsort` 是稳定排序，`NaN` 当作最大值；`sort` 的 `values` 可导，反向落在
  **记录下来的位置**上，所以 `values` 之后被改写也不会让梯度跟着漂。
- `chunk` 的宽度上取整：`chunk(5, 2)` 得到 `3 + 2`，`chunk(5, 3)` 得到 `2 + 2 + 1`。
  空轴返回请求数量的空片，不返回零个。
- `chunk` / `split` / `narrow` 都是**拷贝**：往片里写不会改变原张量，原张量之后的原地写
  也不会让片变旧。

## 8.8 平铺、拉伸与按轴取 top-k

```
let mask = @ops.equal_mask(scores, @ops.zeros([1, 3]))        // [1, 3]
let two_batch = @ops.repeat(mask, [2, 1])                     // [2, 3]，平铺

let row = @tensor.ones([1, 3], requires_grad=true)
let wide = @ops.expand(row, [4, 3])                            // [4, 3]，拉伸
wide.sum().backward()                                          // row.grad == [4, 4, 4]

let best = @ops.topk(scores, 2, dim=0)                         // 每列最大的两个
best.values                                                    // 可导
best.indices                                                   // I32，不可导
```

- **`repeat` 是平铺**：每个源元素被读 `repeats[k]` 次，反向**累加**每一份的梯度。
  计数右对齐；`repeat([3]), [2, 3]` 得到 `[2, 3]` 而不是错误地"只复制一遍"。
- **`expand` 是拉伸**：只把长度 1 的轴变宽，`2 → 3` 会被拒绝；反向把整条轴求和回那一
  个元素。写 `-1` 表示"这个轴保持原样"。
- 两者都不是"复制一份新数据就断开图"：`values` 保留梯度历史，写进缓冲区不会改原张量。
- **`topk` 现在吃 `dim`**，`largest=false` 取最小的 k 个；`k` 必须落在 `[1, size]`，
  `k = size + 1` 会被拒绝（多要一个不存在元素）。
- `topk` 的结果与 `sort(...).values` 的前 k 个逐位一致：两者共用同一套稳定次序与 `NaN`
  判据，`NaN` 当作最大值。

## 8.9 Decoder 层：RMSNorm、RoPE 与带掩码的注意力

```moonbit
// RMSNorm：与 LayerNorm 只差「减不减均值」，常值行归一化到 1 而不是 0。
let norm = @nn.RMSNorm::new(64)
let h = norm.apply(x)                       // x 的最后一维必须是 64

// RoPE：任意前导轴，位置从 offset 开始（KV 缓存续写就靠它）。
let rotated = @nn.apply_rope(q, offset=cache_len)

// 注意力：B 随便给，mask 与 causal 可以同时用。
let ctx = mha.apply(h, causal=true)
let padded = mha.apply(h, mask=Some(pad_mask))   // BOOL: 1 = 保留，0 = 屏蔽
```

归一化本身也能单独调（`RMSNorm` 内部就是它，编排自建层时不必再拼六个算子）：

```moonbit
let y = @ops.rms_norm(x, weight, eps=1.0e-6)   // x / sqrt(mean(x²) + eps) * weight
```

- 走哪条路只看**要不要图**：入参 `requires_grad`（且在 `no_grad` 之外）走六步组合，
  反向照旧由自动微分传播；否则一趟扫描，结果与组合式**逐位相同**（测试用 `atol = 0`）。
- 三条入口守卫与走哪条路无关：输入必须是浮点、权重与输入同 `dtype`、权重形状是 `[d]`
  或 `[1, d]`（`[d, 1]` 会被拒——它 `numel` 也对，但广播语义是另一层的意思）。

三件里有两点容易写错，单测已经钉住：

- `RoPE` 是**成对**旋转（slot `j` 与 `j + dim/2` 共用角度）。写成「前后半各转一次」
  仍然保持每个向量的范数，看起来完全正常，只有 `dot(rope(q,m), rope(k,n))` 不再只依赖
  `m - n` 时才会暴露——所以自查请用相对位置，不要用范数。
- `RMSNorm` 不服从「归一化后均值为 0」。用随机输入对拍时，一个「先减均值再除 RMS」的
  错实现也能给出接近的数字；常值行是唯一一眼看穿的输入。

## 8.10 增量解码：KVCache

```moonbit
let cache = @nn.KVCache::new(heads, head_dim)
let first = mha.apply_cached(prompt_tokens, cache)      // prefill，T 可以 > 1
let next  = mha.apply_cached(one_token, cache)          // 解码，T = 1
cache.len()                                             // 已缓存的位置数
```

判据只有一条，也只需要一条：**逐 token 走缓存必须等于整段一次性 `causal=true` 前向**。
自查时请按这条比，不要比「形状对不对」——对齐差一格、漏一次 `append`、每步 `reset`，
三种错法的形状全都合法，答案都是可读的数。

两个容易踩的点：

- 掩码是 `[past + T]`（覆盖整条 key 轴），不是 `[T]`。prefill 的左侧 padding 必须在
  后续每一步仍然被屏蔽。
- `apply_rope` 的位置参数用 `cache.len()`，它就是下一个 token 的绝对位置；已经转过的
  前缀不要再转一遍。

## 8.11 分组查询注意力（GQA）

```moonbit
// heads 个 query 头共用 kv_heads 组 key/value；Llama-2 70B 之后的主流权重
// 都是这种形状（70B 是 64/8，Llama-3 8B 是 32/8）
let mha = @nn.MultiheadAttention::new_grouped(4096, 32, 8, seed=7)
let out = mha.apply(x, causal=true)          // 与 32/32 的层同一套掩码规则

let cache = @nn.KVCache::new(8, 128)         // 注意：kv_heads × head_dim
let step  = mha.apply_cached(one_token, cache)
```

三条自查判据，按顺序比：

- **`kv_heads == heads` 时必须与 `new` 逐位相同**。展开路径一旦在 `group = 1` 上走偏，
  每一个既有模型都会被静默改动一次；这条比对的成本是一次前向，收益是「没动」。
- **映射是连续的，不是平铺的**。`heads = 4, kv_heads = 2` 时 query 头 `{0,1}` 读 key 头
  `0`、`{2,3}` 读 `1`（PyTorch `enable_gqa` / `repeat_interleave` 的语义）。平铺成
  `{0,2}` 与 `{1,3}` 的形状、参数量、可读性全都一样，只有逐头对拍分得开。
- **缓存存未展开的 kv**。`KVCache::new` 要按 `kv_heads` 建，不是 `heads`——
  「GQA 省内存」省的就是这些行，展开之后再存等于没省。用 `heads` 建缓存会被
  `apply_cached` 以 `for a cache of ...` 拒掉。

`expand_kv_heads` 用「把 head 轴拆成 `(kv_heads, 1)`、重复那个 1、再合并」的写法，因为
`@ops.repeat` 对给定轴是**平铺**（`[k0,k1]` 重复两次得 `[k0,k1,k0,k1]`），直接对 head 轴
重复得到的是平铺布局，正是上面第二条要排除的那个错法。

直接调用 `@ops.scaled_dot_product_attention_4d(q, k, v, causal=true)` 也接受同样的 GQA
形状（`q=[B,H,T,Dh]`、`k/v=[B,H_kv,S,Dh]`、`H % H_kv == 0`）：第 `qh` 个 query 头读第
`qh / (H / H_kv)` 个 KV 头，与上面的连续分组一致；`H_kv == H` 时数值与旧入口逐位相同，
`H % H_kv != 0` 抛 `ShapeMismatch`。

## 8.12 采样：温度 / top-k / top-p

```moonbit
let logits = model.forward(tokens)            // [B, V]
let next   = @nn.sample_ids(logits, temperature=0.8, top_p=0.9, seed=7)
let greedy = @nn.sample_greedy(logits)       // 每行 argmax，并列取最先出现的
```

三个函数各自能单独用，也可以组合：`top_k_mask(logits, k)` 与
`top_p_mask(logits, p)` 返回**同一个形状**的 logits，被排除的位置是 `-inf`；
`sample_ids` 内部按 `temperature → top_k → top_p → 抽样` 的顺序把它们串起来。

为什么是 `-inf` 而不是一个很大的负数：有限哨兵会被一个合法的大 logit 反超，
那时被屏蔽的 token 就真被抽到了；`-inf` 加任何有限噪声还是 `-inf`，所以「不被选中」
不需要额外分支。

抽样用 **Gumbel-max**（`argmax(logits/T + g)`，`g = -log(-log(u))`）：它与
「softmax 之后按累积概率抽一次」分布等价，但只需要逐元素运算——本库没有 `cumsum`，
按 `[B, 32k]` 拼前缀和是 O(V²)。

四个自查判据：

- **掩码是确定的，单独比数值**。`top_k_mask(logits, 2)` 之后被排除的位置必须正好是
  `-inf`，且并列值按 `>=` 第 k 大保留（一行可能留下多于 k 个）。掩码错的时候抽样
  看起来照样「随机且合理」。
- **`top_p` 至少留一个 token**。`p` 极小退化成「只留 argmax」，不是「全屏蔽」。
- **`top_k = 1` 与 `temperature → 0` 都必须收敛到 argmax**。这是抽样唯一的确定性判据。
- **测试里请用显式 `seed`，不要用 `manual_seed`**。`manual_seed` 改的是进程级流，
  `seed_state()` 分不出「没种过」与「种了 0」，恢复不到原样；显式 `seed` 的路径不碰
  那个槽，用例之间因此互不影响（`nn/g12_sampling_sprint252_wbtest.mbt` 的文件头记了
  这条实测）。

## 8.13 行散射与因果掩码：MoE 与 decoder

```moonbit
// MoE 的真稀疏：按专家 gather 本专家的 token -> 算 FFN -> 散射加回
let rows  = @ops.take_rows(hidden, token_index)      // [n_tokens_of_expert, D]
let out   = expert.forward(rows)                     // 同一批行过 FFN
let acc   = @ops.index_add(zeros_like(hidden), 0, token_index, out)

// decoder 的掩码：T != S 也行
let keep  = @ops.causal_mask(t_len, s_len, offset=s_len - t_len)   // BOOL
let score = @ops.select(keep, scores, neg_inf_like)
```

`index_add(t, dim, index, src)` 把 `src` 的第 `k` 块沿 `dim` 加到 `t` 的第
`index[k]` 行。三条约定：

- `src.shape` 只在 `dim` 上可与 `t` 不同，其余轴必须相等，`index` 的长度等于
  `src.shape[dim]`（块数由 `src` 决定，`index` 决定它们去哪）；
- **允许重复下标**，重复的块按出现顺序逐一累加——这正是 MoE 的常态（一个专家收
  多个 token），也是唯一能把「累加」与「赋值」分开的形状；
- 负下标按 Python 习惯解析（`-1` 是最后一行），越界在解析之后判。

它**不是** `scatter_add` 的同义词：后者是逐元素末轴下标、要求同形状，
`scatter_add([2,3], idx=[0,1], src=[2,3])` 会报 `needs 6 indices, got 2`。按行搬
用 `index_add`，按格搬用 `scatter_add`。

`tril_mask(t, diagonal=0)` 与 `causal_mask(t_len, s_len, offset=0)` 返回 **`BOOL`**
掩码，而不是「把下三角置零的张量」：本仓的掩码消费方（`select` / `where_` /
`masked_fill` / `sdpa_4d`）一律吃布尔，直接给布尔省掉一次转换和一次乘法。注意
`masked_fill` 填的是**掩码为真**的位置——要「遮蔽不可见处」，用 `select`（保留为真
处）或把掩码取反，别把两者混着用。

`causal_mask` 与 `tril_mask` 的分工：手上有张 `[T, S]` 张量、只要它的三角形时用
`tril_mask`；从零造、而且 `T != S` 时用 `causal_mask`（增量解码的
`offset = S - T` 就是「整段 key 都在左侧」）。方阵下两者逐格相同，测试里就是这么
对拍的。

自查判据：

- **重复下标要能看出是累加**：`index_add(zeros(3), 0, [0,0,2], [1,2,4])` 的第 0 行
  必须是 `3.0`；写 `1.0` 的实现能通过所有单下标用例。
- **反向两条腿分开断言**：`d_t` 是上来的梯度原样（每个目标行一次），`d_src[k]` 是
  目标行的梯度。只查其中一条，另一条丢了也不会红。
- **跨轴**：`dim = 1` 在 `[2,3,2]` 上搬中间轴；硬编码末轴的实现在这里红。
- **掩码要逐格比**：`causal_mask(1, 3, offset=2)` 三格全 1；`causal_mask(1, 3)` 只
  第 0 格是 1。掩码错时形状永远合法。

## 8.14 批维矩阵乘：`x @ W` 不用自己循环

```moonbit
let out = @ops.matmul(x, w)          // [B, T, D] @ [D, H] -> [B, T, H]
let y   = @ops.linear(x, w, Some(b)) // 同上 + bias [H]
```

末两轴是收缩，左边全部是**批**。三条约定：

- 右边 rank-2 时是「一张矩阵被每一批复用」，也就是 `x @ W` 的形状；`nn.Linear` 与每个
  投影都长这样；
- 批维按**积**比对（`[2,3,M,K]` 与 `[6,K,N]` 对得上），不一致报
  `matmul batch dimensions differ: 2 vs 3`；
- 反向逐批算：批内的 `dA`/`dB` 各归各批，**rank-2 的 `W` 的 `dW` 是各批之和**——只留最后
  一批也能通过所有前向断言，那是这一族里最贵的错法。

`Tensor::from_data_unchecked` 是 `from_data` 去掉长度校验的版本：同样的拷贝与 `dtype` 截断，
签名不带 `raise`。**调用方保证 `data.length() == numel(shape)`**；不满足时不修补，后续读取按
数组越界 panic 处理——这是「签名干净」换来的，不是把校验藏起来。构造常数表、读刚切好的权重
用它；形状来自外部输入时仍用 `from_data`。

自查判据：

- **逐批对拍**：批量的结果必须逐元素等于「对该批单独做 2-D `matmul`」。只比形状的话，
  批之间串用步长也照样"过"。
- **第 2 批用第 2 批的数据**：断言末尾批的一个具体数值，能抓住「复用第 0 批 `a` 块」。
- **广播的梯度求和**：用闭式值（`dW[k][j] = Σ_{b,i} A[b][i][k]`）断言，不要只查非空。

## 8.15 IR 词汇表：`exp` / `log` / `abs` / `sqrt` / `masked_fill` / `repeat`

```moonbit
let g = @ir.Graph::new(1)                     // 一个图输入
let r = g.add_node(@ir.OpKind::Repeat, [0], [4, 2], attrs=[2.0, 1.0])  // 平铺
let m = g.add_node(@ir.OpKind::MaskedFill, [r, 0], [4, 2], attrs=[0.0]) // 掩码为真处填 0
```

`OpKind` 从 40 个变成 46 个，`ops` 里有内核的解码器算子开始能在图里写出来：

| 算子 | 操作数 | 属性 | 说明 |
|---|---|---|---|
| `Exp` / `Log` / `Abs` / `Sqrt` | 1 | — | 逐元素，形状同输入；`log` / `sqrt` 的负数域沿用内核的 `NaN` / `inf` |
| `MaskedFill` | 2（数据、掩码） | 0：填充值 | 掩码为**真**处填值；输出形状是两个操作数的广播形状 |
| `Repeat` | 1 | 右对齐的计数列表 | **平铺**（`[a,b]` × `[2,1]` 得 `[a,b,a,b]`），不是交错 |

三条约定：

- **属性是浮点，序数在读取处转整数**。`Repeat` 的计数为负时报
  `repeat count -1 is negative`；计数短于输入秩报
  `repeat needs at least 2 counts, got 1`（少于秩等于说「最左几轴不复制」，那是 `reshape`）。
- **乘出来的轴长先在 `Int64` 里算再比上限**：`[65536, 65536]` 类的计数在 `Int32` 连乘会回绕
  成正数，超限就被读成合法轴长。
- **wasm 声明数跟着走**：46 个里声明 39 个，排除的仍是原来那 7 个（六个新算子都是逐元素或
  搬运，不需要新 kernel）。

自查判据：

- **与 eager 逐位比**，不要只比形状：把 `Log` 接成 `exp` 的图形状完全正确。
- **`repeat` 断言一个具体位置**（`tiled.data[4]` 是第 0 行的复制，不是第 2 行），平铺与交错
  在形状上不可区分。
- **掩码类断言填充处**：值型断言若只查「非零」，填充 0 的实现会通过。

## 8.16 参数键与二进制状态：`state_dict` / `save_state`

`Linear` 自己只知道 `weight` 和 `bias`。两个 `Linear` 叠进 `Sequential` 之后，「第几个」只有**容器**知道，
所以键是**路径**：每一层给出自己的名字，容器在前面加一段。`Module::parameter_names` 因此是 trait 方法——
一个从外面看平坦的参数数组，分不清两层同名的 `weight`。

```moonbit
let model = @nn.Sequential::new([
  @nn.Linear::new(3, 2, seed=1),
  @nn.ReLU::new(),
  @nn.Linear::new(2, 1, seed=2),
])
let keys = @nn.named_parameters((model : &Module)).map(e => e.0)
// ["0.weight", "0.bias", "2.weight", "2.bias"]

let payload = @nn.save_state((model : &Module))        // Bytes
ignore(@nn.load_state((model : &Module), payload))     // 4
```

按名字找槽位，所以载荷顺序不影响装载：插入一个无关的层之后，其余层仍装回自己的槽位。缺名、多名、重名、
形状不符各报一句，并且都在写任何参数之前判完——参数是活张量，半途失败会留下没人要的状态。

单个张量也有同一套字节口径：

```moonbit
let bytes = t.to_bytes()                 // "MTORCHTB" + dtype/device/shape/name + f64 数据
let back = @tensor.Tensor::from_bytes(bytes)  // NaN 与 -0.0 按位保留
```

两条边界值得先读：这些 API 交付的是 `Bytes`，本仓没有文件 IO，落盘归调用方；`save_state` 存的是
`parameters()`，`BatchNorm` 的 `running_mean` / `running_var`（不是可训练参数）不在其中。

## 9. 常见错误

| 现象 | 原因 |
| --- | --- |
| `ShapeMismatch: Linear expects last dim N` | 输入最后一维不是 `in_features` |
| `ShapeMismatch: ...` 出现在 `Graph::verify` | 声明的节点输出形状与推导结果不一致 |
| `BackendUnsupported` | 该算子不在所选后端的白名单内，且没有可回落的 `cpu-ref` 段 |
| `backward() called on a tensor that does not require grad` | 上游张量没开 `requires_grad`，或在 `no_grad` 内构造 |
| 损失不下降 | 先查 `zero_grad` 的位置，再查 `lr`；梯度累加会让第一步的更新量翻倍 |
| 参数形状对不上 `weight_slots` | `nn` 与 `ir` 的 `Linear` 权重布局相反，需要转置一次 |

## 10. 复核自己写的算子

手写一个算子的反向之后，用中心差分复核，不要只跟自己的公式对：

```
let x = @tensor.Tensor::from_data([0.5, -1.2, 2.0], [3], requires_grad=true)
let r = @gradcheck.check(x => @ops.sum(@ops.silu(x)), x)
println("\{r.checked} entries, max_abs=\{r.max_abs_error}, ok=\{r.ok}")
```

- `check(f, x)`：`x` 必须 `requires_grad=true`，`f` 必须返回单元素张量——多元素输出
  没有唯一的上游梯度。
- `assert_ok(f, x)`：不通过直接抛 `InvalidArgument`，适合放进测试。
- `numerical_grad(f, x)`：只做数值一侧，需要自己比对。
- `self_check()`：对本仓库内 tanh/sigmoid/silu/mul/mse 出一组报告，可用来确认当前目标的
  f32 舍入没有让某个导数漂移。

## 11. 本地复现 CI

```
moon fmt --check
moon check --deny-warn --target all
moon info && git diff --exit-code -- '*.mbti'
moon test --target all
moon test --target all --release
moon coverage clean
moon test --enable-coverage --target native
moon coverage report -f summary > coverage-summary.txt
node scripts/check_coverage.mjs coverage-summary.txt --min=60
node scripts/check_release_ready.mjs
```

## 12. 训练驱动（分类与回归）

手写 epoch 循环是最容易写错的一步：零梯度、按批平均、每个批走一步，三件事漏一件就会得到
一条「在降但不对」的曲线。`train` 包把这些固定下来，按用途分成两组——分类看交叉熵与准确率，
回归看均方误差与 `r2`，区别只在监督量，不在循环形状。

分类：

| 函数 | 何时用 | 返回 |
| --- | --- | --- |
| `fit` | 定时长跑完，只想要曲线 | `History`（`loss` + `metric` 两列） |
| `fit_early` | 训练损失不再改善就停 | `EarlyFitReport`（实际轮数、最优轮，默认回滚到最优） |
| `fit_validated` | 按行号划训练/验证，判停读验证损失 | `ValidatedFitReport`（两侧曲线 + 两侧准确率） |
| `fit_plateau` | 损失停涨就降学习率 | `PlateauFitReport`（逐轮速率、降速次数） |
| `sweep_rate` | 用几个学习率各试跑一次再选 | `RateSweep`（胜者与 `to_csv`） |
| `evaluate` | 训练之外量一遍，不建图不改模式 | `EvalReport`（加权损失 + 行准确率） |

```
let model : &@nn.Module = @nn.Sequential::new([
  @nn.Linear::new(2, 16, seed=1), @nn.ReLU::new(), @nn.Linear::new(16, 2, seed=2),
])
let opt : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.5)
let history = @train.fit(model, opt, inputs, labels, epochs=40, batch_size=8, seed=1)
let early = @train.fit_early(model, opt, inputs, labels, epochs=100, patience=3)
let val = @train.fit_validated(model, opt, inputs, labels, epochs=100, every=4)
```

`seed` 只决定**批序**（第 `i` 个 epoch 用 `seed + i` 打乱），不进模型：模型里的随机层各自持有
自己的流。所以「`fit(seed=…)` 两次跑出同一组权重」只在**模型内所有随机层也带了种子**时成立
——`Dropout::new(p)` 每次实例化派生一条新流，两次运行会分叉；要重放就写
`Dropout::new(p, seed=…)`（与 `Linear::new` 同约定）。两半都有用例
（`train/dropout_repro_sprint194_wbtest.mbt`）：不带种子必分叉，带种子逐位重放。

分类的判据是「对了几成」，十类问题里这个数会把错得离谱与错得接近记成一样；三件补充：

```
let top5 = @train.top_k_accuracy_of_logits(logits, labels, k=5)   // 正确答案在前 5 之内
let table = @train.confusion_matrix(model, inputs, labels, batch_size=8)
println("recall 0=\{table.recall(0)} recall 1=\{table.recall(1)} macroF1=\{table.macro_f1()}")
```

回归的目标是实数（可以是 `[N, out]`），没有类号可 argmax，因此换一组驱动：

| 函数 | 何时用 | 返回 |
| --- | --- | --- |
| `fit_regression` | 定时长跑完 | `History`（每轮 MSE，`metric` 列留空） |
| `fit_regression_validated` | 盯验证 MSE，判停与留最优都读它 | `RegressionValidatedReport`（两条曲线 + `r2`） |
| `evaluate_regression` | 量一遍：`mse`/`rmse`/`mae`/`r2` | `RegressionEval` |
| `train_epoch_mse` | 只要一个 epoch 的循环 | `RegressionEpoch` |
| `train_epoch_mse_accum` / `fit_regression_accum` | 同上，但逻辑批要切几次前向 | `RegressionAccumEpoch`（多一个 `slices`）/ `History` |

```
let reg : &@nn.Module = @nn.Linear::new(2, 2, seed=3)
let adam : &@optim.Optimizer = @optim.Adam::new(reg.parameters(), lr=0.05)
let run = @train.fit_regression_validated(reg, adam, xs, ys, epochs=200, every=4, patience=20)
println("val mse=\{run.val_mse()} r2=\{run.val_r2()} epochs=\{run.epochs_run()}")
```

几条与数字有关的约定，写进报告时可以照抄：

- `r2` 不裁剪：低于 0 表示还不如一直预测均值；目标为常量时 `r2_defined` 为假、`r2` 记 0。
- 回归导出的 CSV 只有 `epoch,train_mse,val_mse`，没有准确率列——留空列会被误填。
- `fit_*` 系列都接受 `schedule?`（逐轮写入学习率）与 `clip_norm~`（每批按全局梯度范数裁剪一次）。
- `on_nonfinite~` 决定梯度不是有限值的那一批怎么办：`Step`（默认，与 0.1.222 一致，照走）、
  `SkipBatch`（丢掉这一批，`EpochReport::skipped` 计数）、`ZeroGrads`（把梯度元素清零后照走一步：
  该批统计照记，动量/二阶矩照常衰减、weight decay 照常拉权重；0.1.223 里它误用了 `zero_grads`，
  梯度被置空、优化器整段跳过，0.1.224 起才真的是"零梯度走一步"）。
- `cmd/main` 里对应的段落是 `[a line fitted by regression]`（mse 9.571→7.1e-15、r2 0.9999999999999987）、
  `[a regression that stops itself]`（18 轮自停、最优 9）、`[two outputs at once]`（两列同时拟合，
  val mse 5.6e-14、r2 0.9999999999999835）。

批次比内存大的时候，把一次逻辑批拆成几次前向，梯度攒起来再走一步：

| 函数 | 何时用 | 返回 |
| --- | --- | --- |
| `train_epoch_accum` | 一个 epoch，逻辑批大于单次前向能承载的量 | `AccumEpochReport`（比 `EpochReport` 多一个 `slices`） |
| `fit_accum` | 同上，但整轮跑完并记曲线 | `History`（与 `fit` 同形） |
| `fit_validated_accum` | 留出验证集判停，同时切片训练 | `ValidatedFitReport`（与 `fit_validated` 同一个报告） |
| `fit_plateau_accum` | 损失停涨即降学习率，同时切片训练 | `PlateauFitReport`（与 `fit_plateau` 同一个报告） |
| `fit_early_accum` | 训练损失停涨即停并回滚到最优轮，同时切片训练 | `EarlyFitReport`（与 `fit_early` 同一个报告） |
| `sweep_rate_accum` | 逐个学习率试一遍并挑胜者，同时切片训练 | `RateSweep`（与 `sweep_rate` 同一个报告） |

```
let report = @train.train_epoch_accum(model, opt, inputs, labels, batch_size=64, micro_batch=8)
println("steps=\{report.batches()} forwards=\{report.slices()} loss=\{report.loss()}")
```

每个切片按「切片行数 / 逻辑批行数」缩放后再反传，所以 10 行拆成 4+4+2 时尾巴不会被当成整片；
`micro_batch == batch_size` 与 `train_epoch` 逐位一致，其余情况参数落到同一处、损失差在 1e-8
量级（f32 存储下三个均值相加与一个均值相加的最后一位差异）。

等价性有个前提：层必须逐样本作用。`BatchNorm2d` 在训练模式下对「喂进来的那一批」求均值方差，
切片后每片按自己的样本数归一，整批与切片的一步会差到 1e-4 以上（`train/accum_wbtest.mbt`
就此断言）；把运行统计冻结（`set_training(false)`）后，同一模型的两条路径重新对齐到 1e-6。
含归一化层的模型要在累积下训练，先冻结统计。这条结论对序列侧同样成立，且不是「同类推理」而是逐位实测：`BatchNorm1d` 是 `BatchNorm2d` 的 `[N, C, 1, L]` 视图，把同一批 `[8, 3, 4]` 数值分别喂给两层、配同一份线性头，整批一步与两片一步的参数差**都是 4.86e-3**（逐位相同），损失差**都是 5.77e-2**；冻结统计后两条路径的差距**都是 0**。见 `examples/accum_norm1d.mbt` 的 `probe_sequence_norm_accumulation`。换成回归头（MSE）结论不变：同一层加单列输出的模型上，活跃时参数差 1.10e-2、MSE 差 2.81e-2，冻结后参数差 0、MSE 差 3.7e-9，即差三个数量级以上（`examples/accum_norm_reg.mbt` 的 `probe_regression_norm_accumulation`）。该探针同时把同一批数值按 `[N, C, 1, L]` 喂给 `BatchNorm2d`：活跃参数差、活跃 MSE 差、冻结参数差、冻结 MSE 差四个数**与 1-D 路径逐位相同**——回归口径下两种视图仍是同一个算子。

梯度裁剪与归一化层相反，站在「整批」这一侧：`train_epoch_accum` 在最后一片反传之后、走优化器
之前裁剪一次，作用在即将施加的梯度上，`grad_norm` 报的是裁剪前的真实范数。若改成每片裁一次，
同一个阈值会被花掉 k 次——四行批、阈值 0.046 时两种做法相差 4.4e-4，而「只裁一次」与整批驱动
相差 1e-9（`train/clip_accum_wbtest.mbt` 就此断言）。

累积形态与整批驱动一一对应，每一行的相等性都由测试逐项断言。下表最后两列是出处：左边是
断言的内容，右边是断言它的测试名（`moon test -p walkzzz/torch/train` 可整包复跑，
也可按名字在 `train/` 下检索）。

| 整批驱动 | 切片形态 | 报告 | 相等性断言 | 断言的测试 |
| --- | --- | --- | --- | --- |
| `train_epoch` | `train_epoch_accum` | `AccumEpochReport`（多一个 `slices`） | 参数差 0；损失差 ≤1e-8 | `accum_wbtest.mbt`：`accumulation matches one forward pass`、`one slice per batch is train_epoch` |
| `fit` | `fit_accum` | `History` | 曲线逐行相等 | `accum_wbtest.mbt`：`fit_accum draws the same curve as fit` |
| `fit_early` | `fit_early_accum` | `EarlyFitReport` | 停轮、是否停、最优轮、最优损失、是否回滚、曲线全等；参数差 0 | `fit_early_accum_wbtest.mbt`：`early stopping fires at the same epoch however the batch was cut`、`a sliced run still stops itself` |
| `fit_plateau` | `fit_plateau_accum` | `PlateauFitReport` | 逐轮速率、降速次数、最优损失、曲线全等 | `fit_plateau_accum_wbtest.mbt`：`a plateau schedule does not care how the batch was assembled` |
| `fit_validated` | `fit_validated_accum` | `ValidatedFitReport` | 停轮、最优轮、两侧准确率全等 | `accum_validated_wbtest.mbt`：`validated accumulation reduces to fit_validated` |
| `train_epoch_mse` | `train_epoch_mse_accum` | `RegressionEpoch` | mse 差 ≤2e-9；参数差 0 | `accum_wbtest.mbt`：`mse accumulation matches one forward pass`、`whole-size mse slices are exact` |
| `fit_regression` | `fit_regression_accum` | `History` | 曲线逐行相等 | `accum_wbtest.mbt`：`fit_regression_accum draws the same curve` |
| `sweep_rate` | `sweep_rate_accum` | `RateSweep` | 逐行速率/停轮/两侧损失/准确率全等；窄切片选出同一个胜者 | `sweep_accum_wbtest.mbt`：`a sweep does not care how the batch was cut`、`the winner survives narrower slices` |

上表只覆盖「逐样本作用」的层。含训练模式归一化层的模型不在此表内，它们是这条规则的例外而非
反例：`accum_wbtest.mbt` 的 `batch norm makes slicing inexact, and the test says so` 断言切片
确实不等，`frozen batch norm makes slicing exact again` 断言冻结统计后重新等价。裁剪的出处是
`clip_accum_wbtest.mbt` 的两条（整批裁一次 vs 每片各裁一次）。

整批太大时的完整示例在 `examples/accum.mbt`：16 维输入、32 行逻辑批拆成 4 次前向，一步之后
与整批的损失差 1e-8、参数差 0；十二轮后 loss 1.3576 → 0.5865、eval 模式准确率 1.0，
对应 `cmd/main` 的 `[an effective batch, assembled]`。

## 8.17 取三角形：`tril` / `triu`

```moonbit
let lower        = @ops.tril(scores)                // j <= i
let strict_upper = @ops.triu(scores, diagonal=1)    // j >= i + 1
let band         = @ops.tril(scores, diagonal=2)    // 带宽 3：本行 + 两条上对角线
let strict_lower = @ops.tril(embedding, diagonal=-1) // 不带对角线的那一半
```

`tril(t, diagonal=0)` 保留 `j <= i + d`，`triu(t, diagonal=0)` 保留 `j >= i + d`；末两轴是行列、
前面的轴是批，`[B, T, S]` 的分数张量逐批各自取带，`[2, 0]` 与 `[0, 3]` 这类空末轴返回同形空张量。
`d` 收任何 `Int32`：越过远角就是「全留」或「全删」，调用方不必先 clamp（`tril(x, 2147483647)`
返回 `x` 本身——判界在 `Int64` 里，`Int32` 不会回绕）。

三条约定：

- **dtype 跟随输入**：`F32` / `F64` / `I32` / `BOOL` 都一样，零是同 dtype 的零，不在中间拿浮点字面量
  去 cast；
- **带外是结构零**：反向只在带内回流，带外那个位置的入梯度不会进入 `t`（`sum(tril(x))` 的梯度是
  「带内 1、带外 0」）；
- **同 diagonal 的两半不互补**：`tril(x) + triu(x)` 是 `x` 再加上对角线一遍，因为 `j == i + d`
  这一条被两边都留。要「加起来正好是 `x`」用 `tril(x, d) + triu(x, d + 1)`。

它们不是第二个内核：带判据由 `tril_mask` 给（`j - i <= d`，判在 `Int64`），选支由 `select` 给，
所以只要掩码本身（配 `masked_fill` / `sdpa_4d`，见 8.13）就直接调 `tril_mask`——那一条返回 `BOOL`，
省掉一次零缓冲与一次选支。反过来说，0.1.463 也顺着这条依赖修了 `tril_mask` 自身两处：末轴为 0 时
旧写法按 `numel / (rows * cols)` 算批数会除零 panic，`rows * cols` 在 `[65536, 65536]` 上 `Int32`
回乘会回绕成 0 而让整个掩码看起来「合法全零」。

判据与流水线一一对应，见 [ci.md](ci.md)；三 OS 矩阵、发布流程与实测结论见
[acceptance.md](acceptance.md)；设计取舍与约束见 [architecture.md](architecture.md)。
完整示例都在 `examples/`（收敛训练、CNN 推理、注意力、断点续训、二分类、导出闭环），
`cmd/main` 把它们逐个跑一遍。
