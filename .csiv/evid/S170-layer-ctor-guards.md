# S170（0.1.326）占权重的层在构造期判尺寸

## 缺陷

`nn` 里有两类层。不占权重的层都在参数到达的地方拒掉无意义的尺寸；
**占权重的层一个也不判**。`Conv2d::new` 五个尺寸参数全放行，`Linear::new`
两个全放行，`BatchNorm2d::new` 只查 `momentum` / `eps`，
`MultiheadAttention` 的 `embed_dim` 靠一条对 0 恒真的整除判据。

## 探针（nn 包内 wbtest，定稿前删）

```
kernel_size=0   -> accepted            <-- 构造成功
kernel_size=-1  -> InvalidArgument: negative dimension in shape
in_channels=0   -> accepted
out_channels=0  -> accepted
stride=0        -> accepted            <-- 构造成功
stride=-2       -> accepted
padding=-1      -> accepted
legal           -> accepted
```

构造成功之后再 `apply`：

```
kernel_size=0 -> accepted，shape=[1, 8, 9, 9]，numel=648
  Conv2d(1,1,0).apply(ones([1,1,4,4]))
    -> shape=[1, 1, 5, 5]
    -> data = 25 个相同的 -0.6159697771072388（= bias）
in_channels=0 -> accepted（输入 [1,0,8,8]，输出空）
stride=0      -> InvalidArgument: conv2d stride must be positive（ops 拒，晚一步）
```

## 对照组：同一个包里一直有判据的层

| 构造器 | 判据 |
|---|---|
| `MaxPool2d::new` | `kernel_size < 1` → `MaxPool2d kernel must be positive` |
| `AvgPool2d::new` | `kernel_size < 1` → `AvgPool2d kernel must be positive` |
| `Embedding::new` | `num_embeddings < 1 \|\| dim < 1` → `Embedding needs positive sizes, got 0 rows and dim 4` |
| `GroupNorm::new` | `groups < 1` → `GroupNorm needs at least one group` |
| `LayerNorm::new` | `normalized_shape < 1` → `LayerNorm needs a positive normalized_shape, got 0` |
| `LSTMCell::new` / `GRUCell::new` | `input_size < 1 \|\| hidden_size < 1` |
| `Dropout::new` | `p` 必须在 `[0, 1)` |

## 为什么不能指望下游兜

**0 是一个合法的张量形状。** `[out, 0]` 的 `numel` 是 0，`@core.numel` 的上限判据
没有话说，`Init::fans` 除得动，`matmul` / `conv2d` 照常算。

`kernel_size = 0` 最阴：空核累加不出任何东西，卷积退化成「把 bias 广播到网格上」，
而输出网格比输入**更大**——输出高是 `padded_h - k + 1`，`k = 0` 每边多出一格可达。
所以形状校验也不红。这一层能建、能跑、能训，梯度全是 0：一个 typo 变成一个
永远学不到东西的层。

`Linear(0, 4)` 同理：`[N,0] @ [0,4]` 得到**全是 bias 的输出**，形状全对、梯度全 0。

## 修复

| 文件 | 新增判据 |
|---|---|
| `nn/conv.mbt::Conv2d::new` | `in_channels<1` / `out_channels<1` / `kernel_size<1` / `stride<1` / `padding<0`，五条都排在 `fan_in` 计算之前 |
| `nn/linear.mbt::Linear::new` | `in_features<1` / `out_features<1`，排在 `Init::fans` 之前 |
| `nn/norm.mbt::BatchNorm2d::new` | `num_features<1`；`BatchNorm1d` 委托，两处报同一句话 |
| `nn/attention.mbt::MultiheadAttention::new` | `embed_dim<1`，排在 `heads` 之前——`0 % heads == 0`，原整除判据对 0 恒真 |

`Conv2d` 五条的次序本身承载信息：先问「这个层有没有意义」（通道数与核），再问
「怎么滑」（stride / padding），最后才算 `fan_in`。

## 证据

```
nn/layer_ctor_guards_sprint170_wbtest.mbt     5 条 test
moon test --target native                     1263 / 1263
.mbti diff                                     无（纯行为收紧，签名不改）
docs/errors.md                                 +9 行
node scripts/check_errors.mjs --since=HEAD     rc=0
pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly   29 / 29（bump 之前）
moon publish                                   Server status: 200 OK
```
