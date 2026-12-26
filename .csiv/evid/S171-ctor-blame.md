# S171（0.1.327）判据归责：名词必须是被建的那个层

## 缺陷

判据拒得对，名词说错对象。两处都在「包着别的层的层」里。

### 一、错参数：`TransformerBlock` 的 `embed_dim = 0`

`ffn_dim` 默认 0，而 0 的意思是「4 × embed_dim」。

```
TransformerBlock::new(0, 2)   -> InvalidArgument: TransformerBlock needs a positive ffn width
TransformerBlock::new(-4, 2)  -> InvalidArgument: TransformerBlock needs a positive ffn width
TransformerBlock::new(8, 2, ffn_dim=-3) -> InvalidArgument: TransformerBlock needs a positive ffn width
```

前两行里 `ffn_dim` 是调用者**留在默认值**上的参数；越界的是 `embed_dim`。
与 0.1.325 的 `accum`（`batch_size = 0` 被报成「micro_batch 8 exceeds batch_size 0」）
同一个形状：判据拒得对，句子说的是另一个参数。

### 二、错层名：委托把归责也转走了

```
TransformerBlock::new(8, 0)  -> InvalidArgument: MultiheadAttention needs at least one head
BatchNorm1d::new(0)          -> InvalidArgument: BatchNorm2d needs a positive num_features, got 0
```

读者写的是外层那个层，代码里根本没有内层那个名字。`BatchNorm1d` 的算术确实全部
转给 `BatchNorm2d`（`[N, C]` / `[N, C, L]` 看成 `[N, C, 1, L]`），`TransformerBlock`
的注意力确实是 `MultiheadAttention` —— 但**委托该转的是算术，不是归责**。

## 修复

| 文件 | 新增 | 次序 |
|---|---|---|
| `nn/transformer.mbt::TransformerBlock::new` | `embed_dim < 1` → `TransformerBlock needs a positive embed_dim, got {n}` | 排在 ffn 宽度判据**之前** |
| 同上 | `heads < 1` → `TransformerBlock needs at least one head` | 同上 |
| `nn/batchnorm1d.mbt::BatchNorm1d::new` | `num_features < 1` → `BatchNorm1d needs a positive num_features, got {n}` | 在委托之前 |

次序承载信息：两个参数同时越界时，先被点名的应该是真正出错的那些。
`BatchNorm2d::new` 保留自己那句话——它是被直接构造时的那一层。

**不动**：`embed_dim 6 must be divisible by heads 4`。整除是两个参数之间的关系，
这句话同时点名了两个参数，方向本来是对的。

## 回归

`nn/ctor_blame_sprint171_wbtest.mbt` 4 条：

1. `TransformerBlock` 的 `embed_dim = 0` / `-4` 报自己的话；显式坏的 `ffn_dim = -3`
   仍报 ffn 宽度（新判据是排到前面，不是盖住）
2. `heads = 0` 报自己的话；`6 / 4` 的整除消息保持原样
3. 合法块仍能建、能 `apply`（`ffn_dim = 0` 仍是 4 × embed_dim）
4. `BatchNorm1d` 报自己，`BatchNorm2d` 报自己——同一个判据、两个名字

`nn/layer_ctor_guards_sprint170_wbtest.mbt` 里 `BatchNorm1d` 那条断言从
`BatchNorm2d needs ...` 改成 `BatchNorm1d needs ...`，并写明为什么它该改：
那条断言原本钉住的正是缺陷本身。

## 证据

```
moon test --target native                     1267 / 1267（新增 4 条）
.mbti diff                                     无
docs/errors.md                                 +3 行（BatchNorm1d / TransformerBlock ×2）
node scripts/check_errors.mjs                  首次红（TransformerBlock 两条未登记），登记后 rc=0
pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly   29 / 29（bump 之前）
moon publish 0.1.327                           Server status: 200 OK
```

`check_errors` 这次是在无人干预下第 N 次抓到「新消息未登记」——本轮我甚至在
`err171.py` 里只写了 `BatchNorm1d` 一条，两道门里的一道（gate 里的 `check_errors`）
把它拎了出来。
