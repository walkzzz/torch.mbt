# S277 / 0.1.432：解码投影不再复制权重（`nn.Linear` 每步前向省掉一次 4.7 MB 转置）

## 1. 起因：算术侧到顶之后，真正的成本在「每次前向都搬一遍权重」

0.1.430 去掉 tiled 内核的内层越界检查，0.1.431 把同一处理扩到单行 `matvec`。两条路都到顶之后，
按「下一个瓶颈」去量，量出来的不在内核里：

`nn/linear.mbt::Linear::apply` 当时是 `matmul(flat, self.weight.t())`。`Tensor::t()` 走
`tensor/view.mbt::permute_data`，是**逐元素**的通用换轴——每个元素做
`flat / out_strides[d] % out_shape[d]` 的 div/mod。也就是说每生成一个 token，先把整张
768×768 权重（4.7 MB）按坐标算术搬一遍，再算乘积。

同会话 A/B（native release，两侧各跑两轮、每轮取 5 次中最快、再取两轮较小值，2026-12-30）：

| 行 | 0.1.431（改前） | 0.1.432（改后） | 倍数 |
| --- | --- | --- | --- |
| `w.t()` 单独（768×768，f32 张量） | 8.47 ms | 2.28 ms | 3.7× |
| `matmul` 在**预先转置**好的权重上 | 0.11 ms | 0.11 ms | 未改 |
| `Linear::apply`，记录开着 | 8.64 ms | 2.74 ms | 3.2× |
| `Linear::apply`，`no_grad` 里 | 9.27 ms | **0.266 ms** | **34.8×** |
| `matmul(x, w.t())` 一次调用，记录开着 | 8.39 ms | 2.70 ms | 3.1× |

乘积本身只要 0.11 ms：改前的 8.4 ms 里有 8.3 ms 是转置。这也解释了为什么「内核已经到带宽
天花板」与「解码还是慢」同时成立——瓶颈在复制，不在乘。

## 2. 三处改动，各自的判据

1. **`ops/matmul.mbt::transpose2d_into` 改 16×16 分块 + `unsafe_get`/`unsafe_set`。**
   裸数组 768×768：朴素 3.62 ms、分块 4/8/16/32/64 = 1.98/1.80/**1.77**/2.30/2.76 ms，16 最优
   （更小撞循环开销，更大撞缓存组冲突）。分块只是换遍历顺序，转置本来就只搬元素。
   判据：与测试里手写转置**逐位**相同，四种非整除尺寸（`[17,19]`、`[31,5]`、`[5,31]`、
   `[97,131]`）各一遍，再断言转两次回到原样。
2. **`tensor/view.mbt::permute_data` 加秩 2 快路（同一套分块）。**
   `Tensor::t()` 落在这一条上，所以这一步才是 `w.t()` 从 8.47 掉到 2.28 的原因。
   不能复用 `ops` 那一份：`ops` 依赖 `tensor`，反向调用成环。其余秩仍走原 div/mod 循环。
3. **新增 `ops.linear_transposed(x, weight, bias)`，`nn.Linear::apply` 改用它。**
   权重按 `[out, in]` 逐行顺序读，一次过，不物化、不留暂存：
   `out[j] = Σ_p x[p] · w[j, p]`，`p` 升序单链。这恰好是 `matvec_into` 在转置缓冲上的
   累加顺序，所以答案与 `matmul(x, w.t())` **逐位相同**，不是「接近」——实测 768 个输出的
   `worst abs diff = 0`。

命名：不能叫 `linear`。`ops.linear` 已经在用（权重 `[in, out]`，`ir/exec.mbt` 依赖它），
同名不同方向会变成静默的错答案。所以叫 `linear_transposed`，文档头写明两个方向。

## 3. 入口条件：判「这次调用会不会记」，不是判两个 flag

第一版写的是 `rows == 1 && !x.requires_grad && !weight.requires_grad`。这个判据在 `nn.Linear`
上**永远不成立**：`Linear::new` 的权重是构造时就 `requires_grad = true`。也就是说第一版装完
之后，每一个默认层在推理时仍然走慢路，而探针看不出差别（探针用的是裸张量）。

改正后：`recording = @core.is_grad_enabled()`，`tracks = (x.requires_grad || weight.requires_grad) && recording`，
只在 `!tracks` 且 `rows == 1` 时走不复制的那条路。语义正好对上：**不建图的调用不需要 tape**，
要记录的调用回退到 `matmul(x, w.t())`，节点与梯度跟改前完全一样。

这条改动被一条专门的用例钉住：单行 + `requires_grad` 权重，`y.requires_grad` 必须为真、
`dW` 必须等于 `x` 逐行（闭式）。把 `!tracks` 从条件里去掉，这条用例第一个红。

## 4. 用例（13 条：`ops` 10、`nn` 3）与计数

- `ops/linear_sprint275_wbtest.mbt`（10 条）：与 `matmul(x, w.t())` 逐位相同（含无偏置、
  `[k]` 一维、`[2,2,k]` 三维）；回退路的梯度；**单行 + 跟踪权重仍要记录**（闸门用例）；
  手写转置对拍（五种尺寸 + 转两次）；末尾两条消息逐字（`expects last dim`、`bias must be`）。
- `nn/linear_route_sprint275_wbtest.mbt`（3 条）：层的输出与 `matmul + add` 参照逐位相同（该层
  权重跟踪 -> 走回退）；去掉梯度的裸调用逐位相同；`no_grad` 里默认层与梯度开着时逐位相同且
  `requires_grad` 为假。
- 计数：`ops` 412、全仓 1691（默认 wasm-gc）/ 1692（native），全绿。

## 5. 定向破坏（3 处 3 杀，无一 PATCH-MISS 存活）

| 变异 | 位置 | 结果 |
| --- | --- | --- |
| M1 行内积丢掉最后一项（`p < k` → `p + 1 < k`） | `linear_row_into` | 红：`13.5244 != 14.8524` |
| M2 去掉记录闸门（`!tracks` → `!(!tracks)`，能编译） | `linear_transposed` | 红：`false` is not true（`y.requires_grad`） |
| M3 秩 2 快路原地不动（`c * rows + r` → `r * cols + c`） | `permute_data` | 红：`0.125 != 1.75` |

两处过程记录：M2 首轮用 `if rows == 1` 替掉整行，编译成 `unused_value` 警告 → 那是编译期杀，
不是断言杀，按 rattle 的口径不算数，改成 `!(!tracks)` 让它编译干净后才算 1 杀。M2 的另一版
（把 2 行用例当判据）首轮 **GREEN（存活）**——因为两行输入根本不进快路条件，判据看不见闸门；
补了那条单行用例之后才成立。

## 6. 留一条明确的边界

记录开着时仍要物化转置（2.74 ms）。快路的前提是「这次调用不建图」，因为 tape 上记的是
`matmul` 节点的反向。真要训练期也省掉，下一步是把 `linear_transposed` 做成带独立反向的图
节点——Phase 级改动，本版不做。已写进 `docs/limits.md` §4。

## 7. 撞号与重测

占号时 `0.1.431` 已被另一条线（`4c2808d perf(matmul): drop bounds checks from the matvec inner
loop and restore PC-1 scaling`）发布，本地 0.1.431 的产物 rebase 之后整体改号为 **0.1.432**
（Phase 80→82、S275→S277、moon.mod 与 README 重新 bump）。因为那条线的 `matvec` 无检查访存
正好落在「预转置权重上的乘积」这一格，**全部性能数字在 rebase 之后重测了一遍**（上表的 0.11 ms
就是 0.1.431 之后的 0.11，而不是改前的 0.33）。规矩还是那条：数字跟着树走，不跟着记忆走。

## 8. 发版回填

- tag `v0.1.432`（annotated）→ `b6c9143`，main `4c2808d..b6c9143` 已 `--atomic` 推送
  （第一次 push 被 `Connection to ssh.github.com closed by remote host` 断开，重试一次成功；
  重试前先确认远端没有收到那个 ref，避免重复写）。
- CI run `52682876698`：**9 job 全 success** —— Quality gates (fmt / check / mbti /
  release-ready)、Test (windows-latest, debug)、Test (ubuntu-latest, debug)、
  Test (ubuntu-latest, release)、Test (windows-latest, release)、Coverage gate (native)、
  Bench + memory probe (ubuntu)、Local mirror (windows)、mtest external suite (ubuntu, native)。
- Release run `52682876600`：**4 job 全 success** —— Verify release candidate、GitHub Release、
  Publish to mooncakes.io、Install the published module。
- 注册表 `walkzzz/torch`：`latest_version=0.1.432`、`build_status=success`、`versions=424`
  （0.1.429 时 421，0.1.430/0.1.431/0.1.432 各 +1）。
- 门禁：`quality_gate.ps1 -QualityOnly` **37/37** ×2（feat 提交后、used 行后）。
