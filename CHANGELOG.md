# 变更日志

本文件记录 `walkzzz/torch`（MTorch）已发布版本的用户可见变更。格式沿用
Keep a Changelog 的条目结构，版本号遵循语义化版本。

## 版本与兼容性

- **版本号**：`0.x` 期间以 `PATCH` 递增发布，不预留破坏性变更的窗口期；任何
  `MINOR` 跳跃都意味着需要重新阅读本文件。
- **图文档**：`mtorch-graph/2` 为当前格式，仍可读入 `mtorch-graph/1`。新增算子只
  追加名字，旧文档因此保持可加载；删除或改名算子才会破坏兼容。
- **模型文档**：`mtorch-model/1`（图 + 权重）与 `mtorch-checkpoint/1`（整模型参数）、
  `mtorch-training/1`（可续训状态）各自带标签，装载时校验槽位、形状与标签。
- **IR 词汇表**：`OpKind` 是后端间唯一契约，当前 61 个原语；wasm 后端声明 52 个、
  为 9 个写明排除理由。新增算子会同时进入执行、形状推断、序列化与后端声明四处。

## [0.1.478] - 2027-01-02

### 性能 —— `tracked_output` 对 F64 跳过恒等的 cast 遍：`transpose` 回落到内核自身耗时

上一版（Phase 55）留下的下一刀是 `permute_data` 里那次 `Array::make(n, 0.0)` 填零。它被同进程
A/B 否证（见下节），但同一组臂暴露了另一笔更大的开销：产品 `Tensor::transpose(0, 1)` 比「只有
同一个 16×16 分块循环」的臂慢 **1.43–1.52x**（`[2048, 768]` = 12 MiB 上 9038–10060 µs vs
6341–6599 µs）。

差额不在循环里，在 `tensor/autograd.mbt::tracked_output`：它在 `Tensor::from_buffer` 之前对每个
内核输出缓冲再跑一遍 `for i in 0..<n { data[i] = dtype.cast_value(data[i]) }`，而对 `F64` 来说
`cast_value` 就是 `value`（`core/dtype.mbt`）——整整 12 MiB 读 + 12 MiB 写，只为把值原样放回。
`cmd/ltbench` 单独量这一遍（dtype 从 `big.dtype` 运行时读，防止被常量折叠）：**2525 µs**，占
6409 µs 分块内核的 **39%**。

这一版让 `tracked_output` 只在 `dtype != F64` 时跑这一遍；其它 dtype 的取整语义一字不改。

**逐位不变**：`F64.cast_value` 是恒等，跳过它不改变任何值。
`tensor/tracked_output_cast_sprint325_wbtest.mbt` 3 条断言：F64 载荷按位不变（`-0.0`、`1e-310`、
NaN、`1.0 + 1e-13`）且 `1.0 + 1e-13` 仍不等于 `1.0`（直接调 `tracked_output` 与 `transpose` /
`reshape` 两条公开路径）；F32 / BOOL / I32 / I64 / F16 / BF16 仍分别经 `DType::cast_value` 取整
（与它逐项对齐，且断言结果与原始 f64 值不同）。

同进程交替四臂（`cmd/ltbench`，`[2048, 768]` f64 = 12 MiB，7 轮 × 6 iters，每条臂取最好
一轮）：

| 臂 | min µs | 相对内核 |
| --- | --- | --- |
| 内核：分块循环 + `Array::make` 填零 | 6409 | 1.00x |
| 内核换 `unsafe_make_uninit`（被否证） | 7717 | 1.20x |
| 产品 `t.transpose(0, 1)`（0.1.478） | 6721 | 1.05x |
| 单独一遍 `cast_value`（运行时 dtype） | 2525 | 0.39x |

另一套构建：内核 6256、uninit 7460、产品 6338（1.01x 内核）、cast 遍 2525 µs（该次构建的 cast
臂曾写成常量 dtype 被折叠成 552 µs，已改读 `big.dtype`）。0.1.477 的旧构建上产品臂
9038–10060 µs（1.43–1.52x 内核），差额 ≈ cast 遍，与 2525 µs 相符。

顺带补了 4 条分块转置的块边界用例（`tensor/transpose_tiles_sprint325_wbtest.mbt`）：`[16,16]`
`[17,13]` `[13,17]` `[33,17]` `[17,33]` `[32,33]` `[65,3]` `[3,65]` `[1,5]` `[5,1]` 与负轴，
加 7 条里程表形状，逐元素对拍除法参考；位模式（`-0.0` / subnormal / NaN）；独立缓冲；`[17,13]`
反向梯度。分块路此前只有 S305 的 `[3,2]`。

### 这一版否证了一条路（如实记录）

`permute_data` 的免填零分配（`Array::unsafe_make_uninit` + `#trust_unsafe`）没有落地：实现过、
四目标 `moon check --deny-warn` 与 tensor 测试全绿，但同进程交替 A/B 上 `uninit+loop` 比
`make+loop` 慢 **1.19–1.22x**（四对读数 6289/7497、6341/7726、6256/7460、6409/7717 µs，逐对方向
一致，两套独立构建复现）。`Array::make` 的填零是顺序写、把页先触碰一遍（单独量 2.0–2.2 ms），
分块循环是跨行乱序写，写到未触碰的页上缺页代价更贵：分配本身便宜了约 2 ms（uninit 17 µs vs
make 2028–2234 µs），被缺页吃回去还多。`tensor/view.mbt` 与 0.1.477 逐字节相同；
`ltb_transpose_uninit` 留在 `cmd/ltbench` 表里让这条被否证的路可复量。

### 判据与破坏

7 条新 wbtest（`tracked_output_cast_sprint325_wbtest.mbt` 3 条 +
`transpose_tiles_sprint325_wbtest.mbt` 4 条）；`tensor` 173 → 180，全仓 native **1917 → 1924**。

定向破坏 4 处：① 把「只跳过 F64」放宽成全部 dtype 都跳过 → 杀 1 条（F32 `0.1` 未取整）；② 把
跳过臂从 `F64` 换成 `F16` → 杀 1 条（F16 `0.1` 未取整）；③ `permute_data` 分块循环改成只扫完整
块（`while r0 + block <= rows`，漏掉行余块）→ 4 条新转置用例全杀，另带 3 条既有测试；④ 撤掉
F64 跳过、恢复对所有 dtype 都 cast → **7 条全绿**：F64 cast 恒等，正确性上看不见，这条回归只能
由 `cmd/ltbench` 的 `cast 遍` 臂看住时间。

### 下游该做什么

- 什么都不用改。所有经 `tracked_output` 产出 F64 结果的算子（`transpose` / `reshape` / `cat` 与
  `ops.*` 的 F64 输出）都少了一整遍输出缓冲的读改写，值逐位不变。
- 只有 `F64` 走了捷径：`F32` / `F16` / `BF16` / `I32` / `I64` / `BOOL` 的输出取整照旧。
- `permute_data` 的填零仍在（3.5–4.4 ms）；这一版同时量到的是它**比 `unsafe_make_uninit` 快**。

## [0.1.477] - 2027-01-01

### 性能 —— `Tensor::copy` 不再走 `from_data`：一份缓冲、一遍写，3.5x

`Tensor::copy` 一直是 `from_data(self.data.copy())`。这句话看着像一次拷贝，实际是**两次**：
`self.data.copy()` 分配并写一遍，`from_data` 再 `Array::make` 一份、逐元素 `cast_value`
再写一遍。12 MiB 的张量上，同一块数据被分配两次、全量写两次。

同进程探针（`cmd/f32prefill`，`[2048, 768]` = 1,572,864 个 `double` = 12 MiB）先把这个
成本摊开：`Array::make` 只填零 **3.5–4.4 ms**，而 `Tensor::copy` 与 `transpose(0, 1)` 都在
**10–16 ms**——也就是本机 12 MiB 级的「分配 + 全量写」本身就要 10 ms 以上，一次多余的全量
写就是白烧一半时间。

这一版让 `copy` 直接构造结构体：一份 `self.data.copy()`、`strides` 由
`@core.contiguous_strides(shape)` 现算、形状一致性校验从 `from_data` 搬过来显式做。

**逐位等价**：本仓每条构造路径（`from_data` / `from_data_unchecked`）在写入时都已经做过一次
`dtype.cast_value`，所以 `self.data` 里存的就是 cast 之后的值，`cast_value` 再作用一次是**恒等**。
省掉的只有那份多余缓冲，值不变——这一条由 `tensor/copy_identity_sprint324_wbtest.mbt` 逐位断言。

同进程交替量（`cmd/ltbench`，两条路同权重、各 5 轮取最小；跨进程绝对值一概不采信）：

| 张量 | 旧路 µs | 新路 µs | 新/旧 | 旧 GB/s | 新 GB/s |
| --- | --- | --- | --- | --- | --- |
| `[2048, 768]` f64 = 12 MiB | 11666 | **4557** | **0.39x** | 2.16 | 5.52 |

产品路径同一台机器上的前后对照（`cmd/f32prefill` 的 `w.copy()` 探针）：**14964 → 4275 µs**，
即 **3.5x**，带宽 1.6 → 5.5 GB/s。顺带看到一个反直觉的数：新的 `copy`（4275 µs）比
`Tensor::from_data`（6178 µs）还快——后者要多跑一遍逐元素 `cast_value` 循环，而 `copy` 用的是
`Array::copy` 的整块搬。

### 这一版否证了一条路（如实记录）

f32 权重的**四行共用**版没有落地：`cmd/ltbench` 里加了 f32 四行内核做同进程 A/B，rows =
4 / 8 / 16 / 32 / 64 / 128 得到 0.92x / 1.27x / 0.96x / 0.89x / 1.79x / 0.75x，**方向完全
不一致**。原因清楚：f32 权重只有 6.3 MB，整块驻在 L3 里，所以「每行重扫一遍」根本不是
DRAM 流量问题，四行块省下的那点带宽没有东西可省。这也解释了 0.1.476 里 f32 两行版为什么在
rows 8 / 32 上反而变慢（0.78x / 0.86x）。**f32 是 decode 的杠杆，不是 prefill 的杠杆。**

### 判据与破坏

`tensor/copy_identity_sprint324_wbtest.mbt` 4 条：整块逐位相同 / f32 张量的取整值原样保留
（同时与「再 cast 一遍」对齐）/ `strides` 与 `name` 不被绕开的那次计算漏掉 / 一致形状不抛。
`tensor` 169 → 173，全仓 native **1913 → 1917**。

定向破坏 4 处，全杀：共享缓冲（`data: self.data`）杀 1 条；`strides` 换成
`contiguous_strides([shape[1], shape[0]])` 直接 panic（rc=-1）、换成 `[]` 编译不过——这条是
类型层 + 值层双守；校验条件取反杀 8 条；丢掉 `requires_grad` 继承杀 2 条。

### 下游该做什么

- 什么都不用改。`Tensor::copy` / `Tensor::contiguous()`（0.1.434 起复用它）在同一份值上快
  3.5x，签名与语义未变。
- 如果下游还在写 `matmul(x, w.t())`：那条路的 `w.t()` 是每块一次 **10–15 ms** 的全量重排，
  换 `linear_transposed(x, w)` 即可（0.1.476 已量到 1.17x，且不损精度）。
- **不要**指望 f32 权重在 prefill（rows ≥ 128）上帮忙，那一段它已经不占优。

## [0.1.476] - 2027-01-01

### 性能 —— `linear_transposed` 的短批次（rows 4..32）四行共用一遍权重：1.6x–2.5x

0.1.475 把「瓶颈是每 token 读一遍全部权重」这件事量化出来之后，`rows <= 32` 这一档成了唯一
还有结构空间的地方：`linear_transposed` 在那一段是**逐行**调用 `linear_row_into`，每多一行
输入就把整块 `[n, k]` 权重从头再扫一遍。八行输入就是八遍 12 MB，而每遍只服务 8 次乘加/32 字节。

这一版把它换成「四行输入 × 四行输出一块」（`linear_row_quad_into`，16 个累加器，每步读 4 个
权重 + 4 个输入做 16 次乘加），权重被四行输入复用。累加仍是每个输出各自的 `p` 升序单链、
每步 `x * w` 左加，所以**答案与 `matmul(x, w.t())` 逐位相同**——这版不改任何数值口径。

同一进程内交替量（`cmd/ltbench`，两份实现同权重、各 5 轮取最小；跨进程绝对值一概不采信）：

| rows | 逐行 µs | 两行 µs | 四行 µs | 四行/逐行 | 逐行 GB/s | 四行 GB/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1176 | 1364 | 1296 | 1.10x | 10.2 | 9.7 |
| 2 | 2328 | 1858 | 2715 | 1.17x | 15.3 | 9.3 |
| 4 | 6197 | 3698 | **2448** | **0.40x** | 10.2 | 20.6 |
| 8 | 11281 | 7654 | **5480** | **0.49x** | 8.6 | 18.4 |
| 16 | 17453 | 14438 | **10791** | **0.62x** | 9.9 | 18.7 |
| 32 | 42533 | 32432 | **21980** | **0.52x** | 9.0 | 18.3 |

产品路径同一台机器上的前后对照（`cmd/f32prefill` 的 `linear_transposed` 一列，`[2048, 768]`
权重）：rows = 8 从 9.4–12.9 ms 落到 **6.2 ms**，rows = 32 从 36–45 ms 落到 **24.4 ms**。
rows = 1 与 rows ≥ 33 一档都不动（前者本来只扫一遍，后者走 tiled）。

尾部规则：`rows` 除以 4 的余数先退两行（`linear_row_pair_into`）、再退一行
（`linear_row_into`）；`n` 不是 4 的倍数时剩下的列由尾部列循环补齐。

判据 `ops` 582 → **588**（`ops/linear_quad_sprint323_wbtest.mbt` 6 条：整块 4 行、多块 8/32 行、
单/双/单+双三种尾块、`n` = 6/10/1 的尾部列、bias 叠加、秩 3 输入摊平后成块）；全仓 native
1907 → **1913**。

定向破坏 4 处，3 杀 1 活：
- `a13 = a13 + v1 * c3` → `v1 * c2`：**10 杀**（单列取错权重）。
- `o_off + 2 * n + j` → `o_off + n + j`：**10 杀**（第三输出行写进第二行）。
- 尾部列 `o_off + r * n + j` → `o_off + r * n`：**6 杀**（尾列全部写进第 0 列）。
- 整段四行路关掉（`while r + 4 <= rows && false`）：**0 杀** —— 诚实的负面结果：
  纯开销改动改回旧路时语义完全不变，逐位判据天然守不住「用哪条路算」。这一条只能靠
  `cmd/ltbench` 的数字守，不能靠测试守。

### 诊断 —— 同一块权重三条路的分离：布局+免读改写 1.17x，字节减半再 1.70x

`cmd/decodestep` 补上第三路，把「同参数量、同输入输出形状、同 f64 精度」的三条路放在一起：

| 路 | 布局 | 每输出写入次数 | `[1,768]×[768,2048]` 等价值 |
| --- | --- | --- | --- |
| `matmul(x, w)` | `[in, out]` | 读改写 `k / 8` 次 | 1553 µs |
| `linear_transposed(x, w)` | `[out, in]` | 只写一次（累加在寄存器） | 1326 µs（1.17x） |
| `linear_transposed_f32(x, w)` | `[out, in]` | 只写一次，字节减半 | **780 µs（合计 1.99x）** |

所以 0.1.475 里那句「f32 是 3.25x」要拆成两半：换布局与免读改写拿 1.17x，f32 存贮再拿
1.70x。**下游的收益一半来自「别再读改写输出」，那一半不需要 f32、也不损失精度。**
这一档的数字在不同次运行间抖动 1.0x–1.2x，取范围而不是单点。

### 诊断 —— f32 只在 decode 形状上占优，prefill 大行数反而输

新增 `cmd/f32prefill`：同一个 `[2048, 768]` 权重，rows ∈ {1, 8, 32, 64, 128, 512} 三条路并排。
`linear_transposed_f32` 对所有 rows 都用同一个 `linear_row_f32_into`（每行扫一遍权重），
rows ≥ 128 时它的字节减半被「重复扫权重」抵掉，只剩 0.79x–1.03x（反而慢）；
rows ≤ 64 是 1.1x–2.4x。**结论：f32 权重是 decode 的杠杆，不是 prefill 的。**

### 诊断 —— `weight.t()` 一次 14.5 ms，是 `matmul(x, w.t())` 的主要成本

`cmd/f32prefill` 顺带量到：`[2048, 768]`（12.6 MB）的 `transpose(0, 1)` 一次 **14.0–15.0 ms**，
即 1.7 GB/s；0.1.431 的 16×16 分块已经在里面了。改成 32×32 经 `tile` 中转两份连续读写，
量到 14.06 ms——在噪声内，**没有采纳**（回退）。
所以 `matmul(x, w.t())` 的 15.8 ms 里 14.5 ms 是转置拷贝：**下游不要每层每前向 `w.t()` 一次**，
用 `linear_transposed`（或 `nn.Linear`，它 0.1.431 起就走 `linear_transposed`）就免掉这笔。
这是本轮唯一一处「省掉 20x」的确定性开销，而且与精度无关。

## [0.1.475] - 2027-01-01

### 诊断 —— decode 一层的时间分布：MLP 占 90%，注意力 0.02%，内层已经没有空间

0.1.474 把注意力那两桶从 1.96 ms/token 压到 0.16 ms，于是下一个问题变成「剩下的是什么」。
新增 `cmd/decodestep`：按 minimind-3 的形状（hidden 768 / 8 头 / 4 KV / head_dim 96 / S 22 /
FFN 2048）把一层 decode 拆成九段分别计时。

| 段 | 单次 | 占比 |
| --- | --- | --- |
| `rms_norm`（1×768） | 9 µs | 0.2% |
| `q` 投影 `[1,768]×[768,768]` | 183 µs | 3.9% |
| `k`+`v` 投影 `[1,768]×[768,384]` ×2 | 219 µs | 4.6% |
| decode 注意力（8 头 / 4 KV / S=22） | **0.9 µs** | **0.02%** |
| `o` 投影 `[1,768]×[768,768]` | 151 µs | 3.2% |
| MLP `gate` `[1,768]×[768,2048]` | 1578 µs | 33% |
| MLP `up` | 977 µs | 21% |
| MLP `down` `[1,2048]×[2048,768]` | 1592 µs | 34% |
| `silu` | 10 µs | 0.2% |

一层 ≈ 4.7 ms，8 层 ≈ **38 ms/token**，其中 **MLP 三块占 90%**，注意力 0.02%。这条分布把
后面该做什么讲清楚了：**注意力已经不是瓶颈，内层已经不是瓶颈，瓶颈是「每 token 读一遍全部
权重」这件事本身。**

### 唯一能动到它的开关：权重位宽（实测 3.25x）

同一台机器、同一进程、同参数量的 `down` 块（`[2048,768]`，1.57M 参数）：

| 权重存贮 | 单次 | 相对 |
| --- | --- | --- |
| f64（`matmul`） | 1213 µs | — |
| f32（`linear_transposed_f32`，0.1.469 通路） | **373 µs** | **3.25x** |

字节数减半，实测 3.25x——f32 内核的读结构比 f64 的 `matvec` 更贴近带宽上限。**这是下游
现在能拿到的最大一笔：把 `nn.Linear` 换成 `nn.F32Linear`（0.1.472），一层从 4.7 ms 降到约
1.5 ms。** 代价是与 f64 路径有 ~1e-6 的相对差（f32 累加，非逐位，见 `docs/limits.md`）。

### 一次否证：隔离基准说 4 行分块更好，真实调用说 8 行更好

`matvec_into` 一直是「8 行权重一组」。新增 `cmd/mvbench` 隔离测分块：

| n（权重大小） | 4 行 | 8 行 | 16 行 | 单流顺序读 |
| --- | --- | --- | --- | --- |
| 768（4.5 MB，驻 L3） | **35.9 GB/s** | 34.7 | 30.2 | — |
| 2048（12 MB，超 L3） | **9.93 GB/s** | 5.78 | 6.72 | 7.64 |

隔离测试里 4 行全面更好，尤其 12 MB 时快 1.7x。照此改成 4 行后，`cmd/decodestep` 的一层
合计反而从 **3908 → 4229 µs**（交替 A/B、两份二进制各 5 轮取最小，8 行快 1.08x），于是
**回退，不采纳**。

为什么：隔离基准里只有「这一块权重 + 一个输出行」，真实调用里前一层刚写过 mid 缓冲、
L3 里塞着别的东西，8 条并发流反而更能掩盖延迟。**隔离微基准能证伪，不能证成**——这条与
0.1.471 的「跨进程绝对值不可信」并列写进 `docs/roadmap.md`。

### 结论（写给下游）

1. 换 `F32Linear`：3.25x，是现在能拿到最大的一笔，改动只在一层的构造处。
2. 不要再指望内层：注意力 0.9 µs、`rms_norm` 9 µs、`silu` 10 µs，加起来不到一层的 0.5%。
3. 想再进一步只能减字节（f16 / 8-bit 量化）或加并行（多线程 / SIMD），两者都要单独一版，
   且会牵动数值口径。

`cmd/decodestep` 与 `cmd/mvbench` 都留在仓里，可复跑。

## [0.1.474] - 2027-01-01

### 性能 —— `einsum` 不再对已经连续的操作数白拷一遍：`scores` 15.1x、`attn @ v` 9.8x

0.1.473 把注意力收缩的内层改成了八列并行，实测只拿到 1.19x，当时归因于「`einsum` 每次
调用约 90 µs 的固定开销（spec 解析 / plan / 分配）」。**那个归因是错的**。用新增的
`cmd/einsumcost` 逐段测量同一台机器上的 `scores` 形状（97.6 µs 那次）：

| 段 | 单次 |
| --- | --- |
| 最小形状 `einsum`（全部固定成本：scan / plan / 分配 / track） | 4.6 µs |
| `q.contiguous()`（768 元素） | 1.5 µs |
| `k.contiguous()`（8448 元素） | 63.7 µs |
| 输出缓冲分配（176 元素） | 0.28 µs |

真凶是 `Tensor::contiguous()`：它是 `copy()` 的同义词，**不判断 `is_contiguous()`**，无条件
复制整块 buffer——而 `from_data` 内部还会再逐元素 `cast_value` 一遍，等于每次拷贝跑两遍、
分配两份。`einsum` 对**两个**操作数各调一次，于是 94 µs 的调用里 65 µs（69%）是纯 memcpy，
而真正的算术只有 0.006 µs。

修法只在调用点：先问 `is_contiguous()`，连续就直接用原张量。

- **交替 A/B**（同进程两份二进制、各 5 轮取最小，0.1.473 → 0.1.474）：`scores` 94.4 → 6.26 µs
  （**15.1x**）、`attn @ v` 92.4 → 9.44 µs（**9.8x**）。按 8 层 × 每层各一次折算，
  `scores + attn@v` 两桶从 **1.96 ms/token → 0.16 ms/token**。
- 这也解释了 0.1.473 的快路为什么只值 1.19x：它省的内层时间本来就不是主要部分。两个版本
  叠起来才有意义（`scores` 从 112.3 → 6.26 µs，**17.9x**）。
- 语义不变：`einsum` 的输出缓冲仍独立于输入，反向仍走原来的路径。判据 `ops` 580 → 582：
  ① 输出与输入不共享缓冲（写输出不改输入、前向不改写输入）；② 生产路径 == oracle ==
  「显式先 `contiguous()` 再算」三者逐位相等（第三者是修复前的实际输入形态）。全仓 native
  1905 → 1907。
- **定向破坏 2 处、1 杀**：① 右侧误用左侧操作数 → **15 杀**；② 把判断写反（连续时反而拷）
  → **0 杀**。第二处是刻意的记录：**纯开销改动无法被语义判据守**，它只能由交替 A/B 与成本
  分解来证明。所以本版的证据是数字，不是红绿。
- `cmd/einsumcost` 留在仓里（分解表可复跑）。

### 已知边界（下一版继续）

`Tensor::contiguous()` 本身仍是无条件复制，且对**真正非连续**的 strides 只拷数据、不按
strides 重排——本仓所有张量都是连续布局（`transpose` 之类都物化），所以这个缺陷至今没被
触发。改 `contiguous()` 本体（连续时返回 `self`、非连续时按 strides 重排）会碰到
`ops/contiguous_grad_sprint279_wbtest.mbt` 里「`contiguous()` 悄悄变成叶子」的既有约定，
需要单独一版先探清依赖，不在本版顺手改。

## [0.1.473] - 2027-01-01

### 性能 —— `einsum` 注意力收缩的八列并行：`scores` 与 `attn @ v` 两个方向，逐位不变

下游 `#10`（N-G15）在 decode 里最贵的两笔都是 `einsum`：`scores = einsum("bhqd,bhkd->bhqk")`
与 `out = einsum("bgrts,bgsd->bgrtd")`（`attn @ v`）。通用 sweep 对每个输出位置跑一条长度
等于收缩长的链，每步 2 次载入 : 1 次 FMA——一个 query 对 22 个 key 的 2.1k 次乘加，就是
22 条互不相干的短链。本版把它们改成**八列并行**：一个操作数行喂八个连续列，9 载入 :
8 FMA、八条独立链。

两个方向条件互补，互斥接管（`attn @ v` 上「逐行」那条必须拒绝，否则两套内层都会跑）：

| 方向 | 典型 spec | 条件 |
| --- | --- | --- |
| `einsum_sweep_last_axis_fast` | `bhqd,bhkd->bhqk` | 输出末轴只在 `b` 里，在 `b` 中步长 = 收缩长度（key 行连续） |
| `einsum_sweep_last_axis_cols_fast` | `bgrts,bgsd->bgrtd` | 输出末轴只在 `b` 里且步长 1，`b` 的收缩轴就是矩阵的**行**（步长 = 末轴长度） |

两者共同的前置：收缩轴只有一个、`a` 侧连续、末轴长度 ≥ 8、且 `want_grad == false`。

- **逐位不变，不是容差**：八列各自仍沿收缩轴**升序**累加，与 `einsum_contract` 的
  `rank == 1` 分支逐项相同；`atol = 0` 的既有对拍全部继续绿。这也是为什么反向路径完全不
  用动——快路只在不需要梯度时接管，需要梯度时仍走原来的通用 sweep。
- 交替 A/B（同进程、两份二进制、各 5 轮取最小）：`scores` 111.0 → 97.6 µs（**1.14x**）、
  `attn @ v` 114.8 → 93.7 µs（**1.23x**），两桶合计约 **1.19x**。`cmd/einsumbench` 仍在仓里。
- 判据 `ops` 577 → 580（+3，含把 `scores` 路由补齐到第 4 条），全仓 native 1898 → 1905：
  - **路由**：直接构造 `EinsumPlan` 调私函数，钉「该接管的接管、不该拒绝的拒绝」，并钉住
    两条快路在 `attn @ v` 形状上互斥；
  - **逐位**：生产路径 vs `reference=true` 的 oracle vs 朴素三重循环，覆盖 `d = 16`（两组、
    无尾巴）、`d = 13`（一组 + 5 列尾巴）、`n_s = 1`（收缩长度 1）；
  - **反向**：梯度与 oracle 逐位相同，钉住「快路不许碰 `want_grad == true`」。
- 定向破坏 3 处、**3 杀**：① 放宽 `b_cs[0] != d` → 路由用例红；② 内核第 7 列读成第 8 列 →
  数值用例红；③ 放宽 `b_os[last] != 1` → 路由用例红。

### 已知边界（下一版的头号线索，不在本版收口）

`einsum` 每次调用有约 **90 µs 的固定开销**（spec 解析、`EinsumPlan` 与输出分配、autograd
节点建立）。`scores` 形状纯算术只有 16.9k MAC，97.6 µs 意味着 ~0.17 GFLOP/s，而小形状
`matmul` 有 5.4 GFLOP/s——三条数量级的差不是内核能补的。按 8 层 × 每层 4 次调用折算，
约 **2.9 ms/token** 花在固定开销上，比本版的内核收益更大；下一版从这条入手，而不是继续
抠内层。

## [0.1.472] - 2027-01-01

### 功能 —— f32 权重通路接进模型层：`nn.F32Linear`，权重不进 `parameters()`

0.1.469 的 f32 权重只能直接调 `@ops.linear_transposed_f32`，模型层拿不到：`Linear` 的权重是
`Tensor`（`Array[Double]`，8 字节/元素，在 `parameters()` 里），而 `F32Weight` 不是 `Tensor`——
`Module::parameters` 的类型是 `Array[@tensor.Tensor]`，硬塞就要在 `Tensor` 里换存贮容器（跨全仓的
口径变更）。所以本版加的是**一层**，不是给 `Linear` 加开关：

```moonbit
let infer = @nn.F32Linear::from_linear(trained_linear)   // 或 F32Linear::new(weight, bias~)
let y = infer.apply(x)                                    // 形状与 Linear 完全一致
```

- 形状规则逐条对齐 `Linear::apply`（同样 reshape 成 `[-1, in]`、算完再 reshape 回去），所以
  `[B, T, C] -> [B, T, out]` 与 `[B, C] -> [B, out]` 都对；替换层只改构造那一行。
- `parameters()` **只含 bias**：权重是常量存贮，`count_parameters` / `zeros_grad` / 优化器都不该
  看见它；`parameter_names()` 与之对齐（`["bias"]`，无 bias 时为空）。
- 精度口径沿用 0.1.469：权重只在建层那一次按 f32 舍入，累加全程 f32；`in = 768` 时与 f64 路径
  相对差 ~1e-6。**不是逐位**——这是 f32 累加的固有差，别把这一层当作 `Linear` 的等价替换。
- 两个边界都是**显式拒绝**而不是静默退化：`x.requires_grad` 且梯度启用 →
  `linear_transposed_f32 needs a detached input`；bias 长度不对 → 构造期 `F32Linear bias must be [out]`。
- `from_linear` 之后两层**不共享存贮**：改原层的权重不会反映到 f32 层（刻意的，否则「改了权重却
  不变」会变成一个谜）。
- 判据：`nn` 274 → 280（+6）、全仓 native 1892 → 1898（+6），全绿。新增
  `nn/f32_linear_sprint319_wbtest.mbt` 六条：f32 可精确网格上**与 f64 路径逐位相同**（证明 nn 层
  没有多舍入一次）、一般权重相对 5e-6、rank-3 形状一致、参数表只含 bias、需要梯度的输入被拒、
  bias 长度在构造期报 + 字节数确为 4 字节/元素。
- 定向破坏 2 处，**2 杀 / 3 杀**：① `from_linear` 把 bias 丢掉 → 2 条红（相对差 + 参数表）；
  ② `out_shape` 末轴写成 `in_features` → 3 条红（`cannot reshape [1, 24] into [1, 16]` 等）。
- 下游该改的一行：把推理路径上「每 token 读 8 字节/元素权重」的那个 `Linear` 换成
  `F32Linear::from_linear`，其它不变；训练仍用 `Linear`。

## [0.1.471] - 2027-01-01

### 性能 —— 小行数 `matmul` 两行共享一遍权重读：同进程交替 A/B 1.01–1.18x，逐位不变

`m <= 64` 的 `matmul` 一直走「每行各跑一遍 `matvec_into`」：`m` 行就把整块权重读 `m` 遍，
内层一步是「8 次权重读 : 8 次 FMA + 1 次输出读改写」。本版加 `matvec_pair_into`，把同一遍
8 次权重读摊给两行（两个输入标量在寄存器里），比值变成「10 次读 : 16 次 FMA」，流量也减半。
`m` 为奇数时末尾剩一行回落 `matvec_into`。

**为什么可以放心换路由**：每个输出仍然保留自己的 `p` 升序单链（每 8 步一块、块内左到右
`out + v0*b0 + v1*b1 + ... + v7*b7`），与 `matvec_into` 求值的表达式逐项相同，所以这一版的结果
与上一版**逐位相同**，`atol = 0` 的既有对拍不需要放松。

- 同进程交替 A/B（`k = n = 768`，native release，两份二进制交替各跑 4 轮、每份取最小，µs）：

| m | 逐行（0.1.470） | 两行一组（本版） | 比值 |
|---|---|---|---|
| 2 | 258 | 245 | 1.05 |
| 4 | 507 | 487 | 1.04 |
| 8 | 1065 | 958 | 1.11 |
| 16 | 2402 | 2030 | 1.18 |
| 32 | 4135 | 3898 | 1.06 |
| 64 | 8667 | 8623 | 1.01 |

**绝对值不可复现**：同一份代码在半小时内 `m = 64` 录到 7174 / 7860 / 7778 / 8623 / 8667 µs，
跨进程比出来的「1.27x」在交替 A/B 下只剩 1.01x。所以上表只用于同轮比较，不作跨日承诺。

- **天花板在哪**：有效算力在 10.5 GFLOP/s 上下几乎不随 `m` 变（0.1.471 第一轮否证时记录
  8.3→10.5 GFLOP/s 也平），说明这条路的约束既不是字节数、也不全是载入端口，而是**每个输出
  元素那条串行加法链**：块内 8 次加法互相依赖（每次 `+` 要等上一次），8 个 FMA 只摊到一次
  FMA 延迟。要把这一项拿掉只有「多个独立累加器」（`p` 方向 2 链或 4 链展开），而那种展开会改
  舍入顺序、`atol = 0` 的对拍会红——留作下一版单独立口径，不塞进这一版。
- 判据：`ops` 569 → 573（+4）、全仓 native 1888 → 1892（+4），全绿。
  新增 `ops/matmul_pair_rows_sprint318_wbtest.mbt` 四条，全部 `atol = 0`，同时钉住两件事：
  两行路线 == 逐行路线（`matvec_into` 作参照）与逐行路线 == 朴素 `p` 升序求和。覆盖 `m` 偶/奇、
  `k` 有余数（8 步块 + 尾块）、`k < 8`、`k = 8` 恰好一块、`n` 奇数、以及批量路
  `[batch, m, k] @ [k, n]`。
- 定向破坏 2 处，**37 杀 / 33 杀**：① 把 `matvec_pair_into` 的 `o1 = o_off + n` 改成 `o_off`
  （两行写同一个位置）→ ops 37 条红；② 尾循环里第二行改回用 `v * w`（把两行的标量接错）→
  ops 33 条红，新增四条里至少三条红（`m` 奇数的尾行、`k` 不足一块、批量路）。
- 新增 `cmd/mmbench`：`k = n = 768`、`m ∈ {2..64}` 的可复跑基准（同一份二进制可交替比两份源）。
- 下游该改的一行：没有。前向数值与 0.1.470 逐位相同，只是更快。

## [0.1.470] - 2027-01-01

### 判据 —— 4-D 掩码的 `1 × 1` 广播从「放开过」变成「与物化逐位相同」

下游 `#16`（N-G18）报的是 `scaled_dot_product_attention_4d` 拒收 `[1, 1, 16, 16]`：

```
ShapeMismatch: attention mask shape [1, 1, 16, 16] must be [1, 8, 16, 16]
reshape([1, 8, 16, 16]) → cannot reshape [16, 16] into [1, 8, 16, 16]
```

调用方因此只能自己物化 `nh` 份掩码（8× 内存 + 8× 拷贝）。`1` 的广播在 0.1.466（batch / head 轴）与 0.1.467（`H_kv` 头组）已经放开，但当时只判「不报错」，没有一条用例把「广播的结果与物化成 `nh` 份的结果」逐位对上——于是下游照旧按「必须物化」写代码，也就照旧付了那 8 份。

本版补的是这条判据本身：`[1, 1, T, S]`、`[1, H, T, S]`（`b > 1` 时广播 batch 轴）以及 `[1, 1, T, S]` BOOL 掩码叠因果，四例都与「先物化 `b·H` 份、再原样传进去」**逐位相同**（`atol = 0`，不是容差）。

- 新增 `ops/attention_mask_broadcast_sprint316_wbtest.mbt`（4 条）：head 轴 `1` 广播、batch 轴 `1` 广播（`b = 2`）、两轴同时 `1`、`[1,1,T,S]` BOOL 全 keep 叠 `causal=true`（与「不给掩码 + causal」逐位相同，证明 BOOL 与因果的叠加顺序没被广播路径改掉）。
- 判据：`ops` 565 → 569（+4）、全仓 native 1884 → 1888（+4），全绿。定向破坏 1 处 **4 杀**：把 `sdpa_4d_mask_head_source` 的 `h / (heads / kv_heads)` 改成 `h`（`H_kv` 头组这条分支退化成每头各取一块）→ `attention_mask_kv_group_sprint313_wbtest.mbt` 四条红（`narrow [2, 3) out of range for size 2`，prefill / decode 融合 / 梯度 / BOOL 全行拒绝四路各一）。**新增的四条在这处破坏下是绿的**——它们只走 `m_heads == 1` 与 `m_heads == heads` 两条分支，这正好说明广播与头组是两件事，各自的判据不能互相代替。
- 下游该改的一行：掩码传 `[1, 1, T, S]`（GQA 想按 KV 组不同，传 `[1, H_kv, T, S]`），不要再自己 `repeat` 成 `nh` 份。
- **`#16` 的另一半仍开着**：端到端 prefill 慢 130 ms 不是掩码物化造成的——`causal=true` 时融合路径（`sdpa_fused_core`）根本不建掩码，因果在循环条件里判掉。真正的嫌疑是那份集成跑进了 `needs_grad` 的组合路径（任何输入 `requires_grad` 或有梯度的掩码都切走融合路），需要下游用 `no_grad` 复核一次再定。

## [0.1.469] - 2027-01-01

### 性能 —— decode 投影多了一条 f32 权重通路：同轮比值 1.25–2.11x，均值 1.56x

`linear_transposed` 在 release 下已跑到 20.75 GB/s（同文件注释记的流式上限 24.7 GB/s），带宽这条路上还能省的一档只剩「少搬一半字节」：minimind-3 的 lm_head 是 `[6400, 768]`，f64 权重 39.3 MB、f32 只要 19.7 MB。本版把这一步单独做成 f32 通路，其余算子照旧 f64——这是一次**存贮层的局部改造，不是全库口径变更**（`Tensor.data` 仍是 `Array[Double]`，1800 多条既有用例一位没动）。

量出来的结论比「少一半字节」更具体：**收益不在存贮宽度，在累加宽度**。同一形状、同一轮内三档对照（`cmd/f32wbench`，release，测完即删）：

- f32 存贮 + f64 累加（每个元素先 `to_double`）→ 每轮比值 0.54–2.74、均值 1.51：**没有兑现**。省下的一半字节被「一次转换 + 一次 8 字节乘法」按元素吃回去。
- f32 存贮 + f32 累加（`Float` 八路累加器）→ 12 轮全部 > 1.25、均值 1.56、最好 2.11（局部免摊平变体为全部 > 1.45、均值 2.00）。

- 新增 `ops/f32_weight.mbt`：`F32Weight{rows, cols, data: Array[Float]}` + `from_tensor` / `to_tensor` / `rows` / `cols` / `numel` / `bytes`，以及 `linear_transposed_f32(x, weight, bias)`。内核八行一组、`Float` 累加、写回才 `to_double`；输入每次调用摊平一份 f32（`rows × k`，比输出缓冲小）。不进图、不接反向：`x.requires_grad` 时抛 `linear_transposed_f32 needs a detached input: an f32 weight has no gradient`，而不是静默断链。bias 与 dtype/device 校验沿用 `linear_transposed` 同一套消息。
- 精度：权重只在 `from_tensor` 那次按 f32 舍入，累加全程 f32。`in=64` 实测相对 1.06e-6（绝对 6e-7）；权重取 0.125 网格（f32 精确）时与 f64 路径**逐位相同**。
- 新增 `ops/f32_weight_wbtest.mbt`（8 条）：逐位相同、一般权重 2e-6、`bytes == 19_660_800` 对 f64 `39_321_600`、`[2,3,8]` 只换最后一维、`rows 33..64` 无回退缺口（与手写双循环对拍，`linear_transposed` 在这一档会回退到 `matmul(x, w.t())`，f32 路没有回退分支，必须自己测）、bias 在乘加之后、四种拒绝消息逐字、`to_tensor` 往返保留 f32 值。
- 判据：`ops` 557 → 565（+8）、全仓 native 1876 → 1884（+8）。定向破坏 1 处 **4 杀**：把 `linear_row_f32_into` 第一路累加器的 `* v` 去掉（`a0 = a0 + wd.unsafe_get(w0 + p)`）→ 数值四条同时红（逐位相同 / `rows 33..64` 手写对拍 / bias / 一般权重），`0.5 != 1` 等；回滚后 565/565 全绿。

## [0.1.468] - 2026-12-31

### 性能 —— `sum_dim` / `norm` 的输出槽位改由里程表增量维护：热路径快 14–33x

0.1.455–0.465 的里程表系列之后，`ops/reduce.mbt::sum_dim` 与 `ops/norm_p.mbt::norm` 仍对每个输入元素调用 `coords_of(flat, shape, strides)`：每个元素分配一个 `rank` 长的 `Array[Int32]`，每条轴做一次除法与取模，再按 `keepdim` 与否把坐标乘 `out_strides` 加权求和得到输出槽位 `o`。本版把两处改成输出偏移里程表：一次性算 `delta[k]`（归约轴 `k == d` 为 `0`，其余轴映射到 `out_strides[ok]`，`ok` 在 `keepdim` 时是 `k`、否则是 `k < d ? k : k - 1`）与全零 `coords` 数组，逐元素只维护 `o`；`flat` 前进时右侧轴进位 `o += delta[k]`，回绕时 `coords[k] = 0; o -= (shape[k] - 1) * delta[k]` 并向左继续进位。前向按 `flat` 升序累加的顺序、写入 `out_map` 的槽位都与旧映射逐位相同；`norm` 的 NaN 行、全零行、`p = 1` / `p = 2` / 一般有限 `p` / `p = inf` 并列均分（`share`）与反向闭包逻辑未改。公开签名未变，结果与梯度逐位不变。

- 新增 `ops/reduce_odometer_sprint314_wbtest.mbt`（3 条）：以 `coords_of` 旧映射为参照，对 `sum_dim` 在 `[5]`、`[3,4]`、`[2,3,4]`、`[2,3,2,4]`、`[2,2,3,2,2]`、`[1,3,1,4]`、`[3,0,4]`、`[0]`、`[2,0]` 全部合法轴 × `keepdim` 真假做前向逐位对拍，并用非均匀上游权重验证梯度 `g[flat] == weights[out_map[flat]]`；对 `norm` 在 3 组形状 × 4 种数据（一般值 / 含 NaN / 造全零行 / `p = inf` 并列）× 全部轴 × `keepdim` 真假 × `p ∈ {1, 2, 3, inf}` 与旧映射参考实现的前向及带权梯度逐位相同（NaN 按同槽位两边都是 NaN 计相同）；另用三重手写循环钉住 `[2,3,4]` 归约 `dim=1` 的行主序槽位与 `keepdim=true` 同槽值。
- 新增 `cmd/reducebench`（同进程保留 `coords_of` 旧路由，先比 `mismatches` 再计时；5 轮 × 10 次取最快，2026-12-31 native release 连续 3 次，8 组配置每次 `mismatches=0`，数字写入 `docs/benchmarks.md`）：`sum_dim` 加速 19.80–33.36×，`norm(p=2)` 加速 14.07–20.46×；最热的 `[512,768] dim=1, keepdim=false` 上 `sum_dim` 34.73–36.11 ms → 1.55–1.71 ms（20.33–23.26×），`norm(p=2)` 33.30–37.61 ms → 2.23–2.63 ms（14.23–15.52×）。
- 判据：`ops` 617 → 620（+3）、全仓 native 1873 → 1876（+3）。定向破坏 2 处 2 杀：`sum_dim` 的 `delta[k] = out_strides[ok]` 改成 `1` → 2 条红（手写行主序对拍 `3 != 2.5` 等）；`norm` 同样改 `delta[k] = 1` → 2 条红（`4.0620… != 3.0413…` 等）。破坏后均已回滚并复跑 `ops` 620/620 绿。
## [0.1.467] - 2026-12-31

### 修复 —— `scaled_dot_product_attention_4d` 的 4-D 掩码在 GQA 下接受 `H_kv` 头轴：一个 KV 组共享一块掩码

0.1.466 放开了 4-D 掩码的 batch 轴与 head 轴广播（`1` 或实际长度），但 head 轴只有 `1` 或 `H` 两档：分组查询注意力（`H_kv < H`）里若想让每个 KV 组的查询头共享一块掩码（按 KV 头的滑窗 / 分块模式），`[B, H_kv, T, S]` 仍被 `ShapeMismatch` 拒绝，只能先把掩码沿 head 轴 `repeat` 成 `[B, H, T, S]`（`H / H_kv` 倍内存与拷贝）。本版让 head 轴再接受 `H_kv`：第 `kv` 块由查询头 `kv * (H / H_kv) .. kv * (H / H_kv) + H / H_kv - 1` 共享，与 KV 切片的 `h / n_rep` 分组是同一个映射；`H_kv == H`（MHA）时该档等于 `H`、`H_kv == 1` 时等于 `1`，这两种配置的规则与 0.1.466 完全一致。

三条执行路仍共用 `sdpa_4d_mask_block_offset`：新增 `sdpa_4d_mask_head_source(m_heads, h, heads, kv_heads)` 决定源 head 下标（`1 → 0`、`H → h`、`H_kv → h / (H / H_kv)`）；组合路按它 `narrow` 取块，decode 融合路（`T = 1`）与 prefill 融合路（`T > 1`，含逐头 BOOL 空行检查）按它算块基址读数。拒绝文案的 head 槽随之写成 `... [B or 1, H or H_kv or 1, T, S]`（GQA 时，例如 `... must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]`）；MHA 或 `H_kv == 1` 时仍是 `H or 1`。rank-2 `[T, S]`、`[1, 1, T, S]` / `[B, 1, T, S]` / `[1, H, T, S]` / `[B, H, T, S]` 的语义与秩 3 文案不变；`[1, H_kv, T, S]`（batch 广播 + KV 组）也接受。公开签名未变。

- 新增 `ops/attention_mask_kv_group_sprint313_wbtest.mbt`（5 条）：`[1, H_kv, T, S]` / `[B, H_kv, T, S]` × BOOL / F64 偏置 / F32 偏置 × `causal` 真假，在组合路、prefill 融合路与 decode 融合路上与展开成 `[B, H, T, S]` 的参照逐位相同（`H = 4, H_kv = 2`）；`H_kv == H` 的 MHA 对照仍逐头；KV 组加性掩码的梯度按组累加与物化参照差 `< 1e-11`；head 轴既非 `1` 又非 `H` 也非 `H_kv`（`3`）、batch 错位、`T` 错位在两条路被同一句 `must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]` 拒绝，MHA / `H_kv = 1` 的文案仍是 `H or 1`；KV 组 1 的第 1 行整行零在组合路与 prefill 融合路报 `attention mask leaves query row 1 with no key`，decode 全零组报 row 0，对照组放开时三条路结果相同。
- 顺带把 0.1.466 的 `ops/attention_mask_broadcast_sprint312_wbtest.mbt` 拒绝用例里的 `[1, 2, 3, 4]`（`H = 4, H_kv = 2`，本版起它是合法 KV 组掩码）换成 `[1, 3, 3, 4]`，四条文案的 head 槽同步为 `4 or 2 or 1`。
- 判据：`ops` 617/617、全仓 native 1873/1873（0.1.466 后 1868，本轮 +5）；定向破坏 4 处 4 杀（组映射退化成查询头号 → 4 条红；组映射改成交错取模 → 3 条红；校验拿掉 `H_kv` → 4 条红；组合路退回旧的 `i % heads` → 4 条红）。

## [0.1.466] - 2026-12-31

### 修复 —— `scaled_dot_product_attention_4d` 的 4-D 掩码支持 batch / head 轴广播：`[1, 1, T, S]` 不再被拒

入站 issue #16（下游 moonmind / N-G18）报的硬限制：`mask` 必须恰好是 `[B, H, T, S]`，传 `[1, 1, 16, 16]` 直接 `ShapeMismatch: attention mask shape [1, 1, 16, 16] must be [1, 8, 16, 16]`，而 `reshape` 不能广播扩容，调用方想给共享掩码只能先物化 `H` 份（8× 内存 + 8× 拷贝）。本版允许 4-D 掩码的 batch 轴与 head 轴各自取 `1` 或等于实际长度：`[1, 1, T, S]`、`[B, 1, T, S]`、`[1, H, T, S]` 与 `[B, H, T, S]` 都接受，取 `1` 的轴广播到全部 batch / head；其他组合仍按原名拒绝（完整文案形如 `attention mask shape [1, 2, 3, 4] must be [3, 4] or [2 or 1, 4 or 1, 3, 4]`）。rank-2 `[T, S]` 的语义与秩 3 的拒绝文案不变。

三条执行路共用同一个块偏移规则 `sdpa_4d_mask_block_offset`（按掩码自身的 head 轴长度做步长，取 `1` 的轴偏移恒为 0）：组合路（带梯度/训练）按广播后的下标 `narrow` 取块；decode 融合路（`T = 1`）与 prefill 融合路（`T > 1`）直接按块基址读掩码数据。加性偏置与 `BOOL` 两种掩码都生效；`BOOL` 整行屏蔽的拒绝仍按行号报 `attention mask leaves query row <row> with no key`。对广播掩码求梯度时，梯度沿广播轴累加回原来的形状（与先物化再按轴求和的对照在 `1e-11` 内一致）。公开签名未变。

- 新增 `ops/attention_mask_broadcast_sprint312_wbtest.mbt`（5 条）：4 种形状 × BOOL / F64 / F32 偏置 × `causal` 真假，在组合路、prefill 融合路与 decode 融合路上与物化后的 `[B, H, T, S]` 掩码逐位相同；广播掩码的梯度沿 batch/head 累加与物化对照一致；非 `1` 又不等长的 batch/head 轴、错位的 `T`/`S`、秩 3 掩码的拒绝文案逐字钉住；整行屏蔽的广播 BOOL 掩码在三条路上都报原行号。
- 判据：`ops` 612/612、全仓 native 1868/1868（0.1.465 后 1863，本轮 +5）。

边界说明：issue #16 的另一半是端到端 prefill 慢 ~130 ms 的怀疑（causal 掩码每次调用重新物化、VJP 图登记、输出 `permute` + `reshape` 物化）。本仓核对：无梯度推理走 `sdpa_4d_prefill_fused`，它不构造 `[B, H, T, S]` 掩码张量（`causal` 是块内分支判定），因此「每次调用重新物化掩码」在无梯度 prefill 路上不成立；余下两条与下游 `attention_cached` 的调用方式（是否带梯度、随后是否 `permute` + `reshape`）有关，需下游用真实权重与自身 `cmd/prof` 复测，本仓不据此宣称端到端提速。

## [0.1.465] - 2026-12-31

### 性能 —— `einsum` 不再逐元素分解坐标：注意力 `scores` / `attn@v` 单次快 29~31x（采纳 PR #12）

`einsum` 每算一个输出位置就 `einsum_decompose` 一次（分配一个坐标数组），每算一个收缩项
再分配一次，并对每个标签线性扫一遍位置——于是「8.4k MAC 的一次注意力收缩」要付上万次数组
分配和几十万次字符比较。算术只有 0.1 MFLOP，差额全在这里。

新走法把「每个标签在两个操作数里的步长」一次性算好，之后只做进位（odometer）。收缩轴只有
一个时（矩阵乘、`bgrtd,bgsd->bgrts`、`bgrts,bgsd->bgrtd` 都是）走定步长内层循环并用
`unsafe_get`/`unsafe_set` 去掉越界检查，多轴才进位。累加顺序与参考实现逐项相同（输出位置
升序、收缩项升序），所以结果**逐位相同**，不是「接近」：`ops/einsum_sweep_wbtest.mbt` 在
10 组形状上做 `atol=0, rtol=0` 对拍（前向与两侧梯度）。参考实现只留作测试 oracle，
入口是 `einsum_impl(..., reference=true)`；公开的 `einsum` 签名未变。

同一台机器（native，20 次取最快，形状 = minimind-3 解码稳态 `B=1 / n_kv=4 / n_rep=2 / hd=96 / S=22 / t=1`）：

| 形状 | 0.1.464 | 0.1.465 | 倍数 |
|---|---|---|---|
| `bgrtd,bgsd->bgrts`，`[1,4,2,1,96]×[1,4,22,96]` | 9572 us | 330 us | 29.0x |
| `bgrts,bgsd->bgrtd`，`[1,4,2,1,22]×[1,4,22,96]` | 12002 us | 391 us | 30.7x |

按 8 层各一次折算：`scores` + `attn@v` 两个桶 172.6 → **5.77 ms/token**（该桶还含
`mul_scalar` / `reshape` / `permute`，下游要按自己的 `cmd/prof` 实测）。bench：`cmd/einsumbench`。

定向破坏 5 处：输出进位判界 `<` 改 `<=`、进位回卷少减一圈、多轴梯度两侧对调、单轴梯度一枚
对调 —— 4 处当场杀；**「单收缩轴步长写死成 1」存活**，因为原用例里 a 的收缩轴全是末轴
（步长恰好 1）。补 `jk,jk->k` 与 `jk,kj->k` 两条（a 的收缩轴步长 4 / b 的步长 3）后 5 处 5 杀。

判据：`ops` 544/544、全仓 1862/1862 与 1863/1863（两个 target）。

## [0.1.464] - 2026-12-31

### 性能 —— `gather` 非末轴分支改全秩坐标里程表

`ops.gather` 的 `dim != rank - 1` 分支（例如按行轴 `dim=0` 取表）此前对每个输出元素、每条轴重算 `flat / out_strides[k] % out_shape[k]`（每轴两次除法），而且 `k == dim` 的判定也夹在轴循环里逐元素重复。本版改成全秩坐标里程表：一次分配 `walk_coords`，`base` 维护除 `dim` 外所有轴的源偏移贡献，最右轴前进一步 `base += in_strides[k]`（`k == dim` 时不动 `base`），回绕时坐标归零、`base -= (out_shape[k] - 1) * in_strides[k]` 并向左进位；`dim` 轴的偏移仍完全来自 `selector[flat] * dim_stride`。扫描仍是 `flat` 升序，所以多条非法下标同时存在时先报哪一条（行主序第一个）与旧路由相同。

- 末轴 slab 路径、`offsets` 一次解析反向复用、输出形状/dtype/device、`-1` 负轴解析、零长索引或零长输入轴、重复下标的梯度累加，以及全部拒绝文案（标量 / 秩不等 / 非 `dim` 轴过宽 / 坏轴 / 非整数 / 越界 / `inf` / 零长 `dim`）均不变。
- 新增 `ops/gather_odometer_sprint309_wbtest.mbt`（2 条）：rank 1–5 覆盖各非末轴（含 rank 5 进位、size-1 轴、零长 `[2,0,3]`/`[0,4]` 索引、重复下标）与旧逐轴除法路由逐位对拍前向与梯度；另有手算行主序位置用例（含回绕进位）与「首个非法元素在下标升序中的位置」拒绝顺序用例。
- 同进程 A/B（`cmd/gatherbench`，native release，best-of-5×20，连续 3 次）：九组配置 1.14–2.00×，每次 `mismatches=0`。

## [0.1.463] - 2026-12-31

### 新增 —— `ops.tril` / `ops.triu`：组合已有的带判据，而不是再写一遍

```moonbit
let lower = @ops.tril(scores)                    // j <= i
let upper = @ops.triu(scores, diagonal=1)        // j >= i + 1
let band  = @ops.tril(scores, diagonal=2)        // 带宽 3
```

末两轴是行列、前面的轴是批，`[B, T, S]` 的分数张量逐批各自取带；`diagonal` 收任何 `Int32`
（越过远角即全留/全删，与 PyTorch 一致，调用方不必先 clamp）；dtype 跟随输入，`BOOL` / `I32` /
`F64` 的零都是同 dtype 的零，不经过浮点字面量。

第一版把它们写成融合内核，把 `j - i <= d` 又实现了一遍——那正是 0.1.461 刚处理过的
「一条规则两个主人」：`tril_mask` 已经拥有这条判据。改成组合后：

- `tril = select(tril_mask(t, d), t, zeros_like(t))`，
  `triu = select(tril_mask(t, d - 1), zeros_like(t), t)`；
- 反向由 `select` 的 VJP 给出，带外因此是**结构零**（入梯度不回流），不必手写 VJP；
- `triu` 的 `d - 1` 是唯一的 `Int32` 陷阱：`d == Int32::min` 会回绕成语义相反的 `Int32::max`，
  于是最小值保持原值不减，`triu(x, Int32::min)` 仍然返回全部 `x`；
- 代价明说：同形布尔掩码 + 零缓冲，读 `t` 三趟。

顺带修掉 `tril_mask` 自身两处真缺陷（同一次提交）：末轴为 0 时旧实现用
`numel / (rows * cols)` 算批数，`[2, 0]` 直接除零 panic；`rows * cols` 是 `Int32` 乘积，
`[65536, 65536]` 回绕成 0，掩码会静默变成「全零且形状合法」。现在按扁平下标算 `(r, c)`，
平面尺寸与带判据都在 `Int64`，空平面下循环不进，没有除数可除。

口径：`tril(x) + triu(x)` **不是** `x`（`j == i + d` 那条被两边都留），
`tril(x, d) + triu(x, d + 1)` 才是。

### 修复 —— 变更日志与错误表里各有一处重复段落

0.1.461 的变基把两个文件写重了，检查脚本不看重复，于是「版本块出现两次」一直绿着：

- `CHANGELOG.md`：`## [0.1.462]` 与 `## [0.1.461]` 两块各出现两次（逐字相同，66 行），
  版本顺序因此不单调（462、461、460、462、461）；
- `docs/errors.md`：0.1.461 的 5 条 `rms_norm` 行出现三遍（15 行），读者按报错搜到同一句三份。

两处都按「同一消息/同一版本只留第一处」删重复，内容一字未改。

判据：`ops` 541/541、全仓 1859/1859（wasm-gc）与 1860/1860（native）；两个 target 的
`check --deny-warn` 都干净；定向破坏 7 处 7 杀——其中「去掉空平面守卫」首轮存活，说明该守卫在
扁平下标写法下已是死代码，已删除，并用「旧 body 回填」的变异复现了原始 `RuntimeError: divide by zero`。

## [0.1.462] - 2026-12-31

### 性能 —— `nonzero` 两趟扫描改坐标里程表

`ops.nonzero` 前向要做两份事：第一趟数非零个数（结果形状的第一维），第二趟把非零位置的行主序坐标写进 `[count, rank]`。旧实现在两趟里都对每个元素、每条轴重算 `flat / logical[k] % shape[k]`（每轴两次除法，两趟共四遍）。本版把两趟都改成坐标里程表：最右轴前进让源偏移 `src` 加 `in_strides[k]`、坐标加一；回绕时坐标归零、`src` 减去 `(dim - 1) * in_strides[k]` 并向左进位，摊还每元素 O(1) 而不是 O(rank)。

- 读 `t.data` 仍走 `src = Σ coord[k] * in_strides[k]` 的跨步读法，按逻辑坐标输出行主序坐标；输出形状 `[count, rank]`、`NaN` 计非零、`-0.0` 计零、`count == 0` 的 `[0, rank]` 形状与标量拒绝文案均不变。
- 新增 `ops/nonzero_odometer_sprint307_wbtest.mbt`（2 条）：rank 1–5 多形状（含 size-1 轴、零长 `[2,0,3]`/`[0]`/`[3,0]`/`[0,2,0]`）及全零/全非零/转置/`narrow`/`expand` 与旧除法路由逐位对拍；另有直接坐标期望用例钉住行主序顺序。
- 同进程 A/B（`cmd/nonzerobench`，native release，best-of-5×20，连续 3 次）：七组配置 1.51–2.22×，每次 `mismatches=0`。
## [0.1.461] - 2026-12-31

### 新增 —— `ops.rms_norm`：组合型算子的「逐位等价融合路」

```moonbit
let y = @ops.rms_norm(x, weight, eps=1.0e-6)   // y = x / sqrt(mean(x²) + eps) * weight
```

RMSNorm 一直靠调用方自己拼：`mul → mean_dim → add_scalar → sqrt → div → mul`。组合是对的，
但每次分配六个与输入同形的中间张量，而解码循环里归一化每 token 要跑 8–32 次（每层一次，
q/k 归一化再一次）。本版把它收成一个算子，并按「是否需要图」分两条路：

- **需要梯度**：走上面那六步组合，反向继续由自动微分传播，不手写内核；
- **不需要梯度**：一趟读 `x`、写一个输出缓冲，逐位等于组合式。

「逐位」是硬约束，不是形容词：融合路沿用组合式的每一个取整点（`x*x` 各自取整、
`sum_dim` 对整张量 f64 累加结果取整一次、`/d`、`+eps`、`sqrt`、`x/denom`、`*weight`）
与升序累加顺序。`ops/rms_norm_wbtest.mbt` 用 `atol = 0` 对五组形状（含 `[1, 1, 768]`
的解码形状与 `d = 1`）逐元素比对；第一版漏了「和先取整一次」，在 `[1, 2, 4, 6]` 上差
一个 f32 ulp，这条用例就是为它写的。

**入口守卫只有一份。** 两条路的「合法输入集合」必须相同，否则同一个调用会看「要不要
梯度」而成功或失败。这不是假设，是探测出来的：合入前用探针逐一对比两条路，抓到三处
分歧 ——

| 输入 | 组合路径 | 修前融合路径 |
|---|---|---|
| `BOOL` / `I32` 输入 | `InvalidArgument: mul on a bool tensor is not defined…` | 静默返回 0/1 量级的值 |
| `F32` 输入 × `F64` 权重 | `DTypeMismatch: operands have different dtypes: f32 vs f64` | 静默把乘积 cast 回 f32 |
| 长度对、形状为 `[d, 1]` 的权重 | 广播到**行**上（另一层的意思） | 按行读 `wd[j]`（元素级） |

于是三条守卫落在 `ops.rms_norm` 自己的入口上：非浮点输入拒、权重 dtype 与输入不一致
拒、权重形状必须是 `[d]` 或 `[1, d]`（`[d, 1]` 拒，并写明两种合法形状）。`numel` 不再
是判据 —— 三个形状的 `numel` 都等于 `d`。

### 变更 —— `RMSNorm` 的内核只剩一份

`nn/rmsnorm_fused.mbt`（0.1.446 的私有融合路）删除，`RMSNorm::apply` 直接调
`ops.rms_norm`：同一个取整序列此前有**两份实现**、两份「逐位等价」声明，改一处忘了另一处
就会悄悄分开。`apply` 只保留两个属于本层形状契约的检查（秩 ≥ 1、末轴等于 `dim`），
错误文案仍点 `RMSNorm` 的名字。

`no_grad` 作用域里即使入参 `requires_grad=true` 也不建图，因此走融合路（此前 `nn` 的判据
也是这样，现在收进 op 里判一次）。

### 实测

`moon run cmd/rmsnormbench --target native --release`（best of 5 × 20 iterations，
`mismatches = 0`，即融合路与组合式逐位相同）：

| 形态 | 组合式 | 融合路 | 倍数 |
|---|---|---|---|
| rows=1, d=768 | 0.0546 ms | **0.0041 ms** | 13.4× |
| rows=8, d=768 | 0.480 ms | **0.0573 ms** | 8.4× |
| rows=64, d=768 | 3.45 ms | **0.226 ms** | 15.3× |
| rows=2, d=2048 | 0.318 ms | **0.0417 ms** | 7.6× |

### 测试

`ops` 524/524（新增 6 条：五形状逐位对拍、全 1 权重、梯度落两侧、七条拒绝 + 三条守卫、
`[1, d]` 与 `[d]` 等价、转置输入）、`nn` 274/274（s291 的六条融合路用例一条未改即通过，
因为内核逐位相同）、全仓 **1840/1840**。定向破坏 7 处，6 杀；M7（去掉 `!is_contiguous()`
回退）判**等价变异**：`Tensor` 的 `strides` 按构造成分恒等于 `contiguous_strides(shape)`
（`tensor/tensor.mbt:4-6` 的结构体注释与 `transpose`/`permute` 的探针都是这个结论），
那条分支在当前张量模型下不可达。

## [0.1.460] - 2026-12-31

### 性能 —— `stack` / `index_select` / `topk` 索引映射与 `permute_data` 非 rank-2 回退改坐标里程表

继 0.1.455–0.1.457（广播族与索引拷贝类）与 0.1.459（`pad` 行游走）之后，`ops` 与 `tensor` 中剩余的逐轴除法入口本版一并收口：

- `ops/index.mbt::stack`：删除私有 `stack_index` 与 `out_strides`；按轴步长表 `axis_stride`（`k == d` 处为 0，其余取自 `first.strides`，保持旧口径只读首输入步长）在输出上走坐标里程表，前进只累加变化轴步长，进位回退 `(dim - 1) * axis_stride[k]`。反向闭包先单趟 `n` 写各输入自身的梯度缓冲（`grads[coords[d]][inner] = g[flat]`，保持旧赋值语义），再逐输入 `acc_grad`，取代旧的 `count × n` 全表扫描。
- `ops/nonzero.mbt::index_select`：校验与解析只在 `n > 0` 时按 caller 的 `indices` 顺序先做完（`raw` 原值进入越界文案），输出遍历用里程表维护源偏移，轴 `d` 上的坐标变化按 `(new - old) * in_strides[d]` 增量更新，其余轴按步长前进或回退；`n == 0` 仍不校验任何索引，反向 `offsets` 复用路径不动。
- `ops/topk.mbt`：`indices` 映射改走源张量里程表，`values` 仍由 `narrow(sorted.values, axis, 0, k)` 给出，排序与全部拒绝检查不变。
- `tensor/view.mbt::permute_data`：rank 2 分块路径不动；rank ≠ 2 的通用回退删除 `out_strides`，按 `view_strides[d] = in_strides[swap(d)]` 走坐标里程表（rank 0 仍直拷单元素），`Tensor::transpose` 的拒绝文案与正向/反向与旧除法路由逐位一致。

新增 `ops/stack_index_select_topk_sprint305_wbtest.mbt` 3 条与 `tensor/transpose_odometer_sprint305_wbtest.mbt` 2 条（均自带旧除法路由作参照，前向逐位 + 共享种子 `backward_with` 后叶子梯度逐位，另含拒绝文案）。`cmd/indexmapbench` 同进程 A/B（5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：`stack` 8×`[64,128]` dim0 前向 3.13–3.74 → 0.30–0.36 ms（10.49–12.16×）、含反向 29.69–33.55 → 1.13–1.84 ms（18.20–26.37×），4×`[32,64,48]` dim1 前向 19.80–26.05 → 2.47–3.46 ms（7.53–8.53×）、含反向 96.60–132.27 → 5.84–8.96 ms（14.76–16.54×）；`index_select` 1.36–1.81×；rank ≥ 3 `transpose` 1.75–3.84×；`topk` 的 `indices` 映射被 `sort` 主导，0.93–1.25×，处于噪声区间，不宣称加速。全仓 native 实测 1845/1845（0.1.459 为 1840，本轮 +5）；`ops` 包 586→589，`tensor` 包 167→169。
## [0.1.459] - 2026-12-31

### 性能 —— `pad` 改行游走：外轴里程表 + 末轴三段填充/拷贝

0.1.455–0.1.457 清掉广播族与索引拷贝类的逐元素逐轴除法之后，`ops/pad.mbt::pad` 仍在前向拷贝与反向散射两处对每个输出元素、每条轴算 `flat / out_stride % out_dim`。本版把输出按末轴切成行：

- 外轴（`0..<rank-1`）走坐标里程表：每行进位只更新发生变化的轴，增量维护该行源基址 `src_base = sum((coord_k - left_k) * in_strides[k])` 与越界填充外轴计数 `bad`；`bad == 0` 的行整行存活，否则整行填 `value`。
- 存活行只剩三段纯循环：前缀 `[0, left)` 填 `value`，输入区间 `[left, left + in_shape[last])` 按 `in_strides[last]` 步进拷贝，后缀填 `value`。反向在同一行游走上只保留输入区间，逐元素 `gt[s] = gt[s] + g[o]`（`expand` 的 0 步长重复行仍正确累加）。
- rank 0 标量直接拷单元素；末轴输出长为 0 时 0 行；`pads = []` 也走同一条路（`left = 0`、`bad = 0`）。全流程不再有逐元素或逐轴除法，唯一的 `n / inner_out` 只把总元素数换成行数。
- 前向值、共享种子的叶子梯度、输出形状与全部拒绝文案（奇数 pads / 轴数超秩 / 负填充 / 逐轴上限 / 和触上限）与旧路由逐位一致；输入为转置、`narrow` 视图或 `expand` 的 0 步长张量同样成立。

新增 `ops/pad_rowwalk_sprint304_wbtest.mbt` 4 条，自带旧除法路由 `s304_old_pad` 作独立参照（前向逐位、共享种子 `backward_with` 后叶子梯度逐位）。`cmd/padbench` 同进程 A/B（5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：`[256,512]` 内轴 `[1,1]` 1.31–1.73 → 0.61–0.86 ms（2.01–2.15×），`[64,128,96]` 两轴 `[2,2,2,2]` 12.07–13.76 → 4.34–4.83 ms（2.58–2.92×），rank 4 `[32,64,32,16]` 四轴 22.03–25.78 → 6.65–6.85 ms（3.21–3.88×），转置输入 `[256,512]` 1.42–1.79 → 0.59–0.67 ms（2.40–2.68×）。全仓 native 实测 1840/1840（0.1.458 实际为 1836，本轮 +4）；`ops` 包 586/586。
## [0.1.458] - 2026-12-31

### 新增 —— `Tensor::slice_assign`：按 dim + offset 就地写切片

增量解码的 KV cache 只有一条路可走：每步 `concat(past, new, dim=2)`，每次都分配并整块重拷
历史，而真正要写进去的数据只有一行。`narrow` 返回的是物化副本、`masked_fill` 只能填常数、
`scatter_add` 按索引而非连续切片，于是消费侧要么每步 O(S) 拷贝，要么自己持有裸
`Array[Double]` 绕过张量（等于放弃 autograd 与全部算子）。

`Tensor::slice_assign(dst, src, dim, offset) -> dst` 补上这条，契约：

- 两侧同秩；除 `dim` 外每维必须相等，`src.shape[dim] <= dst.shape[dim]`；`dim` 可负。
- 写入区必须落在界内（`0 <= offset`、`offset + src.shape[dim] <= dst.shape[dim]`），
  任何一条不满足都在**写入之前**抛 `ShapeMismatch` / `IndexOutOfBounds`，不留半截写入。
- 两侧 dtype 相同时走纯拷贝，不同时按 `dst` 的 dtype 逐元素取整。
- **不建 autograd 边，也不允许把图悄悄切断**：任一侧 `requires_grad` 就直接抛
  `InvalidArgument`（N-G12 的教训），需要梯度的路径继续用 `concat`。
- 写入走 `mark_modified` 推版本计数，已读过这块缓冲的 `backward` 会拒绝旧图。

实测（`moon run cmd/slicebench --target native --release`，B=1、n_kv=4、8 层、k/v 各一份 =
16 次/步，在 0.1.457 的 ops 上重测，best of 5）：

| 形状 | `concat`/步 | `slice_assign`/步 | 倍数 |
|---|---|---|---|
| hd=96, S=22（minimind-3 稳态） | 0.266 ms | 0.0057 ms | 46× |
| hd=64, S=12（小形状） | 0.118 ms | 0.0042 ms | 28× |

每次 `concat` 拷 1×4×(S+1)×hd×8B（S=22、hd=96 时约 70 KB，16 次/步共约 1.1 MB），
`slice_assign` 只写 1×4×1×hd×8B = 3 KB（16 次/步共 48 KB）——差额就是这条改动省下的全部。

**一处更正（本版发布前复核时发现）**：这条分支最初的登记数字是 `12.59 ms → 0.0076 ms`、
1662×。在同一台机器、同一个 bench 上重测只得到 `0.266 ms → 0.0057 ms`、46×：`concat` 的
绝对耗时在 0.1.444–0.1.457 的索引/拷贝内核改动里已经降了一个量级，倍数因此被压缩。
倍数会说谎，字节不会 —— 两个数都与「1.1 MB vs 48 KB」一致，而 12.59 ms 那个值对应约
47× 的额外开销，是旧构建上的数字。对外陈述用重测值。

## [0.1.457] - 2026-12-31

### 性能 —— 索引类核 `permute` / `narrow` / `gather` / `take_rows` 去掉逐元素逐轴除法

0.1.455–0.1.456 把广播族（`binary_op`、`cmp_mask`、`extremum`、`select`、`masked_fill`、`masked_select`）的逐元素除法映射清掉之后，索引拷贝类核仍在付费：`ops/index.mbt::permute`、`ops/index.mbt::narrow`、`ops/gather.mbt::gather`、`ops/take_rows.mbt::take_rows` 在前向拷贝和反向散射里各跑一遍 `flat / out_stride % out_dim`（`take_rows` 是每元素对每条尾轴做 `rest / stride` 与 `rest % stride`）。本版改动：

- `ops/util.mbt::strided_offsets(out_shape, strides)`（私有）：按 `out_shape` 走坐标里程表，输出每个 flat 的源偏移 `sum coord_k * strides_k`；最内轴前进一步加 `strides[k]`，回绕减 `(out_dim - 1) * strides[k]` 并向左进位，均摊 O(1)。`permute`（以 `in_strides[order[d]]` 为步长）与 `narrow`（以 `in_strides` 为步长、两侧加常量 `start * in_strides[d]`）前向与反向共用同一张偏移表，替代原先两处各自重复的除法循环；`numel_of` 仍是唯一的形状判据。
- `gather`：`dim` 为末轴时按 `out_shape[d]` 个连续 flat 索引为 slab 读取；slab 内只有 `dim` 坐标变化（来源 `selector[flat] * in_strides[d]`），其余坐标的偏移由前置轴里程表每 slab 进位一次。索引校验（非整数、`Double` 域范围、`inf`）仍逐元素内联保留；非末轴走原有除法路径，未改动。`gather` 仍在前向一次解析 `offsets` 表并由反向复用，重复索引的 scatter-add 顺序不变。
- `take_rows`：行内源偏移只依赖列号 `j`、对每个被选行重复，因此对 `t.shape[1..]` 建一张 `row_size` 长度的 `strided_offsets` 表（不是 `n`），逐元素地址只剩 `row * in_strides[0] + tail[j]`；`offsets` 仍在一次前向中解析、反向复用，越界与标量拒绝文案不变。
- 口径记录：`gather`/`take_rows` 曾先试「用 `strided_offsets` 整表（长度 `n`）再单趟拷贝」与「把索引校验抽成被每元素调用的函数」两种写法，`cmd/stridedbench` 实测两者都把收益抵消甚至倒退（0.72–0.96×），故按实测改为单趟 slab 循环与内联校验；该结论写入 `docs/benchmarks.md`。

同进程 A/B（`cmd/stridedbench`，旧除法路由保留在同进程作参照，先比 `mismatches` 再计时，5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：`permute [512,768] swap` 1.25–1.63×、`permute [64,128,96] (2,0,1)` 1.31–1.54×、`narrow [512,768] dim1 start=64 len=512` 1.13–1.36×、`narrow [64,128,96] dim1 start=16 len=80` 1.54–1.66×、`gather [512,768] dim1` 1.09–1.23×、`gather [64,128,96] dim2` 1.31–1.71×、`take_rows [2048,256] rows=512` 1.20–1.52×、`take_rows [64,128,96] rows=32` 1.16–1.46×；非末轴 `gather [512,768] dim0` 为 0.86–1.30×（两侧跑同一除法算法，波动即噪声，视为持平，本版未改该路径）。

新增 `ops/strided_offsets_sprint302_wbtest.mbt` 5 条测试：`strided_offsets` 与旧除法公式在 20 组形状 × 步长（含 rank 0、空输出 `[2,0,3]`、零步长、乱序/置换步长、rank 5）逐项一致；`permute` 在 rank 2/3/6 种全排列/rank 4（含负轴）/rank 5、空输出、rank 0 标量上，前向逐位等于旧除法路由、共享同一确定性种子时叶子梯度逐位一致，三条拒绝文案不变；`narrow` 在 rank 1–4、正/负轴、`start` 在边界与 `length = 0` 时前向与梯度一致，越界/负长度/`start = 2^31 - 1` 的 Int64 域溢出/坏轴四条拒绝文案不变；`gather` 在 rank 1–4（末轴与非末轴、负轴、空索引）前向与梯度一致，标量/秩不等/轴过宽/坏轴/非整数/越界/负数/`inf` 八条拒绝文案不变；`take_rows` 在 rank 1–4（含 size-1 尾轴、重复索引、空索引、零行源与零尾元素）前向与梯度一致，越界/负数/标量三条拒绝文案不变。全仓 native 1824 → 1829。
## [0.1.456] - 2026-12-31

### 性能 —— 同形操作数免恒等映射推广到比较掩码、`maximum`/`minimum`、`select`、`masked_fill` 与 `masked_select`

0.1.455 让 `ops.elementwise.binary_op` 广播分支不再为与 `out_shape` 同形的操作数分配恒等映射，但比较掩码 `cmp_mask`（`equal_mask` / `less` / `greater` / `less_equal` / `greater_equal`）、`ops.extremum`（`maximum` / `minimum`）、`ops.select` 的 `select` 与 `masked_fill`、`ops.where_like.masked_select` 仍对每个操作数（含同形、标量）各建一张 `broadcast_index_map`；`select(c, a, b)` 三操作数同形时要建三张长度为 `n` 的恒等表，`masked_select` 与 `masked_fill` 也要建两张。

本版把这条规则收进 `ops/util.mbt::optional_broadcast_index_map(out_shape, target)`：`target == out_shape` 时返回 `None`、调用方以 `k` 直接取下标，否则返回 `Some(broadcast_index_map(out_shape, target))`（`binary_op` 也改调同一助手）。五个算子族的共七个入口在前向与反向闭包里都按 `match` 取 `k`；`None` 分支的越界前提与 0.1.455 相同（均先经 `broadcast_shape` 接受），`numel_of` / `check_compatible` / `check_mask_device` / `require_number` 的顺序与文案、NaN 与并列规则的半梯度分配、空输出与升序累加顺序均未动。

同进程 A/B（`cmd/identitybench`，旧「每操作数一张除法映射 + `tracked_output`」路由作参照，先比 `mismatches` 再计时，5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：`equal_mask [512,768] vs [512,768]` 2.90–2.98×、`less [512,768] vs [512,768]` 2.83–3.28×、`less [512,768] vs [768]` 1.64–1.75×、`maximum [512,768] vs [512,768]` 2.36–2.46×、`maximum [512,768] vs [768]` 1.55–1.60×、`select` 三操作数同形 3.65–4.38×、`select cond[512,768] a[512,768] b[768]` 2.43–2.81×、`masked_fill [512,768] mask[512,768]` 3.16–3.55×、`masked_fill [512,768] mask[512,1]` 2.30–2.42×、`masked_select [512,768] mask[512,768]` 3.31–3.59×、`masked_select [512,768] mask[1,768]` 2.08–2.36×。

新增 `ops/identity_map_sprint301_wbtest.mbt` 7 条测试：`optional_broadcast_index_map` 仅在形状逐项相等时返回 `None`（含 rank 0、空输出、前置 1 轴不等形仍走映射）、`Some` 值与旧除法映射逐项一致；5 种比较 × F32/I32 × 15 组形状前向与旧双映射路由逐位一致，外加 `equal_mask(x, x)` 全 1 且 NaN 位为 0；`maximum`/`minimum` 各 13 组形状前向与反向双叶子梯度逐位一致，空输出保持为空；`select` 14 组形状（含 BOOL/标量）前向与双叶子梯度一致、空输出前向一致；`masked_fill` 11 组形状前向与梯度一致，空输出前向一致；`masked_select` 13 组形状输出与梯度一致，空输出 `[0]` 一致；特殊值（NaN 位置、并列半梯度、负值/NaN 条件为真）、`no_grad` 下 `graph_size == 1`、dtype 与 bool 拒绝文案均不变。全仓 native 1817 → 1824。

## [0.1.455] - 2026-12-30

### 性能 —— `broadcast_index_map` 改走里程表，`binary_op` 不再为同形操作数分配恒等映射

`ops.util.broadcast_index_map` 原先对每个输出元素、每条目标轴做 `flat / out_stride % out_dim` 的整除与取模再加权求和；`ops.elementwise.binary_op` 的广播分支对两个操作数各调一次——即使其中一个已经是输出形状（`add([rows,n], [n])` 的左操作数、标量加里的整张左侧）也照建一张 `0..n-1` 的恒等映射。所有走这条广播路径的算子（`add`/`sub`/`mul`/`div`、比较掩码、`extremum`、`select`、`where_like`）都在为此付费。

本版两处改动：

- `broadcast_index_map` 改为输出坐标里程表：映射只依赖末尾 `target` 秩条轴，前置轴不留坐标；每步最内轴加一即加 `target_strides[d]`，`target[d] == 1` 的拉伸轴不贡献偏移，进位回绕时减 `(dim - 1) * target_strides[d]` 并向左进位，均摊每元素 O(1)。返回值与旧除法形式逐项相同，`numel_of` 对超限形状的拒绝不变。
- `binary_op` 的广播分支里与 `out_shape` 同形的那个操作数不再构建映射（直接以 `k` 取下标），前向与反向闭包按同一规则取下标；梯度仍按 `k` 升序累加。形状相等的情形仍走更早的同形快路。

同进程 A/B（`cmd/broadcastbench`，5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：`add [64,768]+[768]` 1.79–2.02×、`add [512,768]+[768]` 1.65–1.87×、`add [2048,1024]+[1024]` 1.76–1.97×、`add [512,768]+[512,1]` 2.04–2.19×、`add [1024,1024]+[]` 1.55–1.91×、`add [1,2048,64]+[2048,1]` 2.35–2.58×、`mul [512,768]+[768]` 1.92–2.03×。

新增 `ops/broadcast_odometer_sprint300_wbtest.mbt` 5 条测试：26 组形状的映射与旧除法实现逐项一致；F32/F64/F16/BF16 × `add`/`sub`/`mul`/`div` × 13 组形状（含空轴与双侧大小操作数互换）前向逐位一致，另加 I32 `add`/`mul`；4 种运算 × 10 组形状反向梯度与旧双映射路由逐位一致；NaN/±Inf/±0 的位置与符号、`no_grad` 叶子（`graph_size == 1`）、dtype 拒绝文案与超限形状拒绝均不变。

## [0.1.454] - 2026-12-30

### 性能 —— `expand` 用递增里程表构建源映射

`ops.repeat.expand` 原先调用 `broadcast_index_map(out_shape, t.shape)` 生成 `out → src` 映射：对每个输出元素逐轴做 `flat / out_stride % out_dim` 与 `coord % src_dim` 的整除/取模，并分配 `numel(out_shape)` 的映射数组。

本版改为增量里程表：维护输出坐标 `coords` 与当前源偏移 `s`，每写一个输出槽后从最内轴进位；源轴步长由 `have != 1` 的镜像轴贡献 `t.strides[d]`，由 1 拉伸出来的轴（含前置轴）贡献为 0，进位时按 `(dim - 1) * stride` 回退。`map` 数组内容、输出数据与反向按 `flat` 升序累加到 `gt[map[flat]]` 的顺序都与旧实现逐位一致；拒绝文案（不可降秩、仅长度 1 可拉伸、`-1` 表示保留该轴）不变。

同进程 A/B（`cmd/expandbench`，5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：`[1,1024,64]→[8,1024,64]` 1.86–2.19×、`[1,1024,64]→[32,1024,64]` 1.82–2.19×、`[2048]→[64,2048]` 1.22–1.41×、`[32,1,256,1]→[32,8,256,16]` 2.18–2.58×、`[1,1,64]→[16,8,64]` 1.79–2.02×、`[512,1]→[512,4096]` 1.56–1.85×。收益来自去掉逐元素逐轴整除取模；仅前置新轴的形状（`[2048]→[64,2048]`）映射相对输出复制占比最小，增益也最低。

新增 `ops/expand_fast_sprint299_wbtest.mbt` 4 条测试：5 种 dtype × 10 组形状（含 rank-0、`-1` 保留轴、空源轴）前向逐位对拍、跟踪路径输出与梯度逐位一致、`no_grad` 叶子与 NaN/±Inf/±0 位置符号一致、拒绝文案逐字一致。`docs/errors.md` 两条 `expand` 文案的源文件列补上测试路径。
## [0.1.453] - 2026-12-30

### 新增 —— `optim.Adagrad`，与「速率的衰减是步的函数」这一条语义

`optim` 此前有 `SGD` / `Adam` / `AdamW` / `RMSprop`，缺 PyTorch 里并列的第四个。`Adagrad` 的一步是
`p -= lr_scale * clr * g / (sqrt(acc) + eps)`、`acc += g * g`，其中
`clr = lr / (1 + (step - 1) * lr_decay)`——**有效速率随步数衰减，而不是按梯度大小自适应**。这是它
与 `RMSprop` 的分界：`RMSprop` 用 `alpha` 的滑动平均忘掉早期梯度，`Adagrad` 把全部历史留在分母里，
速率因此单调不增；`lr_decay = 0` 时速率恒定、只剩「按累加平方梯度归一化」。

- 构造器 `Adagrad::new(params, lr, lr_decay~, weight_decay~, eps~, initial_accumulator_value~, exempt_rank~, lr_scale~)`；
  `initial_accumulator_value > 0` 是预热写法（分母不从 0 起，首步不会除以 `eps`）。
- `weight_decay` 与 `SGD` / `RMSprop` 走同一条路线：L2 项并进**梯度**，因此也累加进 `sum_squares`
  （PyTorch 亦如此）；`exempt_rank` 按秩豁免，默认 `-1` 全衰减，`1` 时 bias 与归一化缩放不衰减。
- 无梯度的坐标既不移动也不抬高累加器；`step()` 的计数器对所有参数一致前进，所以「冻结一个参数」
  不会让它跳过错过的衰减步。
- `state_json` / `load_state_json` 进 `mtorch-optimizer/1`：`steps` / `lr` / `lr_decay` / `weight_decay` /
  `eps` / `sum_squares`（`lr_scale` 只在非全 1 时写入，与其余优化器同格式）。超参不符、`sum_squares`
  为负或条目数不符即拒，四条新消息见 `docs/errors.md`；`OptimizerState` 由 `opt.Adagrad` 实现，
  所以 `train.save` / `train.load` 不必认识这个类型。
- 十条白盒用例（`optim/adagrad_sprint298_wbtest.mbt`）：首步步长、累加器让同梯度逐步收缩、无梯度坐标
  不动、`lr_decay` 使第二步减半、初始累加器、weight decay + `exempt_rank`、`lr_scale` 只影响被设的那个
  参数、状态往返逐位相等、构造器拒绝（含 `NaN`）、payload 拒绝。

判据：`optim` 包 170 → 180 条用例全过；`moon check --deny-warn` 在 wasm-gc 与 native 上都干净。

## [0.1.452] - 2026-12-30

### 性能 —— `linear_transposed` 无梯度推理把 bias 并入输出缓冲

`ops.matmul.linear_transposed`（`nn.Linear::apply` 的底层入口）原先在有 bias 时先产出 `y`，再调用 `add(y, b)`：`add` 的广播路径为 `[rows, n] + [n]` 分配两张 `rows * n` 的索引映射表与第二个输出缓冲，并对每个元素做整除取模才读到 `b[j]`。

本版仅在结果不进入计算图时（`grad` 关闭或 `x` / `weight` / `bias` 均不需梯度），且 `bias` 与输入同 dtype/device、非 `BOOL`、走行核（`rows <= 32`）或平铺核（`rows >= 65`）时，把 bias 直接加进本函数自己的输出缓冲：每个元素先按 `x.dtype` 取整，加上已取整的 `b[j]`，再按 `x.dtype` 取整——与旧路径 `tracked_output` + `add` 的两次取整完全一致，结果逐位不变。有梯度需求（含只有 `bias` 需要梯度）、`rows 33..64` 的 `matmul` 回退路径、dtype/device 不匹配或 `BOOL` 掩码等输入仍走原 `add` 路径，校验顺序与报错文案不变。

同进程 A/B（`cmd/linear_biasbench`，`no_grad` + `requires_grad=true` 权重，5 轮 × 20 次取最快，连续 3 次）：`[1,768]×[768,768]` 1.04–1.14×、`[16,768]×[768,768]` 1.09–1.16×、`[128,768]×[768,768]` 1.04–1.13×、`[512,768]×[768,768]` 0.96–1.05×（与噪声重叠，无显著增益）、`[1,2048]×[2048,2048]` 1.02–1.09×；未改动路径的对照组 `[48,768]` 实测 0.94–0.96×，说明本机顺序噪声约 ±5%。每次 `mismatches=0`。

新增 `ops/linear_bias_fused_sprint297_wbtest.mbt` 4 条测试：前向逐位对拍（F32/F64/F16/BF16，rows 1/17/32/48/65 与 3-D 输入）、`no_grad` 下 `requires_grad` 输入仍产出融合叶子、跟踪路径的输出与 x/weight/bias 梯度逐位一致（含仅 bias 需要梯度）、拒绝文案与 `bias=None` 路径不变。
## [0.1.451] - 2026-12-30

### 性能 —— `repeat` 用递增里程表构建源偏移，去掉逐元素除法取模

- **背景。** `ops.repeat` 为每个输出元素、每个输出轴计算
  `coord = flat / out_strides[k] % out_shape[k]` 与 `coord % size`，再累加源
  偏移。rank 越高、形状越大，这两类整数除法/取模成本越突出；GQA 展开
  `[B, kv_heads, 1, S, Dh] × [1, 1, group, 1, 1]` 这类多维重复是其典型调用。
- **实现。** `ops/repeat.mbt::repeat` 改为按输出形状走一次里程表（odometer），
  增量维护源偏移 `s`：步进某个源轴时偏移加该轴 stride；当该轴的源坐标从
  `size - 1` 回到 `0` 时偏移减去 `(size - 1) * stride`。每个槽位仍读取同一个
  `t.data[s]`，`src` 映射仍按相同的升序输出顺序保存同一偏移数组，反向
  `gt[s] += g[flat]` 的遍历顺序与取整点完全不变；拒绝检查与文案保持原样。
- **测试**：新增 `ops/repeat_fast_sprint296_wbtest.mbt` 5 条，覆盖 rank-1/2/3/5
  与前置轴（repeats 长于 rank）、F32/F64/F16/BF16/I32 转发新旧逐位 `==`，三种
  多维 repeats 构型下 require_grad 反向梯度与旧实现逐元素相等及 `no_grad` 叶子
  `graph_size == 1`，0 重复/空维形状与数据，NaN/±Inf/±0 位置与符号一致，以及
  负 repeats、过短 repeats 的拒绝文案逐字一致。全仓 native 1786 → **1791**
  全部通过。
- **基准**：新增 `cmd/repeatbench`，同进程保留旧除法/取模实现作参照，先逐元素
  对拍再计时（5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：
  `[1,4,1,1024,64] × [1,1,4,1,1]` 27.49–32.99 → 9.010–10.29 ms（2.72–3.21×）；
  `[1,4,1,2048,64] × [1,1,4,1,1]` 55.59–61.01 → 18.95–20.30 ms（2.93–3.06×）；
  `[64,128] × [1,4]` 0.392–0.545 → 0.242–0.298 ms（1.39–2.25×）；
  `[128,128] × [4,1]` 0.833–0.941 → 0.473–0.682 ms（1.22–1.99×）；
  `[8,16,64] × [2,1,3]` 0.798–0.945 → 0.352–0.435 ms（2.06–2.27×）；
  一维大重复 `[256] × [64]` 0.124–0.203 → 0.124–0.196 ms（0.83–1.04×，无显著
  增益，主导成本为输出写入）。

## [0.1.450] - 2026-12-30

### 性能 —— `MultiheadAttention` 推理不再展开 KV 头，GQA 直接交给 4-D 注意力

- **背景。** `nn.MultiheadAttention::apply` 与 `apply_cached` 在调用
  `scaled_dot_product_attention_4d` 前，先用 `expand_kv_heads` 把
  `[B, kv_heads, S, Dh]` 的 K/V 经 `repeat` 与 `reshape` 展开成
  `[B, heads, S, Dh]`。但 4-D 注意力本身已按 `kv = batch * kv_heads + head /
  n_rep` 映射每个 query 头到对应 KV 头；GQA（`kv_heads < heads`）下这一步每层
  每次 decode 都要整块复制缓存的整个前缀，而 `repeat` 又是逐元素求坐标的通用
  实现，实测 decode 单次展开耗时远高于注意力本身。
- **实现。** `nn/attention.mbt` 在 `apply` 与 `apply_cached` 中仅在「需要建图」
  （`@core.is_grad_enabled()` 且 q/k/v 或 mask/cache 需要梯度）时保留
  `expand_kv_heads`，其余推理调用把未展开的 `[B, kv_heads, S, Dh]` 直接交给
  `scaled_dot_product_attention_4d`。4-D 融合解码与 prefill 内核本就按
  `kv_heads` 索引，输出与显式展开路径逐位一致；缓存仍只存 `kv_heads` 行。
- **测试**：新增 `nn/gqa_noexpand_sprint295_wbtest.mbt` 5 条，覆盖 `apply` 在
  无掩码/causal/BOOL 掩码/浮点偏置掩码下与显式展开参照逐位 `==`（`B=2, T=4,
  heads=4, kv_heads=2`），`apply_cached` 多次 prefill+decode 步骤与参照逐位一致
  且缓存形状保持 `[1, 1, S, 2]`，padding `keep` 掩码下逐位一致，以及 `apply` 与
  `apply_cached` 在需梯度时仍走显式展开图且输出、输入梯度与全部参数梯度与旧参照
  逐元素相等。全仓 native 1781 → **1786** 全部通过。
- **基准**：新增 `cmd/gqabench`，同进程比较「`repeat` 展开后 4-D 注意力」与
  「未展开 KV 直接 4-D 注意力」（5 轮 × 20 次取最快，连续 3 次，每次
  `mismatches=0`）：`B=1 H=16 KV=4 T=1 S=512 Dh=64` 35.41–40.10 → 0.712–0.861 ms
  （45.96–49.76×）；`S=1024` 69.70–86.48 → 1.418–1.909 ms（42.70–49.16×）；
  `S=2048` 145.9–167.0 → 3.014–3.724 ms（39.19–50.66×）；`T=128 S=128 causal`
  25.18–31.79 → 17.42–18.99 ms（1.33–1.68×）；`KV=8 S=1024` 69.30–76.60 →
  1.626–1.781 ms（42.62–44.77×）。

## [0.1.449] - 2026-12-30

### 性能 —— `mse_loss` no-grad 融合快路，单趟完成平方差与归约

- **背景。** `ops.mse_loss` 走组合路径：`sub(pred, target)` 产生整张差值表、
  `mul(diff, diff)` 再产生整张平方表，归约形式最后还要对平方表做一次 `sum_all`
  累加，全程两次整张中间分配。
- **实现。** 新增 `ops/mse_loss_fused.mbt::mse_loss_fused`：按升序一趟重算每个
  `cast(pred - target)` 与 `cast(diff * diff)` 写入缓冲（`reduction="none"`），
  或同时累加平方值得到标量（`sum` 直接交回累加和，`mean` 除以元素数），每个算子
  `tracked_output` 的取整点逐一复刻。`mse_loss` 在 `check_reduction` 之后仅对
  无梯度需求（`grad` 关闭或 `pred`/`target` 均 `requires_grad=false`）、浮点、
  同形状、同 dtype/device 且非空的输入分流；广播、dtype/device 不匹配、非浮点、
  空张量与任何建图调用全部回退组合路径，保留原有检查顺序、错误文案与自动微分。
- **测试**：新增 `ops/mse_loss_fused_sprint294_wbtest.mbt` 5 条，覆盖 F32/F64/F16/
  BF16 与标量/1-D/2-D/3-D 在 mean/sum/none 三种归约下与旧组合路径逐位 `==`，
  NaN/±Inf/±0 语义，广播形状 `[2,3]` 对 `[3]` 与空张量（`none` 空形、`sum` 为
  0、`mean` 拒绝文案逐字一致），dtype 不匹配与 I32 非浮点回退，以及三种归约的
  梯度逐元素相等与 `no_grad` 叶子 `graph_size == 1`。全仓 native 1776 → **1781**
  全部通过。
- **基准**：新增 `cmd/mselossbench`，同进程保留旧组合路径作参照，先逐元素对拍
  再计时（5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：
  `[256,768]` mean 2.616–3.387 → 0.695–0.903 ms（3.66–3.85×）；
  `[1024,1024]` mean 13.98–16.40 → 3.946–4.163 ms（3.38–4.16×）；
  `[4096,512]` mean 26.58–29.01 → 7.870–8.395 ms（3.38–3.48×）；
  `[512,512]` sum 3.123–3.960 → 0.926–1.098 ms（3.30–3.97×）；
  `[256,256]` none 0.646–0.752 → 0.225–0.241 ms（2.68–3.34×）。

## [0.1.448] - 2026-12-30

### 性能 —— `bmm` 直接交给批量 `matmul` 内核，逐位一致地省掉逐批切片与回叠

- **背景。** `ops/bmm` 此前按批次循环：每批对 `a`/`b` 做 `narrow(0, i, 1)` 与
  `reshape` 得到切片，调用秩 2 的 `matmul`，最后用 `stack(parts, dim=0)` 把每
  批结果复制回 `[B, M, N]`。而 `ops.matmul` 已具备批量路径（`M == 1` 走
  `matvec_into`，`M <= 64` 逐行走 `matvec_into`，`M > 64` 复用一块转置暂存走
  `transpose2d_into` + `matmul_kernel_into`），全程一次输出缓冲分配，不切片拷贝。
- **实现。** `ops/bmm.mbt` 保留自己的四条约定检查（秩恰为 3、批维相等、内维相等、
  批维非空，文案与顺序不变），通过后直接 `matmul(a, b)`。每批走的仍是同一组
  内核与同一累加顺序，只是去掉了 `narrow`/`reshape`/`stack` 的输入输出拷贝；反向
  由 `matmul` 的批量反向逐批计算同样的 `dA_b = G_b @ B_bᵀ` 与 `dB_b = A_bᵀ @ G_b`。
- **测试**：新增 `ops/bmm_batched_sprint293_wbtest.mbt` 5 条，覆盖三条内核分支
  （`M == 1`、`M <= 64`、`M > 64` 及 `M=64/65` 分界）的新旧逐元素 `==`，F32/F64/
  F16/BF16 与批 1、K=1、N=1 等边角形状逐位一致，批量反向梯度与旧组合路径逐元素
  相等（含无梯度调用为叶子 `graph_size == 1`），NaN/±0 位置与符号一致，以及秩、
  批维、内维、空批与 `DTypeMismatch` 拒绝文案与旧路径完全相同。全仓 native
  1771 → **1776** 全部通过。
- **基准**：新增 `cmd/bmmbench`，同进程旧组合路径作参照，先逐元素对拍再计时
  （5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：
  `[4,32,64] @ [4,64,32]` 0.534–0.797 → 0.0762–0.136 ms（5.85–7.01×）；
  `[8,65,64] @ [8,64,64]` 4.256–4.366 → 0.801–1.022 ms（4.19–5.31×）；
  `[16,1,256] @ [16,256,256]` 15.81–16.56 → 0.351–0.392 ms（40.4–45.3×）；
  `[2,128,128] @ [2,128,128]` 4.391–4.906 → 1.550–1.845 ms（2.66–2.83×）。

## [0.1.447] - 2026-12-30

### 性能 —— `apply_rope` no-grad 融合快路，逐位复刻组合路径

- **背景。** `nn/rope.mbt::apply_rope` 此前纯由原语组合：先 `rope_table` 建两张
  `[T, dim]` F32 表并 reshape 广播，再依次执行 `mul(x, cos)`、旋转半转
  `narrow`/`narrow`/`mul_scalar`/`concat`、`mul(rot, sin)` 与 `add`，每一步都是
  整张张量的中间分配与遍历。
- **实现。** 新增 `nn/rope_fused.mbt` 的 `apply_rope_fused`：在 `offset` 校验与
  `rope_theta` 之后，按与 `rope_table` 相同的角度表达式 `pos * theta[j % half]` 与
  相同的 F32 取整构建一份平铺 cos/sin 表（不放回张量），再按元素一趟写输出缓冲，
  逐取整点复刻组合路径：`first = cast(x * cos)`，`rh = cast(-x[j + half])`（前半）
  或 `x[j - half]`（后半），`second = cast(rh * sin)`，`out = cast(first + second)`；
  返回 `Tensor::from_buffer(...)` 无梯度叶子。任意前导轴按行号取 `t = row % len`。
- **分流边界。** `nn/rope.mbt::apply_rope` 在秩校验之后、建表之前判断
  `!needs_grad && x.dtype == F32`（`needs_grad = is_grad_enabled() &&
  x.requires_grad`）。表固定为 F32，因此 F64/F16/BF16/整型输入仍走组合路径并保留
  原有 `DTypeMismatch` 拒绝；秩不足、`dim` 为奇数或小于 2、`offset < 0` 仍由同一组
  检查抛同一文案；有梯度需求时保持建图。
- **测试**：新增 `nn/rope_fused_sprint292_wbtest.mbt` 6 条，覆盖 F32
  `[1,2,4]` 在 `offset=0/5`、`base=10000/500000` 下与同进程实现的旧组合路径逐元素
  `==`，rank-2 `[9,64]`、rank-4 `[2,3,5,16]` 含 `offset=0/7/11`，解码形状
  `[1,4,1,32]` 含 `offset=0/37`，最小 `dim=2` 的 `[2,2]` 与 `[1,3,2]`，NaN/±Inf/±0
  的位置与符号一致，`[2,0,4]` 空序列返回同形空张量叶子 `graph_size == 1`，无梯度
  叶子与梯度路径建图并回传 `x` 非零梯度，以及秩不足、奇数 `dim`、负 `offset`、
  F64 输入保留原文案与 `DTypeMismatch`。全仓 native 1765 → **1771** 全部通过。
- **基准**：新增 `cmd/ropebench`，同进程旧组合路径作参照，先逐元素对拍再计时
  （5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：
  `[1,8,64,64]` offset=0：3.20–3.82 → 0.272–0.405 ms（9.44–12.1×）；
  `[4,32,128,64]` offset=0：94.4–94.9 → 8.61–10.46 ms（9.02–11.0×）；
  `[1,8,1,128]` offset=37：0.0896–0.103 → 0.0125–0.0128 ms（7.01–8.13×）；
  `[2,12,32,128]` offset=5：8.63–9.55 → 0.683–0.936 ms（9.35–13.4×）。

## [0.1.446] - 2026-12-30

### 性能 —— `RMSNorm` no-grad 融合快路，逐位复刻组合路径

- **背景。** `RMSNorm::apply` 此前纯由原语组合：`mul(x, x) -> mean_dim ->
  add_scalar -> sqrt -> div -> mul(weight)`，每步分配与输入同形的中间张量并走一次
  广播索引映射（`mean_dim` 自身还包含 `sum_dim` 与 `div_scalar` 两次分配）。
- **实现。** 新增 `nn/rmsnorm_fused.mbt` 的 `rmsnorm_fused`：按 `(row, j)` 顺序
  一趟写最终缓冲。每个元素先取整 `square = cast(x * x)`，再按列升序累加到从 `0.0`
  起的 `sum`；随后依次取整 `sum_rounded = cast(sum)`、
  `mean = cast(sum_rounded / d)`、`shifted = cast(mean + eps)`，`shifted < 0` 按原语
  规则转 NaN 否则开方并取整为 `denom`；再逐元素 `normed = cast(x / denom)`、
  `out = cast(normed * weight[j])`，返回 `Tensor::from_buffer(...)` 无梯度叶子。
- **分流边界。** `nn/rmsnorm.mbt::RMSNorm::apply` 在秩与末维校验之后、组合之前判断
  `!needs_grad && x.dtype.is_float() && weight 与 x 同 dtype/device 且 weight.shape ==
  [dim]`，其中 `needs_grad = is_grad_enabled() && (x.requires_grad ||
  weight.requires_grad)`。有梯度需求、非浮点、dtype/device 不匹配、权重形状不是
  `[dim]`（含 `[1, dim]`）一律回退原组合路径，保留原有错误顺序、文案与广播语义。
- **测试**：新增 `nn/rmsnorm_fused_sprint291_wbtest.mbt` 6 条，覆盖 F32
  `[2,3,8]`（`eps=1e-6`/`0.0`）与 `[4,7]` 在 `requires_grad=true` 强制组合路径下
  与 `no_grad` 快路逐元素 `==`、F64 `[5,7,96]` 与 F16/BF16 `[3,9]` 逐位、秩 1
  `[16]` / 解码形状 `[1,1,768]` / `d=1` `[4,1]` 与 `[2,2]` 逐位、全零行在 `eps=0`
  下 `0/0` 的 NaN 语义一致、无梯度调用返回叶子 `graph_size == 1`、梯度路径保持建图
  并回传 `x`/`weight` 非零梯度、`[1,4]` 权重形状回退组合广播仍得 `[3,4]` 以及
  dtype 不匹配保留 `DTypeMismatch`、权重宽度不匹配保留 `ShapeMismatch`。全仓 native
  1759 → **1765** 全部通过。
- **基准**：新增 `cmd/rmsnormbench`，同进程旧组合路径作参照，先逐元素对拍再计时
  （5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）：
  `[1,768] F32` 0.0849–0.0916 → 0.00442–0.00456 ms（18.6–20.3×）；
  `[8,768] F32` 0.788–0.833 → 0.0464–0.0474 ms（16.6–17.6×）；
  `[64,768] F32` 6.23–6.78 → 0.286–0.303 ms（20.5–22.9×）；
  `[2,2048] F32` 0.487–0.602 → 0.0228–0.0357 ms（16.9–21.4×）。

## [0.1.445] - 2026-12-30

### 性能 —— `BatchNorm2d` eval no-grad 融合快路，逐位复刻组合路径

- **背景。** `BatchNorm2d::apply` 的 eval 分支此前纯由原语组合：`reshape` 出
  `[1,C,1,1]` 视图后依次 `sub -> add_scalar -> sqrt -> div -> mul -> add`，每步都分配
  一张与输入同形的中间张量并走一次广播索引映射。
- **实现。** 新增 `nn/batch_norm_eval_fused.mbt` 的 `batch_norm_eval_fused`：按
  `(c, n, hw)` 顺序一趟写最终缓冲，先按组合路径顺序复刻每通道
  `denom[c] = cast(sqrt(cast(running_var[c] + eps)))`（保留负数转 NaN 的原语规则），
  再逐元素依次取整 `centered = cast(x - running_mean[c])`、
  `normed = cast(centered / denom[c])`、`scaled = cast(normed * gamma[c])`、
  `out = cast(scaled + beta[c])`，返回无梯度叶子。
- **分流边界。** 仅在 eval 模式、无梯度需求（`grad` 关闭或 `x`/`gamma`/`beta`/
  `running_mean`/`running_var` 均 `requires_grad=false`）、输入为浮点、非空、四个参数
  与运行统计和输入同 dtype/device 且各自 `numel == C` 时走快路；训练模式、需建图、
  非浮点、dtype/device 不匹配、通道数不匹配、空输入一律回退原组合路径，保留原错误
  顺序与文案。
- **测试**：新增 `nn/batch_norm_eval_fused_sprint290_wbtest.mbt` 6 条，覆盖 F32
  `[2,3,4,4]` 在 `eps=1e-5`/`0.0` 下与 `requires_grad=true` 强制组合路径逐元素 `==`、
  F64 `[2,4,3,5]` 与 F16/BF16 `[1,4,2,3]` 逐位、负方差 NaN 语义一致、无梯度调用返回
  叶子 `graph_size == 1`、梯度路径保持建图并回传 `x`/`gamma`/`beta` 非零梯度、空批
  与 dtype/通道数不匹配保留 `DTypeMismatch`/`ShapeMismatch` 拒绝。全仓 native
  1753 → **1759** 全部通过。
- **同进程 A/B**（新增 `cmd/batchnormbench`，把旧组合 eval 路径留在同进程作参照；
  先逐元素对拍再计时；5 轮 × 20 次取最快，2026-12-30 本机 native release 连续 3 次
  运行范围，每次 `mismatches=0`）：
  - `[2,8,16,16] F32`：old 0.528–0.583 ms → new 0.0212–0.0322 ms，**18.1–24.9×**；
  - `[4,32,8,8] F32`：old 1.107–1.140 ms → new 0.0497–0.0510 ms，**22.1–22.3×**；
  - `[2,16,32,32] F32`：old 4.177–4.291 ms → new 0.178–0.180 ms，**23.5–23.9×**；
  - `[8,64,4,4] F32`：old 1.098–1.140 ms → new 0.0613–0.0649 ms，**17.0–18.6×**。
- **文档**：`docs/limits.md` eval 融合边界行、`docs/benchmarks.md` BatchNorm2d eval 段、
  `docs/roadmap.md` Phase 95、`.csiv/evidence/s290-batch-norm-eval-fused.md`。

## [0.1.444] - 2026-12-30

### 性能 —— `group_norm` no-grad 融合快路，逐位复刻组合路径

- **背景。** `ops.group_norm` 此前纯由原语组合：`reshape -> mean_dim -> sub -> mul ->
  mean_dim -> add_scalar -> sqrt -> div -> reshape`，再按可选 `gamma`/`beta` 做
  `reshape` 广播后的 `mul`/`add`，每次调用分配多块中间张量。
- **实现。** 新增 `ops/group_norm_fused.mbt` 的 `group_norm_fused`：按归一化行
  `[N*G, C/G * rest]` 逐行一趟写最终缓冲，按通道分组映射直接读 `gamma`/`beta`，
  逐位复刻组合路径的每个取整点与升序累加（行和、平方和均从 `0.0` 起整块取整一次，
  `/ width` 取整，`+ eps`、`sqrt` 负数转 NaN，`/ denom`、可选 `* gamma`、可选
  `+ beta` 逐次取整）。`ops/norm.mbt` 入口在所有既有校验与空集拒绝之后分流：仅当无梯度
  需求、输入浮点、可选 `gamma`/`beta` 与输入同 dtype/device（形状不限，组合路径本来
  就按 `numel == C` reshape 到 `[1,C,1,...]`）时走快路并返回无梯度叶子；其余情况回退
  组合路径，保留错误顺序与文案。
- **测试**：新增 `ops/group_norm_fused_sprint289_wbtest.mbt` 6 条，输入
  `requires_grad=true` 强制组合路径与 `no_grad` 快路逐元素 `==`，覆盖 F32 有/无
  `gamma`/`beta` 四种组合、rank-3 与 rank-4 多通道分组、任意 `numel == C` 的 affine
  形状 `[2,4]`/`[4,2]`、F64 逐位、单元素分组与 `[0,4,3]` 空批、梯度路径保持建图并回传
  三者非零梯度、affine dtype 不匹配保留 `DTypeMismatch` 拒绝。`moon test -p ops`
  534 → **540**；全仓 native 1747 → **1753** 全部通过。
- **同进程 A/B**（新增 `cmd/groupnormbench`，把旧组合路径留在同进程作参照；先逐元素
  对拍再计时；5 轮 × 20 次取最快，2026-12-30 本机 native release 连续 3 次运行范围，
  每次 `mismatches=0`）：
  - `[1,32,16,16] G=8 F32`：old 2.582–3.239 ms → new 0.0753–0.1141 ms，**24.0–34.9×**；
  - `[2,64,8,8] G=16 F32`：old 2.431–2.675 ms → new 0.0769–0.0819 ms，**31.6–32.7×**；
  - `[1,16,32,32] G=4 F32`：old 4.640–5.299 ms → new 0.141–0.177 ms，**26.2–33.4×**；
  - `[2,32,8,8] G=8 F64`：old 1.239–1.463 ms → new 0.0414–0.0463 ms，**30.0–31.6×**。
- **文档**：`docs/limits.md` `group_norm` 融合边界行、`docs/benchmarks.md` group_norm 段、
  `docs/roadmap.md` Phase 94、`.csiv/evidence/s289-group-norm-fused.md`。

## [0.1.443] - 2026-12-30

### 性能 —— `layer_norm` no-grad 融合快路，逐位复刻组合路径

- **背景。** `ops.layer_norm` 此前纯由原语组合：`reshape -> mean_dim -> sub ->
  mul -> mean_dim -> add_scalar -> sqrt -> div -> mul -> add -> reshape`，每次调用分配
  多个与输入/行同形的中间张量，`T=1` 解码每层每步都要付这笔固定开销。
- **实现。** 新增 `ops/norm_fused.mbt` 的 `layer_norm_fused`：逐行一趟写入最终缓冲，
  同时在 `ops/norm.mbt` 入口分流。仅当 `d > 0`、无梯度需求（`is_grad_enabled()` 为假
  或 `input/gamma/beta` 均 `requires_grad=false`）、输入为浮点、`gamma`/`beta` 与输入
  dtype/device 相同且形状为 `[d]` 或 `[1, d]` 时走融合路；其余情况（含 dtype/device
  不匹配、非浮点、罕见广播形状、`d == 0`）一律留在组合路径，错误顺序与文案不变。
- **逐位口径。** 融合路按原语顺序复刻每个取整点：行和从 `0.0` 起按列升序累加并整张量
  取整一次（`sum_dim` 的 `tracked_output`）、`/ d` 再取整、中心化后 `x*x` 取整、平方和
  再整块取整一次、`/ d`、`+ eps`、`sqrt`（保留负数转 NaN 的原语规则）、`/ denom`、
  `* gamma`、`+ beta`，最终写入 `dtype.cast_value` 后的缓冲；无梯度调用返回叶子
  （`graph_size == 1`）。有梯度需求时不进快路，走原组合建图。
- **测试**：新增 `ops/norm_fused_sprint288_wbtest.mbt` 7 条，以输入 `requires_grad=true`
  强制组合路径与 `no_grad` 快路逐元素 `==` 对拍，覆盖 F32 `[2,3,8]` 及 `[d]`/`[1,d]`
  混合 affine 形状、F64 `[5,7,96]`、解码形状 `[1,1,768]`、F16/BF16 取整、`d=1` 与
  `[0,5]` 空批、梯度路径保持建图并回传非零梯度、非快路的 `[d,1]` 广播仍按组合语义。
  新增后 `moon test -p ops` **534/534**；全仓 native **1740 → 1747** 全部通过。
- **同进程 A/B**（新增 `cmd/layernormbench`，把旧组合路径留在同进程作参照；先逐元素
  对拍再计时；5 轮 × 20 次取最快，2026-12-30 本机 native release 连续 3 次运行范围，
  每次 `mismatches=0`）：
  - `rows=1, d=768 F32`：old 0.221–0.250 ms → new 0.00826–0.00879 ms，**26.8–28.4×**；
  - `rows=8, d=768 F32`：old 1.977–2.068 ms → new 0.0592–0.0620 ms，**32.7–34.9×**；
  - `rows=64, d=768 F32`：old 14.494–15.895 ms → new 0.508–0.607 ms，**23.9–31.3×**；
  - `rows=8, d=768 F64`：old 1.939–2.313 ms → new 0.0700–0.0999 ms，**20.9–27.7×**。
- **文档**：`docs/limits.md` 归一化融合边界行、`docs/benchmarks.md` layer_norm 段、
  `docs/roadmap.md` Phase 93、`.csiv/evidence/s288-layer-norm-fused.md`。

## [0.1.442] - 2026-12-30

### 性能 —— 3-D `scaled_dot_product_attention` no-grad 融合快路复用 4-D 核心

- **背景。** 0.1.440/0.1.441 的融合快路只覆盖 4-D 入口，3-D
  `scaled_dot_product_attention` 仍逐 batch `narrow` / `reshape` 拷贝 Q/K/V、转置 K、
  分配 score/probs 中间张量并最终 `concat`。3-D 每次调用只有一个头、没有 mask/causal，
  可以直接复用同一套行内核与 tiled 内核并把结果写入 `[B,T,D]`。
- **实现。** `ops/attention_prefill_fused.mbt` 将融合主体抽为共享
  `sdpa_fused_core`（接收输出形状、维度、原始缓冲、mask/causal/scale）；4-D prefill
  包装保持原行为，新增 `sdpa_3d_fused` 以 `heads = 1`、`kv_heads = 1`、`mask = None`、
  `causal = false`、`dv = dh` 调用同一核心，输出直接为 `[B,T,D]`。
  `ops/attention.mbt` 的 3-D 入口在 `B == 0` 早退之后分流：仅当 `T > 0 && S > 0`、
  无需梯度且 `query.dtype.is_float()` 时走快路；分支内按组合路径两次 `matmul` 的顺序
  调用 `check_compatible(query, key)`、`check_compatible(query, value)`，保留
  dtype/device 拒绝文案。非浮点 dtype 回退组合路径，让 `softmax` 抛出原有的
  `InvalidArgument: softmax expects a float dtype, got ...`；`S == 0`、`T == 0` 与需要
  梯度的调用也保持组合路径，`B == 0` 的空批次返回不变。
- **逐位对拍 7 条用例**（`ops/attention_3d_fused_sprint287_wbtest.mbt`）：用
  `query.requires_grad=true` 强制组合路径，对比 `no_grad` 快路并断言叶子
  `graph_size == 1`，逐元素 `fast.data[i] == slow.data[i]`。覆盖批处理行内核 F64
  （`B=2,T=3,S=5,D=4`）；F32 取整（`B=3,T=2,S=6,D=7`）；`T=66,S=68,D=3,B=2` tiled
  路径；`T=1,S=1,D=1` 单点；`S=0` 全零输出与 `T=0` 空输出回退；非浮点 `I32` 与
  query/key、query/value dtype 不匹配的拒绝文案；需要梯度时仍建图并把梯度送回 query。
  `ops` 457 → 464，全仓 native 1733 → 1740。
- **同进程 A/B**（`cmd/attnbench` 新增 `attn3d` 段，旧实现保留逐 batch 组合路径，
  同输入先逐元素比较再计时；5 轮 × 20 次取最快，2026-12-30 本机 native release 连续
  3 次运行范围，每次 `mismatches=0`）：
  - `B=4 T=32 S=32 D=64 F32`：old 0.733–0.856 ms → new 0.318–0.354 ms，**2.31–2.42×**；
  - `B=4 T=64 S=64 D=64 F32`：old 1.932–2.464 ms → new 1.305–1.527 ms，**1.41–1.61×**；
  - `B=2 T=128 S=128 D=64 F32`：old 3.178–4.495 ms → new 1.974–2.788 ms，**1.61–1.75×**；
  - `B=2 T=1 S=64 D=64 F64`：old 0.265–0.289 ms → new 0.00977–0.01080 ms，**24.5–27.6×**。
- 文档：`docs/limits.md` 3-D 注意力快路边界行、`docs/benchmarks.md` 3-D 注意力段、
  `docs/roadmap.md` Phase 92、`.csiv/evidence/s287-3d-attention-fused.md`。

## [0.1.441] - 2026-12-30

### 性能 —— prefill（`T > 1`）4-D 注意力走 no-grad 融合快路

- **背景。** 0.1.440 只为解码 `T = 1` 增加了融合快路；预填充阶段 `T > 1` 仍走逐头组合
  路径：`reshape` / `narrow` 拷贝 Q/K/V、转置 K、分配 score/probs/block 中间张量、
  `mul_scalar` / `masked_fill`（或 `add`）/ `softmax` / `matmul`，最后 `concat` 拼回
  `[B,H,T,Dv]`。无梯度 prefill（推理、缓存填充）不需要为通用形状支付这些拷贝与临时内存。
- **快路。** 在解码分流之后新增 `T > 1 && S > 0 && !needs_grad` 分流，调用
  `sdpa_4d_prefill_fused`：按 `(b,h)` 直接读原始 Q/K/V 缓冲，GQA 仍按
  `kv = b * H_kv + h / n_rep` 映射，输出直接写入 `[B,H,T,Dv]` 缓冲，省掉逐头切片、
  K 双重转置（`k.transpose` 后再在 `matmul` 内转回）与末尾 `concat`。
  - `T <= 64`：QK 逐行按 `matvec_into` 的 8 项块链计算；`P @ V` 直接调用 `matvec_into`；
  - `T > 64`：QK 直接对原始 K 调用 `matmul_kernel_into`（跳过组合路径两次 K 转置）；
    `P @ V` 对每个 KV 头只转置一次 V，再调用同一个 4×4 tiled 内核；
  - 缩放、浮点加性掩码（rank-2 广播 / rank-4 逐头）、BOOL 掩码、causal 覆盖、softmax
    与最终 cast 均按组合路径的算子边界和顺序执行，输出逐位一致；BOOL 空行仍按行号抛
    `InvalidArgument: attention mask leaves query row \{row} with no key`。
  - 需要梯度（Q/K/V 或浮点 mask `requires_grad`）、`T == 0`、`S == 0`、空 `B*H`、以及
    `T == 1`（继续走解码快路）保持原有路径。
- **逐位对拍 8 条用例**（`ops/attention_prefill_fused_sprint286_wbtest.mbt`）：用
  `query.requires_grad=true` 强制组合路径，对比 `no_grad` 快路并断言叶子
  `graph_size == 1`，每个输出元素逐位相等。覆盖 GQA 无掩码；F32 causal + rank-2 浮点
  偏置；GQA causal + rank-4 BOOL；`T=66,S=70` tiled + 共享 BOOL；`T=65,S=67` tiled +
  逐头浮点偏置；rank-2/rank-4 全屏蔽 BOOL 的错误行号与文案；浮点 mask 需梯度时保持
  组合路径并收到梯度。`ops` 449 → 457，全仓 native 1725 → 1733。
- **同进程 A/B**（`cmd/attnbench` 新增 prefill 段，同输入同 causal 先比输出再计时，
  5 轮 × 20 次取最快，2026-12-30 本机 native release 连续 3 次运行范围，每次
  `mismatches=0`）：
  - `B=1 H=8 Hkv=4 T=32 S=32 dh=dv=64 F32`：old 1.621–1.853 ms → new 0.604–0.714 ms，
    **2.59–2.87×**；
  - `B=1 H=8 Hkv=4 T=64 S=64 dh=dv=64 F32`：old 4.351–4.514 ms → new 2.274–2.302 ms，
    **1.89–1.99×**；
  - `B=1 H=8 Hkv=4 T=128 S=128 dh=dv=64 F32`：old 13.694–14.103 ms → new 6.848–7.500 ms，
    **1.87–2.06×**；
  - `B=1 H=4 Hkv=2 T=32 S=32 dh=dv=64 F64`：old 0.718–0.748 ms → new 0.267–0.280 ms，
    **2.57–2.80×**。
- 文档：`docs/limits.md` prefill 快路边界行、`docs/benchmarks.md` prefill 注意力段、
  `docs/roadmap.md` Phase 91、`.csiv/evidence/s286-prefill-attention-fused.md`。

## [0.1.440] - 2026-12-30

### 性能 —— 解码形状 `T = 1` 的 4-D 注意力走 no-grad 融合快路

- **背景。** 自回归解码每步调用 `scaled_dot_product_attention_4d` 时 `T = 1`，旧实现仍按
  通用组合路径逐头 `reshape` / `narrow` 拷贝 Q/K/V、转置 K、分配 score/probs 中间张量、
  做 `mul_scalar` / `masked_fill`（或 `add`）/ `softmax` / `matmul`，最后再 `concat` 拼回
  `[B,H,1,dv]`。解码阶段不做反向，这些为通用形状服务的簿记和临时内存全都可以省掉。
- **快路。** 当 `T == 1`、`S > 0` 且本次调用不需要梯度（Q/K/V 均不需要，且浮点掩码也不需要；
  BOOL 掩码不算可微输入）时，`sdpa_4d_decode_fused` 按 `(b,h)` 直接读原始 `query.data` /
  `key.data` / `value.data`，单次遍历完成：QK 点积（8 项块累加 + 余数）、两次写回取整复现
  `matmul` → `mul_scalar` 的舍入、按 rank-2/rank-4 读取浮点加性偏置或 BOOL 掩码并套 causal、
  与旧 `softmax` 同序的 max/exp/sum 归一化、`P @ V`（8 行块累加 + 余数），直接写入输出。
  GQA 按 `kv = batch * H_kv + h / n_rep` 映射；空 `B*H`、`S = 0`、`T != 1` 与任何需要梯度的
  调用（含浮点 mask `requires_grad=true`）继续走原组合路径。返回值在 no-grad 下为叶子
  （`graph_size == 1`），dtype/shape/错误语义与旧路径一致。
- **逐位对拍 5 条用例**（`ops/attention_decode_fused_sprint285_wbtest.mbt`）：同一输入把
  `query.requires_grad` 置真走组合路径，对比 `no_grad` 快路，F64/F32、GQA、causal、
  rank-2/rank-4 BOOL、rank-2 浮点加性掩码全部每个输出元素逐位相等；F32 舍入与全屏蔽
  BOOL 的 `InvalidArgument: attention mask leaves query row 0 with no key` 文案保持一致；
  浮点 mask 需要梯度时仍走组合路径并拿到梯度。`ops` 444 → 449。
- **同进程 A/B**（`cmd/attnbench`，5 轮 × 50 次取最快，2026-12-30 本机 native release 连续
  3 次运行范围，输出 0 位差）：
  - `B=1 H=8 Hkv=4 S=32 dh=dv=64 F32`：old 0.578–0.890 ms → new 0.0184–0.0234 ms，**29–38×**；
  - `B=1 H=8 Hkv=4 S=64 dh=dv=64 F32`：old 1.178–1.428 ms → new 0.0498–0.0521 ms，**23–29×**；
  - `B=1 H=8 Hkv=8 S=22 dh=dv=96 F32`：old 0.635–0.840 ms → new 0.0204–0.0296 ms，**22–34×**；
  - `B=1 H=4 Hkv=2 S=32 dh=dv=64 F64`：old 0.279–0.384 ms → new 0.0093–0.0109 ms，**30–35×**。
- 文档：`docs/limits.md` 解码快路边界行、`docs/benchmarks.md` 解码注意力段、
  `docs/roadmap.md` Phase 90、`.csiv/evidence/s285-decode-attention-fused.md`。

## [0.1.439] - 2026-12-30

### 修复 —— 4-D 注意力的浮点掩码真正按加性偏置处理，并与 causal 正确组合

- **根因。** `scaled_dot_product_attention_4d` 的 rank-2 共享掩码分支不看 dtype 一律走
  `combined_block`，把浮点偏置当成 BOOL keep/block：`0.0` 偏置被当「屏蔽」、非零偏置被当
  「保留」。rank-4 逐头浮点掩码虽然走了 `add`，但在 `causal=true` 时只加偏置、完全跳过
  因果 blocker——未来 key 上的大偏置会直接泄漏进注意力输出。
- **修法。** causal blocker 独立成 `causal_only`，与 BOOL 共用的 `combined_block` 分开：
  rank-2 浮点掩码按 `add(scores, mask)` 加到每个头；rank-4 浮点掩码按头 `add` 后再套
  `causal_only`；BOOL mask 继续走原 keep/block 与空行守卫。dtype/rank 校验、GQA 映射与
  数值口径不变。
- **用例 4 条**（`ops/attention_additive_mask_sprint284_wbtest.mbt`）：rank-2 浮点偏置
  非零/零项都参与加权而非开关；rank-2 加性+causal（未来 key 给 +100 仍被 causal 压掉、
  零偏置 key0 不被误屏蔽）；rank-4 逐头加性+causal 每头分别对拍；rank-4 与广播 rank-2
  加性掩码逐位一致。修复前 4 条全部失败（其中 causal 组合直接抛
  `attention mask leaves query row 0 with no key`），修复后 4/4 通过；ops 440→444，
  全仓 native 1716→1720。
- 文档：`docs/limits.md` 加性掩码行、`docs/roadmap.md` Phase 89、
  `.csiv/evidence/s284-attention-additive-mask.md`。

## [0.1.438] - 2026-12-30

### 性能 / 自动微分 —— `linear_transposed` 记录路径成为独立图节点，训练前向不再物化 `w.t()`

- **根因。** 0.1.432 起 `nn.Linear` 走 `linear_transposed`，但免转置快路只对「本次调用不建图」
  开放；`requires_grad` 权重 + 梯度开着时仍回退 `matmul(x, w.t())`，每步前向先拷贝整张
  `[out, in]` 权重，反向还要再转置一份 `dW`。这是 0.1.432 明确登记在 `docs/limits.md` 的边界，
  不是缺失能力。
- **修法。** `rows <= 32` 与 `rows >= 65` 现在无论是否记录都走免转置：前向不变
  （行内核 / 4x4 tiled），输出改用 `@tensor.tracked_output(data, [rows, n], ..., [x, weight], ...)`
  建图，自写 VJP 直接读 `[out, in]` 权重：
  - `dX = G @ W`：`linear_transposed_dx` 每四行共享一次 W 行扫描，每个 `dx[r,p]` 按 `j` 递增
    单链累加，与闭式逐位相同；
  - `dW = Gᵀ @ X`：`linear_transposed_dw` 只把输入大小的 G/X 转置成 `[n, rows]`/`[k, rows]`，
    复用 `matmul_kernel` 的 4x4 tile；不生成权重尺寸的转置，也不再为 `w.t()` 的反向多转置
    一份 `dW`。
  - `tracked_output` 仍按 recording 与父节点 `requires_grad` 决图：`no_grad` 下输出仍是叶子；
    `rows == 0` 与 `33..64` 仍走原 `matmul(x, w.t())` 回退。
  - 前向仍与 `matmul(x, w.t())(+b)` 逐位相同；`dX` 与闭式逐位相同；`dW` 的余数行列沿用
    tiled 内核的 `dot_transposed` 分组，非 tile 对齐形状与标量链可能差最后 1 bit（用例按
    `1e-12` 相对容差核对）。
- **同进程 A/B 实测**（native release，`cmd/linearbench`，5 轮 × 10 次取最快，3 次运行范围，
  `k=n=768`）：
  - 记录开着纯前向 old `w.t()+matmul` → new：rows 1 2.49–2.91 → 0.17 ms；rows 8 4.25–4.70 →
    1.39–1.43 ms；rows 32 8.43–10.72 → 6.55–7.16 ms；rows 80 21.39–23.39 → 17.79–20.84 ms。
  - 前向+反向：rows 1 7.98–9.11 → 2.87–3.05 ms（2.6–3.0×）；rows 8 13.0–14.3 → 7.37–8.34 ms
    （1.67–1.81×）；rows 32 28.1–29.5 → 25.2–26.4 ms（1.10–1.17×）；rows 80 64.2–68.3 →
    61.4–67.2 ms（0.96–1.06×，与旧路径大致打平）。
- **用例 5 条**（`ops/linear_transposed_graph_sprint283_wbtest.mbt`）：小行数 rank-2 前向逐位 +
  闭式反向（覆盖 4 行/4 列的 tile 与余数）；`rows=66` rank-3 恢复形状 + 精确反向；`no_grad`
  仍为叶子且与 `add(matmul(x,w.t()),b)` 逐位一致；冻结权重只给 `x` 回梯度；权重 `set_at`
  后旧图被版本守卫拒绝。ops 用例 435 → 440，全仓 native 1711 → 1716。
- 文档：`docs/benchmarks.md`、`docs/limits.md`、`docs/roadmap.md` Phase 88、
  `.csiv/evidence/s283-linear-transposed-graph-node.md`；新增 `cmd/linearbench`。

## [0.1.437] - 2026-12-30

### 性能 —— `concat` 从逐元素坐标改为连续块拷贝，KV-cache 拼接不再按元素算步长

- **根因。** `ops.concat` 对输出每个元素都 `coords_of` 分配坐标数组、再按 strides 做一次
  点积，70 KB 的 KV-cache 追加被算成 12.6 ms/步（下游 issue #8 的 `kv_concat` 桶）。
  张量恒连续（模块不变量），沿 `dim` 拼接实际上只是对每个外层块做「先抄 `a` 的整块、
  再抄 `b` 的整块」。
- **修法。** 新增 `concat_copy_block`（四路展开 + 余数循环的 `unsafe_get`/`unsafe_set`），
  前向按 `outer = prod(shape[:d])`、`inner = prod(shape[d+1:])` 直接搬
  `a_len * inner` 与 `b_len * inner` 个连续元素；反向用同一块循环把上游梯度切回 `ga`/`gb`。
  参数校验、零长轴/零长块（拷贝 0 个元素）、负 `dim` 与 dtype 规则不变，数据搬移顺序与旧
  实现逐位相同。
- **同进程 A/B 实测**（native release，`cmd/concatbench`，5 轮 × 500 次取最快，3 次运行范围）：
  `hd=96,S=22` 旧 0.959–2.648 ms/call → 新 0.029–0.061 ms/call（26–44×），16 次/步
  0.46–0.97 ms；`hd=64,S=12` 旧 0.408–0.943 ms/call → 新 0.009–0.022 ms/call（18.7–67×），
  16 次/步 0.14–0.35 ms；三次 `mismatches = 0`。
- **用例 4 条**（`ops/concat_block_copy_sprint282_wbtest.mbt`）：rank-3 中间轴 `[2,2,3]+[2,1,3]`
  逐元素与反向非均匀梯度；负 `dim` 尾轴；零长块与空外轴；rank-1 覆盖四路展开与余数。
  ops 用例 431 → 435，全仓 native 1707 → 1711。
- 文档：`docs/benchmarks.md`、`docs/roadmap.md` Phase 87、`.csiv/evidence/s282-concat-block-copy.md`。

## [0.1.436] - 2026-12-30

### 能力 —— `scaled_dot_product_attention_4d` 原生支持 GQA / MQA，并修正 F64 掩码 dtype

- **GQA。** 旧 4-D 入口要求 key/value 的头数与 query 完全相等，下游 MiniMind-3 的
  `q=[b, 8, t, hd]`、`k/v=[b, 4, s, hd]` 直接 `ShapeMismatch`。现在允许 `H_kv` 整除
  `H`：第 `qh` 个 query 头共享第 `qh / (H / H_kv)` 个 KV 头（连续分组，与 PyTorch
  `enable_gqa` / `nn.MultiheadAttention::new_grouped` 同一映射）；`H_kv == H` 时仍走
  原逐头路径，数值不变。
- **F64 掩码修正。** `causal_block` / `combined_block` 以前硬编码生成 `F32` blocker，
  F64 query 配 `causal=true` 或 BOOL mask 会报 `DTypeMismatch: f64 vs f32`；现在 blocker
  dtype 跟随 query dtype。
- **用例 3 条**（`ops/attention_gqa_sprint281_wbtest.mbt`）：2 批 4 query 头 / 2 KV 头，
  带 causal 与 `[B,H,T,S]` BOOL mask，与显式复制 K/V 为 4 头的旧入口逐位相同；
  `q=[1,4,2,2]`、`k/v=[1,2,3,2]` 的梯度按组累加后与展开版梯度之和一致；`H_kv` 不整除、
  key/value 头数不一致仍抛 `ShapeMismatch`，空批返回 `[0,4,3,3]` 空张量。全仓 native
  1704 → 1707。文档：`docs/limits.md`、`docs/usage.md` §8.11、`docs/roadmap.md`
  Phase 86、`.csiv/evidence/s281-attention-gqa.md`。

## [0.1.435] - 2026-12-30

### 性能 —— `linear_transposed` 在 65 行以上也免转置，大批量 prefill 直接走 tiled 内核

- **0.1.433 的边界。** `1 <= rows <= 32` 的无记录推理已经不物化 `weight.t()`，但
  prefill 常见的 65/128 行仍回退 `matmul(x, weight.t())`，每次先把 `[n, k]` 权重整块转置。
- **修法。** 权重按 `[n, k]` 行主序存放，正好就是 `matmul_kernel_into` 期待的转置右操作数
  布局（`btd[j, p]`）。无记录且 `rows >= 65` 时直接对 `weight.data` 调 4x4 tiled 内核，
  跳过转置副本与中间缓冲；`1 <= rows <= 32` 仍走八输出一组的行内核。`33..64` 继续回退：
  该区间 `matmul` 走 `matvec` 行路，其 8 项一组更新与 tiled 内核会在末位重新结合（实测差
  1 ulp），且 0.1.433 已测 wasm 64 行行内核慢于已转置 `matvec`；需要建图时照旧回退保留 tape。
- **同会话实测（768x768，`no_grad`，对 `add(matmul(x, w.t()), b)`，6 轮最快）。** native
  `rows = 65/96/128/256` 分别 1.31×/1.25×/1.13×/1.07×；wasm 分别 1.34×/1.14×/1.09×/1.16×；
  两侧最大绝对差均为 `0`。
- **用例 4 条**（`ops/linear_tiled_rows_sprint280_wbtest.mbt`）：`rows = 64/65/80/96/129`
  带 bias 与 `matmul(x, w.t()) + b` 逐位相同；`rows = 67, k = 19, n = 37` 非整除 tile 逐位
  相同；rank-3 `[8, 9, 7]` 恢复 `[8, 9, 13]` 逐位相同；`rows = 80` 且权重需梯度时仍记录并
  按闭式精确回填 `dX`/`dW`。ops 用例 487 → 491，全仓 native 1700 → 1704。
- 文档：`docs/limits.md` 解码行、`docs/architecture.md`、`docs/benchmarks.md`、
  `docs/roadmap.md` Phase 85、`.csiv/evidence/s280-linear-tiled-rows.md`。

## [0.1.434] - 2026-12-30

### 修复 —— `Tensor::contiguous()` 不再在图中间断链（issue #6 / N-G12）

- **现象。** `matmul(w, x.t()).transpose(0, 1).contiguous()` 的 `requires_grad` 在
  `contiguous()` 处从 `true` 变成 `false`，随后 `backward()` 抛
  `backward() called on a tensor that does not require grad`；下游 tied lm_head 的
  `matmul(embed, xᵀ)` 因此只能加绕行分支。根因：`contiguous()` 以前直接
  `from_data(self.data.copy())`，既未登记 parent 也没透传 `grad_fn`。
- **修复。** `Tensor::contiguous()` 改为复用 `Tensor::copy()`：保留 `requires_grad`
  （`no_grad` 下不记录）、独立缓冲、登记 `self` 为 parent、`grad_fn` 把上游梯度原样
  累加回源张量；`detach()` 仍是共享缓冲且断链的入口。
- **用例 4 条**（`ops/contiguous_grad_sprint279_wbtest.mbt`）：issue #6 探针链
  `matmul(w, x.t()).transpose(0, 1).contiguous()` 的 `requires_grad` 与 `sum(z).backward()`
  对 `w` 的逐元素梯度 `[6,8,10,12]×3` 精确断言；矩形转置视图带非 1 权重时 `dX`
  逐元素回填 `[10,30,50,20,40,60]`；`no_grad` 下 `contiguous` 保持 `requires_grad=false`
  且 `graph_size == 1`；副本仍拥有独立缓冲。ops 用例 483 → 487，全仓 native 1696 → 1700。
- 文档：`docs/limits.md`「副本与链路」行更新、`docs/roadmap.md` Phase 84、
  `.csiv/evidence/s279-contiguous-grad.md`。
## [0.1.433] - 2026-12-30

### 性能 —— `linear_transposed` 多行推理不再每次重转置权重，行内核改成八输出一组

- **起因。** 0.1.432 的拷贝免费路只放行 `rows == 1`；`2 <= rows <= 64` 的无记录推理仍回退
  `matmul(x, w.t())`，而 `w.t()` 每次调用都会重新物化一份 768x768（4.7 MB）转置副本。
- **第一次实现失败并纠正。** 逐行直接调原来的 `linear_row_into`（一次一个输出、单累加链）
  比在已转置权重上跑 `matmul` 慢约 3.4 倍（`m = 1` 516 µs vs 142 µs）。本版把
  `linear_row_into` 改成「一次八个输出行、八个独立累加器」：`while j + 8 <= n` 共享一次
  `x[p]` 载入服务八行 `w`，`j < n` 的余数仍走原标量循环；每个输出仍按 `p` 升序单链累加，
  与 `matmul(x, w.t())` **逐位相同**（最大绝对差 0）。
- **快路扩到 `1 <= rows <= 32`。** `ops.linear_transposed` 在无记录（`no_grad` 或两操作数都
  不要求梯度）且 `rows <= 32` 时逐行调行内核，不再物化 `w.t()`；`rows >= 33`、`rows == 0`
  或需要记录时仍回退保留 tape。阈值取 32 而不是 64：native 在 64 行仍赢 1.26×，但 wasm 在
  64 行是 0.84×，32 是两个后端都赢的最大二次幂。
- **实测（同会话探针，768x768 权重，对旧内联 `matmul(x, w.t())`）。** native：
  `m = 1` 13.7×、2 行 15.1×、4 行 5.2×、8 行 4.6×、16 行 2.2×、32 行 1.37×；
  wasm：1..32 行分别为 4.8× / 2.5× / 5.6× / 3.5× / 1.6× / 1.57×。
- **用例 4 条**（`ops/linear_transposed_rows_sprint278_wbtest.mbt`）：`rows = 2,3,16,32`
  带 bias 与 `matmul(x,w.t())+b` 逐位相同（`k=7,n=13`，含八行块与 5 行余数）；边界
  `1/32/33/64` 两侧逐位相同；`rows=4` 且 `x`、`w` 都需梯度时仍记录且 `dX`/`dW` 对闭式
  求和逐位相同；rank-3 `[2,3,7]` 多行输出形状与值逐位相同。ops 用例 479 → 483，全仓
  native 1692 → 1696。
- 文档：`docs/limits.md` 解码行更新、`docs/architecture.md` 补段、`docs/benchmarks.md`
  新一节；证据 `.csiv/evidence/s278-linear-rows.md`。

## [0.1.432] - 2026-12-30

### 性能 —— 解码投影不再复制权重：`nn.Linear` 每步前向省掉一次 4.7 MB 的转置

0.1.430 与 0.1.431 先后把 tiled 内核与单行 `matvec` 的内层越界检查去掉，算术侧到顶了。
但下游的解码是一步一行（`m = 1`），走的不是 tiled：`nn.Linear::apply` 一直是
`matmul(x, weight.t())`，而 `Tensor::t()` 会**物化**转置副本——于是每次投影都先把整张
768x768 权重（4.7 MB）搬一遍再算乘。同会话 A/B（native release，两侧各跑两轮、每轮取 5
次中最快、再取两轮较小值，2026-12-30）：`[1,768]` 过一次 768x768 `Linear` 8.64 ms，其中
`w.t()` 单独 8.47 ms，而乘积在**预先转置**的权重上只要 0.11 ms。转置本身也不便宜：
`permute_data` 是逐元素的通用换轴（每个元素做 `flat / out_strides[d] % out_shape[d]`
的 div/mod），去掉它、只做裸双重循环只要 3.62 ms——div/mod 一项就值 4.8 ms。

三处改动，各有自己的判据：

| 改动 | 判据（哪条测试会红） | 实测 |
|---|---|---|
| `transpose2d_into` 改 16x16 分块 + `unsafe_get`/`unsafe_set` | 与手写转置逐位相同（含 `[17,19]` / `[31,5]` / `[5,31]` / `[97,131]` 四种非整除尺寸，转置两次回原样） | 768x768 裸数组 3.62 -> 1.77 ms；blocked 4/8/16/32/64 = 1.98/1.80/1.77/2.30/2.76，16 最优 |
| `permute_data` 加秩 2 快路（同一套分块） | 同上，`t()` 走的就是这条路 | `w.t()` 8.47 -> 2.28 ms（3.7x） |
| 新增 `ops.linear_transposed` + `nn.Linear::apply` 改用它 | 与 `matmul(x, w.t())` **逐位**相同（实测 768 个输出的最大绝对差为 `0`，不是「接近」） | `Linear::apply` 8.64 -> 2.74 ms（记录开着，3.2x）/ **9.27 -> 0.266 ms（`no_grad` 里，34.8x）** |

`ops.linear_transposed(x, weight, bias)` 的权重按 `[out, in]` 传——就是 `nn.Linear` 存的那
个方向、也是 PyTorch state dict 给的方向。它不能叫 `linear`：`ops.linear` 已经在用
`[in, out]`（IR 的 `exec.mbt` 依赖它），同名不同方向会变成静默的错答案。

不复制的那条路只在**这一次调用什么都不会记**的时候走：`@core.is_grad_enabled()` 为假，
或两个操作数都没说 `requires_grad`；而且只有一行输入。判据是记录状态而不是两个 flag——
`nn.Linear` 的权重是构造时就 `requires_grad = true` 的，只看 flag 会让每一个默认层在推理时
也永远留在慢路上（这是本版第一版实现差点犯的错）。要记录时回退到 `matmul(x, w.t())`，
tape 与原来一模一样，训练的梯度不受影响。

新用例 13 条（`ops` 10、`nn` 3），全仓 1691（默认 wasm-gc）/ 1692（native）全绿。3 处定向
破坏 3/3 杀：丢掉行内积最后一项（断言红）、去掉记录闸门（`y.requires_grad` 变 `false`，断言
红）、让秩 2 快路原地不动不换位（转置用例红）。

## [0.1.431] - 2026-12-30

### 性能与修复 —— 单行 `matvec` 同样去掉内层越界检查，修复 0.1.430 的 wasm 缩放带违约

- **0.1.430 的 CI 事故。** 0.1.430 只把 `m >= 65` 的 tiled 内核改成无检查访存，wasm 上
  `128×128` 快了约 3 倍；而 PC-1 的 `scaling matmul, 8x flops (wasm)` 拿 `64×64`（`m <= 64`，
  走逐行 `matvec`）作分母、`128×128`（tiled）作分子，比值从约 8 掉到 **2.77**，跌破承诺带
  `[4, 12.5]`，CI 的 Bench + memory probe 作业红（Release 成功，mooncakes 0.1.430 仍已发布）。
- **修法：两条路同步去掉越界检查，不放宽承诺带。** `matvec_into` 的八行块循环
  （`p + 8 <= kk`）与余数循环（`p < kk`）里，`x` / `bd` 的读与 `out[o_off + j]` 的读改写
  改用 `Array::unsafe_get` / `Array::unsafe_set`；索引由 `p + 8 <= kk`、`p < kk`、`j < n`
  与调用方偏移（`o_off` / `x_off`）保证。数学不变：八项仍写进同一条按 `p` 升序的左结合链，
  与逐项 `p` 升序求和**逐位相同**。
- **实测（同会话 A/B，先测 0.1.430 再换回本版）。** wasm `[64,64]@[64,64]` 436.5 → 244.6 µs
  （1.78×）、`[1,768]@[768,768]` 712.5 → 428.0 µs（1.66×）；native `[64,64]@[64,64]`
  182.8 → 81.1 µs（2.25×）、`[1,768]@[768,768]` 336.4 → 167.8 µs（2.00×）。PC-1 缩放比
  wasm 2.90 → **4.64**（回到带内），native 6.12 → 10.57（带内）。tiled 路径本身未改。
- **用例 4 条**（`ops/matvec_unchecked_sprint276_wbtest.mbt`）：`[1,19]@[19,5]` 八行块两次 +
  3 步余数与手写 `p` 升序和逐位相同；`[1,7]@[7,3]` 纯余数；`[2,1,3]@[3,4]` 批量偏移且两批互为
  相反数；`[3,5]@[5,2]` 多行行偏移。ops 用例 469 → 473，全仓 native 1679 → 1683。
- 文档：`docs/limits.md` §4 新行、`docs/architecture.md` 两条前向路线补 `matvec` 一段、
  `docs/benchmarks.md` 新一节；证据 `.csiv/evidence/s276-unchecked-matvec.md`。
## [0.1.430] - 2026-12-30

### 性能 —— tiled 内核的「更高分块」已被 0.1.429 否决，紧随其后的真实收益是去掉内层越界检查

- **分块高度复核后保持 4×4。** 在 0.1.429 / S274（`8x4` 独立探针、f32 存贮权重）之外，本版
  把 5×4 / 6×4 / 8×4 放进同一进程交替 A/B（同形状多轮取最小）：相对 4×4 没有稳定收益，
  差异落在同机 10–25% 抖动内；`p` 循环展开 2 / 4 倍同样无收益或变慢。**保持 4×4 分块**。
- **内层访存改用无检查访问。** `matmul_kernel_into` 的主循环每一步读 8 个 `Double`、每块写回
  16 个，原先每次读都带越界检查；改为 `Array::unsafe_get` / `Array::unsafe_set`，索引由
  `i + 4 <= m`、`j + 4 <= n`、`p < k` 三层循环条件（以及 `ld >= k`）保证。数学未变：每个累加器仍按
  `p` 升序累加，4 列整块的结果与手写参考和**逐位相同**；余数列/行仍走 `dot_transposed`。
- **实测（native release，同进程 A/B）。** 内核级 4×4 带检查 3.36–4.84 → 无检查 5.22–6.90 GFLOP/s；
  完整 `Tensor` 路径 `@ops.matmul` 同会话前后对照六个形状 1.08–2.21×：
  `[128,784,128]` 7.32 → 5.14 ms、`[256,512,256]` 20.34 → 16.47 ms、`[128,768,768]` 47.48 → 43.85 ms、
  `[256,768,768]` 115.81 → 52.46 ms（2.21×）、`[512,512,512]` 86.80 → 43.21 ms（2.01×）、
  `[1024,256,256]` 44.62 → 23.50 ms（1.90×）。同机抖动仍在，但方向一致。
- **用例 4 条**（`ops/matmul_unchecked_tile_sprint275_wbtest.mbt`）：`m = 68, k = 5, n = 8`
  整块逐位相同；`m = 66, k = 1, n = 6` 行列余数容差 `1e-12`；`[68,5] @ [5,8]` 反向
  `dA`/`dB` 对显式求和容差 `1e-12`；`[2,68,5] @ [5,8]` 批量偏移串联且两批输出不同。
  ops 用例 465 → 469，全仓 native 1675 → 1679。
- 文档：`docs/architecture.md` 两条前向路线与分块说明、`docs/limits.md` §4 重写 tiled 天花板一行、
  `docs/benchmarks.md` 新一节；证据 `.csiv/evidence/s275-unchecked-tile.md`。

## [0.1.429] - 2026-12-30

### 变更 —— 0 长度是形状不是错误；两条「还能再快」的路先量成负收益

本版**没有性能改动**：两个候选在同一天的探针里都被量成负收益（数字在下）。发出去的是
下游清单里最后两个 P3，加一张把「为什么这版不发性能」写死在本仓的边界表。

**行为变更（N-G9）**：`causal_mask` / `causal_forbid_mask` 接受长度 `0`，返回同形状的
空掩码（`[0,S]` / `[T,0]`，`data` 长度为 0）；负长度仍然抛 `InvalidArgument`，消息由
`… needs positive lengths` 改为 `… needs non-negative lengths`。0.1.407 起拒 `0` 的理由是
「空掩码会把每个 key 都遮蔽」，但那只在 `T > 0` 而掩码为空时成立——那种情况形状先对不上；
空批与「还没进过 key 的前缀」都是真实形状，掩码交给 `masked_fill` / `sdpa_4d` 就是
「没有位置要填」。**对调用方可见的差别**：此前给 `causal_mask(0, S)` 写 `catch` 的地方，
现在拿到一张空张量而不是 `InvalidArgument`。

**文档（N-G10）**：`ops.sort` 写明 eager 一次返回 `SortResult`（值 + 下标），图里是
`Sort` / `Argsort` 两个节点、各排一次。

### 性能 —— 两条备选的实测（都不采纳）

- **加高 tile（8x4）**：`[128,784]@[784,128]` 6.21 → 5.08 ms（1.22×）、
  `[64,768]@[768,768]` 16.94 → 14.83（1.14×），但 `[128,768]@[768,768]` 34.16 vs 34.17
  打平，而 `[128,128]@[128,128]` 0.638 → 0.775、`[256,784]@[784,128]` 9.35 → 10.98
  **反而更慢**。没有普适解。
- **权重换 `f32` 存贮（字节减半）**：八行块 `matvec` 在 `[768,768]` 权重上 f64
  `0.210 ms`（`22.5 GB/s`）vs `Array[Float]` 打包 `0.267 ms`（`8.8 GB/s`），`0.79×`——
  字节省了一半，逐元素 `to_double()` 全吃回去。
- 结论进 `docs/limits.md`：`m >= 65` 的 tiled 内核 `4.1–6.6 GFLOP/s` 是**标量核的算术
  上限**，再快要 SIMD（N-G7）。

### 兼容性

- 掩码的 `0` 长度从「拒绝」变成「空掩码」；函数名、形状推断、dtype、图里的节点都不变。
- `moon.mod` 版本 `0.1.429`。

## [0.1.428] - 2026-12-30

### 性能 —— 解码的瓶颈从「算术」换成「字节」，再把字节搬到带宽天花板上

0.1.425 把 `m = 1` 的 `matmul` 从转置副本里救出来之后，实测给出一个明确的上限：
`[1,768] @ [768,768]` 读 4.7 MB 用了 0.52 ms，等于单线程流式带宽的 82%。本版做两件事，
一件把这条线上剩下的 18% 拿走，一件把另一条被同一次测量捎带出来的成本拿走。

- **八行权重一次进流水线。** `matvec_into` 原先一次只处理一行 `b`（`out[j] += x[p] * b[p][j]`），
  一条累加链等一条加载；改成八行一起：`out[j] += x[p]·b[p][j] + … + x[p+7]·b[p+7][j]`。
  每一项仍按 `p` 升序加进 `out[j]`（表达式本身就是左结合的链），所以结果与逐行版**逐位相同**，
  变的只是同时有多少条加载在路上。实测（native release，同机同会话）：单行 11.7 GB/s、
  八行 24.1 GB/s，而同机纯 `Σ` 扫描的读带宽上限是 24.7 GB/s。走完整 `Tensor` 路径：
  `[1,768] @ [768,768]` 0.4346 → 0.2109 ms（2.06×），`[1,1024] @ [1024,1024]` 0.835 → 0.403 ms。
- **`m <= 64` 的行共享同一遍权重。** 同一次测量里看到 tiled 内核在 `m` 很小时是**固定成本**主导：
  `m = 2` 花 4.66 ms、`m = 8` 花 5.51 ms——它先把 `b` 转置成 4.7 MB 的顺排副本，再走一遍分块，
  而两行的活根本摊不动这份拷贝（`m = 2` 只有 1.9 GFLOP/s）。改成逐行调用同一个 `m = 1` 内核，
  每行各自读一遍 `b`，但每遍都在 22 GB/s 上跑。实测 `[m,768] @ [768,768]`：`m = 2` 4.66 → 0.42 ms
  （11×）、`m = 4` 4.56 → 0.84 ms（5.4×）、`m = 8` 5.51 → 1.73 ms（3.2×）、`m = 16` 6.88 → 3.44 ms、
  `m = 32` 10.1 → 6.85 ms、`m = 64` 16.75 → 13.57 ms（1.23×）、`m = 65` 仍走 tiled（15.6 ms）、
  `m = 128` 两路打平（约 27.5 ms）——阈值 64 取的是交叉点 128 的一半，留了一倍余量。
  **反向不跟着改**：`dB` 要累加 `m` 个整矩阵更新，逐行重读 `b` 在那里是错的，所以反向仍走 tiled
  内核，只有前向换路线（两条路线数学等价，前向在 `m = 1` 与 `m <= 64` 上与 `m = 1` 内核逐位一致）。
- 用例 7 条：`m = 64` 与 64 次 `[1, k]` 调用**逐位相等**（用非二进制精确值的数据，顺带证明 64 行确实
  还在行路上——把阈值改成 63 会让这条红在最后一位）、`m = 65` 与行路差 < 1e-12、`k = 11`（八行块
  与余数都跑到）与测试里手写的 `p` 升序求和逐位相等、多行双向反向（梯度取 `(2,3)/(1,-2)` 而非全 1）、
  `k < 8` 的纯余数循环 + `n = 1`、批量多行每批落在自己的偏移、零行与 `NaN` 不被跳过。
- 定点破坏 10 处 10 杀、无 `PATCH-MISS`、无存活（块内相邻行串位两条、块步长 7、余数步长 2、
  阈值 64→63、行路输入/输出偏移各一条、批量输出/输入偏移各一条、批量 `m = 1` 支读第 0 批）。
  其中阈值那条杀在 `19.819 != 19.819000000000003`：两种路线真的只差最后一位，判据靠的就是这一点。
- `m >= 2` 的 tiled 内核本身仍是 1.8–2.6 GFLOP/s（`m = 8` 时 5.3 ms），本版没动它；它要的是寄存器
  分块的重新设计（把 `out` 的读改写也搬进寄存器、`j` 轴分块让 `out` 块留在 L1），不是常数调优。
## [0.1.427] - 2026-12-30

Sprint 272（src）：回应收件箱 #3（N-G11）——`dtype` 是**存贮位宽**，不是内核位宽。
`Tensor.data` 恒为 `Array[Double]`，所有算子在 f64 上累加，写回时经 `DType::cast_value`
舍入一次；所以换 `f32` 既不省内存也不提速（下游同规模 matmul 实测 f32 比 f64 慢约 17%）。
这条此前只散落在 `docs/architecture.md` 的设计要点里，使用文档没有明说，下游按
「f32 应该更快」去试才撞上。本版把它写成有可执行判据的边界。

### 新增 / 改动

- `ops/dtype_storage_width_sprint272_wbtest.mbt`（新，3 条）：
  ① `f32` 存 `0.1` 得到 `0.10000000149011612`（仍在 8 字节 double 里），`f64` 保留原 double；
  ② `f32` 的 `[4,3] @ [3,4]`（每行 `1 + 2⁻²⁴ + 2⁻²⁴`）得 `1 + 2⁻²³`（`1.0000001192092896`）——
     f64 累加后一次舍入的结果；若内核在 f32 上逐步舍入，第一步 `1 + 2⁻²⁴` 按半到偶回到
     `1.0`，答案会是 `1.0`（用例同时断言逐步 f32 确实得 `1.0` 且 `f32` matmul 与它不等）；
  ③ `f32` matmul 结果逐元素等于「同样的输入值按 `f64` 算完再 `cast_value`」，反向梯度
     缓冲是未舍入的 f64（`dX = ones @ Wᵀ` 每行等于 `W` 各行在 f64 里的和）。
- `core/dtype.mbt`：`DType` 文档注释改写为「storage width, not a compute width」，点明语义与边界；
- `docs/limits.md` §1 新增「dtype 是存贮位宽，不是内核位宽」一行（行为 + 三条可观测量 + 证据文件，
  并指向 issue #3 / #2 的提速另立项）；
- `docs/usage.md` §2 张量条目下补一条「dtype 是存贮位宽，不是内核位宽」提示；
- `docs/architecture.md` §2 设计要点 1 补「代价写在明处」一句；
- `.csiv/upstream/` 收件箱 #3 的回复草稿（见下）。

### 判据 / 实测

- `moon test --target native -p ops`：458/458（ops 392 → 395）；全仓 native 1668/1668（1657… 0.1.425 起 1665 → 1668）。
- 定向破坏 1 处：把 `core/dtype.mbt` 的 `F32 => Float::from_double(value).to_double()` 改成恒等 →
  新用例「f32 rounds on storage…」在 `f32 storage kept the double-precision 0.1; cast_value did not run`
  处红、`matmul` 探针也红（另有一批既有 f32 用例同红）；恢复后 458/458 全绿。
- 文档门禁：README 同步无漂移；`moon fmt --check` 根与 `testing/` 均 rc=0。

### 已知边界（不修）

- 真正的提速（SIMD / 32 位内核、BLAS 接入）是 issue #2（N-G7）的独立立项，不在文档版里顺手声称；
  本版只把「f32 不快」从口头提醒变成可被测试复核的事实。
- 收件箱 #3 的回复只落到草稿（`.csiv/upstream/replies/i-3.md`），`--submit` 才发到 GitHub；
  是否公开评论由维护者点一次头，不由本版代发。

## [0.1.426] - 2026-12-30

Sprint 271（perf/gate）：0.1.424 升 mtest 钉时留下一条 minor——`check_release_ready` 的
`testingPin` 只核主模块版本钉，而 `walkzzz/mtest` 的当前钉是三处手写（`testing/moon.mod`、
`tools/mtest.mjs`、`docs/mtest.md`），任一处漏改都没人拦。本版把这条 minor 收掉，并按
`csiv-runtime`（2.9.6）技能口径跑通开工 / 收工流程（上游 watch、收件箱 triage 落账）。

### 新增

- `scripts/check_release_ready.mjs`：`mtestPinProblem(testingText, toolsText, docText)` +
  `facts.mtestPin`。`testing/moon.mod` 的 `walkzzz/mtest@x.y.z` 是权威，
  `tools/mtest.mjs` 的 `const MTEST_PIN = 'walkzzz/mtest@x.y.z'` 与 `docs/mtest.md` 的
  「当前 mtest 钉：`walkzzz/mtest@x.y.z`」行必须与它一致；缺常量 / 缺锚点行 / 不一致各报一句。
  无 `testing/` 的检出记 `present:false` 跳过。
- `tools/mtest.mjs`：新增 `MTEST_PIN` 常量，启动时先核 `testing/moon.mod` 含有 `"${MTEST_PIN}"`，
  不一致直接退出 1（运行期就拦，不等发布门）。
- `assets/upstream.json`：声明本仓上游跟踪（`torch` → `.` @ `origin/main`），
  `python -m csiv_runtime upstream watch --project .` 不再需要 `--repo`。
- `.csiv/upstream/`：`inbox triage` 对两条 open issue（#3 N-G11 f32 位宽、#2 N-G7 matmul 性能）
  的分诊计划与账本（2 条 `route: clarify`）。
- `docs/mtest.md`「钉与门禁的关系」：新增「当前 mtest 钉」锚点行与三方核对说明；`docs/ci.md` 同步。

### 判据 / 实测

- 三方一致：`node scripts/check_release_ready.mjs` → `ok: true`，
  `mtestPin: {pin: "0.1.91", toolsPin: "0.1.91", docPin: "0.1.91", ok: true}`；
  `--self-test` 新增 good / toolsStale / docMissing 三态断言。
- 两类真实漂移各演一次（改完即复原）：把 `MTEST_PIN` 改成 0.1.90 → `node tools/mtest.mjs` rc=1
  （`MTEST_PIN=walkzzz/mtest@0.1.90 与 testing/moon.mod 的 walkzzz/mtest@0.1.91 不一致`）且
  `check_release_ready` rc=1；把 docs 的当前钉行改成 0.1.90 → `check_release_ready` rc=1
  （`docs/mtest.md 的当前 mtest 钉 0.1.90 与 testing/moon.mod 的 walkzzz/mtest@0.1.91 不一致`）；
  复原后两者 rc=0。
- `node tools/mtest.mjs`：`[mtest] total=28 passed=28 failed=0`（套件内容未改，结果不变）。
- csiv-runtime 2.9.6 开工：`upstream watch` PASS（torch 最新）；`inbox list` 2 条 open issues，
  `inbox triage` 已落账（`.csiv/upstream/ledger.jsonl`）。首次 watch 报 `fetch-failed`：
  本地 tag `v0.1.205` 与远端同名 tag 指向不同提交导致 `git fetch --tags` rc=1；把本地 tag 对齐
  远端（`536194b`）后 `git fetch --quiet --prune --tags` rc=0、watch PASS。

### 已知边界（不修）

- mtest 是否有更新版（注册表 latest）不在本门里查：本门只核三处手写钉互相一致；查上游最新版
  属于 `csiv upstream` / 人工升钉流程，不把网络依赖引进入发布门。

## [0.1.425] - 2026-12-30

Sprint 270（src）：解码形状的 `matmul` 不再为空转的转置付钱。`[1, K] @ [K, N]` 是解码一个
token 时每个投影的**唯一**形状，而通用 tiled 内核为了让左右操作数都顺排，会先把右操作数
转置成 `[N, K]` 副本 —— 一份 `K * N` 个 double 的拷贝（768² 的权重是 4.7 MB），每次调用都做一次，
而左边只有一行，**复用次数是 1**，这份拷贝一次也摊不掉。

`ops/matmul.mbt` 加 `matvec_into`（左操作数一行时直接按行读 `b`，累加器留在一条连续行里，
不建转置副本）与 `row_dots_into`（`dA = G @ Bᵀ` 的一行形式，按 `b` 自己的行读），rank-2 与批量
两条路径的 `m == 1` 分支都改走它们；`m == 1` 的批量路径连 `k * n` 的转置 scratch 都不再分配。
其余形状仍走原来的 tiled 内核（4x4 寄存器分块 + 显式 `ld`），求和顺序不变。

### 实测（native release，同一台机器、同一次会话内 A/B，探针用完即删）

| 形状 | 之前 | 之后 | 倍数 |
|---|---|---|---|
| `[1,768] @ [768,768]` | 5.85 ms（0.20 GFLOP/s） | 0.52 ms（2.26 GFLOP/s） | 11.2× |
| `[1,784] @ [784,128]` | 0.266 ms | 0.103 ms | 2.6× |
| `[1,1024] @ [1024,1024]` | 14.65 ms | 1.10 ms | 13.3× |
| `[8,768] @ [768,768]` | 6.05 ms | 6.50 ms | 不变（噪声内） |
| `[128,784] @ [784,128]` | 4.95 ms | 6.15 ms | 不变（噪声内） |

现在 `[1,768] @ [768,768]` 要把 4.7 MB 的权重读一遍，0.52 ms 对应 **9.0 GB/s**；同一轮探针
里一个纯 `Σ` 扫描的同尺寸缓冲区是 **11.0 GB/s**。也就是说这条路径已经走掉单线程流式带宽的
**82%**，剩下的是带宽而不是算术 —— 再快要么 SIMD，要么 `f32` 存贮（N-G11 实测「f32 内核位宽
不赚」讲的是计算，不是这条带宽受限的读）。

### 变更

- `ops/matmul.mbt`：`matvec_into` / `row_dots_into` 两个包内助手；rank-2 `m == 1` 分支自带
  反向（`dA` 逐行点积、`dB` 外积），批量 `m == 1` 分支不再分配转置 scratch。
- `ops/matvec_sprint270_wbtest.mbt`：7 条用例 —— 手算值、与通用内核**逐元素**比对（把同一行喂成
  `m = 2`，第 0 行由 tiled 内核算）、非均匀梯度下的双向反向（全 1 梯度会让「用 `g[0]`」和
  「丢掉 `j`」两种错法看起来都对）、批量（rank-2 与 rank-3 右操作数各一条）、`NaN` / 零行、
  `k = 0` 与 `n = 1` 边界。
- `ops` 用例 385 → 392，全仓 1657 → 1665（native；默认 wasm-gc 1664）。
- 9 处定向破坏 9 杀，无 `PATCH-MISS`、无存活（见 `.csiv/evidence/s270-decode-matvec.md`）。
- `docs/limits.md` §4 加一行「单行 `matmul` 是带宽受限」；`docs/architecture.md` 补两条 `matmul`
  路线的分工；`docs/roadmap.md` Phase 75。

## [0.1.424] - 2026-12-30

Sprint 269（perf/gate）：外部测试套件的 mtest 钉从 `0.1.90` 升到 `0.1.91`（该版本在注册表
`build_status=success`）。升钉前先用新版本跑过一遍：`node tools/mtest.mjs` 得 `total=28 passed=28`、
manifest 指纹不变（`shape=[2, 2] lr=0.1 grad=on registered=0`），说明 `0.1.90 → 0.1.91` 对 MTorch
的公开 API 没有破坏性变化。主模块源码零改动，四目标口径不变。

### 变更

- `testing/moon.mod` 钉 `walkzzz/mtest@0.1.91`；`docs/mtest.md` 五处、`tools/mtest.mjs` 的当前钉
  一处同步。`tools/mtest.mjs` 里「moonc 2026-11-26 rc1 处理不了 0.1.90 的旧式方法语法」讲的是那一版
  的事实，保留原文；`docs/release-tags.md` 与 `docs/roadmap.md` 的 0.1.416 记录是历史，也不动。

### 未做（已登记为 minor）

- `check_release_ready` 的 `testingPin` 只核 `walkzzz/torch@<当前版本>`，**不核 mtest 钉**：
  上游发了 0.1.91、这边仍钉 0.1.90 时门禁照样绿，升级只能靠人记得。补一个 `mtestPinProblem()`
  （钉与 `docs/mtest.md` / `tools/mtest.mjs` 的当前钉三方一致）留作下一版。

## [0.1.423] - 2026-12-30

Sprint 268（缺口 G13 + G06）：参数按名枚举，模型状态与单个张量有了二进制编解码。`nn` 增加
`named_parameters` / `state_dict` / `load_state_dict` 与 `save_state` / `load_state`，`tensor`
增加 `Tensor::to_bytes` / `Tensor::from_bytes`；`Module` trait 增加 `parameter_names`，26 个实现
按路径给出名字（容器按索引、子名拼接）。用例 1642 → 1657。

### 新增

- `named_parameters(&Module)`：`(路径, 张量)` 列表，路径如 `0.weight`。重名、空名、名字数与张量数
  不等各拒一句——这三种都是模块实现的错，继续下去就是按键错配。
- `state_dict(&Module)`：同一列表的装载口径名字，`save_state` 建在它上面。
- `load_state_dict(&Module, entries)`：**按名**找槽位，与 `parameters()` 顺序无关；缺名、多名、
  重名、形状不符先判完再写，返回值是恢复的参数量。dtype 允许不同，值走 `DType::cast_value`。
- `save_state(&Module) -> Bytes` / `load_state(&Module, Bytes)`：格式标签 `mtorch-state-bin/1`，
  8 字节魔数 + 版本 + 条目数，逐条「名字 + `Tensor::to_bytes` 载荷」。装载先完整解析并校验
  尾字节，再走按名装载。
- `Tensor::to_bytes` / `Tensor::from_bytes`：`mtorch-tensor-bin/1`，头里写 dtype、device（含序号）、
  rank、各维、`requires_grad`、名字，数据一律 8 字节 `f64`，NaN 的有效位与 `-0.0` 的符号按位保留。

### 变更

- `Module` trait 增加 `parameter_names(Self) -> Array[String]`。MoonBit trait 没有默认实现，所以
  外部实现者需要补这一个方法；本仓 26 个模块与 2 个测试替身同步补齐。

### 边界

- 交付的是 `Bytes`，不是文件：本仓没有文件 IO，落盘由调用方完成。
- `save_state` 存 `parameters()`；`BatchNorm` 的 running 统计不是可训练参数，不在其中（既有口径）。

## [0.1.422] - 2026-12-30

Sprint 267（缺口 G12 第六切片）：`Cumsum` 与 `OneHot` 进图词汇表。`ir.OpKind` 59 → 61、wasm
声明 50 → 52、排除项仍 9；`ir` 用例 232 → 234、全仓 1640 → 1642（native 目标另有一条
只在该目标编译的用例，1643）。`ops` 不变。

### 新增

- `OpKind::Cumsum`（拼写 `cumsum`、arity 1、attr 0 = 轴，默认 `-1`）：执行侧直接调
  `ops.cumsum`，形状规则是「全轴保持」——前缀和不改尺寸，只判轴存在。rank 0 单独拒一句
  （`cumsum needs at least one axis`），因为 `dim_of` 在 rank 0 上只会说「dimension … out of
  range for rank 0」，那句话没有说清「没有轴」。
- `OpKind::OneHot`（拼写 `one_hot`、arity 1、attr 0 = `num_classes`）：输出形状 = 输入形状
  `++ [num_classes]`，是继 `gather` 之后第二个「输出秩 ≠ 输入秩」的算子。类数只能来自属性
  （图里没有第二个操作数可读），`num_classes < 1` 用与 `ops.one_hot` 同一句话拒绝。

### 说明 / 拒绝

- 两项都算 wasm 子集**内**：`cumsum` 是有序加法扫描（`Sum` 已在子集里），`one_hot` 是数据
  移动（不需要新 kernel）。因此 wasm 声明 50 → 52，排除理由仍是那 9 条。
- 下标**值**的形状推断看不见：`one_hot` 的越界（`>= num_classes` 或 `< 0`）只在执行时报
  `IndexOutOfBounds`；浮点下标张量由 `ops.one_hot` 的 dtype 门拒绝。两处都由
  `ir/op_coverage_wbtest.mbt` 的新用例钉住，不是靠形状。
- 两处硬编码计数（`ir/wasm_subset_wbtest.mbt` 的 `claimed`、`ir/backend_contract_sprint15_wbtest.mbt`
  的测试名与三条断言）随词汇表扩容同步改；穷举清单 `every_op()` 与拼写清单
  `sprint29_all_ops()` 各加两条。

## [0.1.421] - 2026-12-30

Sprint 266（缺口 G11 收口）：`ops` 补 `conv1d` 与 `group_norm`。G11 清单上的 `norm` / `conv1d` /
`group_norm` 三项至此全部落地。`ops` 公开函数 97 → 99、用例 376 → 385、全仓测试 1631 → 1640。

### 新增

- `conv1d(input, weight, bias, stride~, padding~)`：`[N, C, L]` 乘 `[O, C, K]` 的一维互相关，
  `bias` 可为 `None`，`stride` / `padding` 只沿 `L`；可反传。
- `group_norm(input, gamma, beta, num_groups~, eps~)`：把通道轴切成 `num_groups` 组，每组在
  「本组通道 + 全部尾轴」上归一化；`gamma` / `beta` 可 `None`；rank 2（`[N, C]`）也接受。

### 说明 / 拒绝

- `conv1d` 的两端补边由 `pad` 完成、卷积本体交给 `conv2d`，所以反向是「裁剪 + 卷积反向」：
  补出来的位置梯度为 0。`conv2d` 的 `padding` 对 `H` 与 `W` **同时**生效，直接透传会把唯一的
  行也撑开（`out_h = 2p + 1`），所以补齐必须在 `L` 轴上单独做。
- `conv1d` 没有 `dilation` / `groups`：`conv2d` 也没有，补一个只给一维的版本会让两个卷积
  在同一份文档里回答不同的问题。
- `group_norm` 要求 `num_groups` 整除通道数、`gamma` / `beta` 长度等于通道数；`eps` 的口径与
  `layer_norm` / `batch_norm` 一致（有限非负）；`C = 0` 或某条尾轴为 0（归一化集合为空）拒绝，
  而不是给 `NaN`。
- 两项都还没进 `ir` 词汇表（59 个原语、wasm 声明 50 个，均不变），边界登记在 `docs/limits.md`。

## [0.1.420] - 2026-12-30

Sprint 265（缺口 G11 剩余）：`ops.norm` —— 沿一个轴的 p-范数（`p = 1` / `2` / `+inf` / 任意有限
`p > 1`），可反传。`ops` 96 → 97 个公开函数、369 → 376 条用例。

### 新增

- `norm(t, dim~, p~, keepdim~)`：`||x||_p = (Σ|x_i|^p)^(1/p)`，`dim` 支持负轴，`keepdim` 保留归约槽。
  `layer_norm` / `batch_norm` 把 L2 范数藏在层里，此前没有任何入口能问「这一行有多长」。
- `p = 2` 走 `sqrt(Σx²)`：`norm([3,4])` **逐位**等于 `5.0`（它常被当作比较键，`4.999999999999999` 会让相等判断失手）。
- `p = 1` / `+inf` / 有限 `p > 1` 各走自己的前向；`p = inf` 的平局与 `maximum` / `minimum`
  同一条规矩（对半分），不给第一个最大值全拿。
- 全零行的梯度是 **0** 而不是 `0/0 = NaN`：那个 NaN 会被下游 `clip_grad_norm` 摊到每个参数上。
- 含 NaN 的行：前向 NaN、梯度 0；`p = inf` 也不把 NaN 咽成有限的最大值
  （`NaN > v` 两侧都是 false，必须显式判定）。

### 变更 / 拒绝

- `p < 1`（含 `p = 0`、`p = -inf`）拒绝：那不是范数（三角不等式失败），且零元素处梯度无界。
  `p = 0` 不按 torch 的「非零计数」实现 —— 那是计数，不是范数。
- `p = NaN` 单独拒绝；`p = inf` 对空轴拒绝（空集没有最大值），有限 `p` 对空轴给 `0`（空集求和是 0）。
- bool 输入按六个一元算子的同一句话拒绝（`norm on a bool tensor is not defined ...`）。

## [0.1.419] - 2026-12-30

Sprint 264（缺口 G11 剩余，第一批）：`ops` 补六个不需要轴 / 批次 / 归约的一元算子 ——
`floor`、`ceil`、`round`、`sin`、`cos`、`erf`。`ops` 90 → 96 个公开函数、362 → 369 条用例。

### 新增

- `floor` / `ceil`：`Double#floor` / `#ceil` 直通，NaN 与 ±inf 原样穿出。
- `round`：**半到偶**（`0.5→0`、`1.5→2`、`2.5→2`、`-2.5→-2`），与 `torch.round` 一致。
  平台的 `@math.round` 是半远离零（`2.5→3`），所以 tie 的情况自己判；用例里同时断言
  `@math.round(2.5) == 3` 与 `round(2.5) == 2`，照抄平台实现会立刻红。
- `sin` / `cos`：弧度。kernel 按目标分派（native `libm`、wasm/js `numerics` 的 turns 版），
  与 `tanh_kernel` 同一张判决表；梯度互为对方取负（`sin' = cos`、`cos' = -sin`）。
- `erf`：包内实现（A&S 7.1.26，`1.5e-7` 绝对误差，`erf(0)` 与 `±inf` 单列取真值），
  `native` 与 `wasm` 给同一组数；梯度 `2/sqrt(π) e^{-x²}`。
- 三个舍入算子的梯度是 **0**（分段常数），不是「拒绝反传」：量化、分桶、直通估计都要它。

## [0.1.418] - 2026-12-30

Sprint 264（嵌套模块的版本钉与格式也归门管）：0.1.416 把 mtest 外部套件放进嵌套模块
`testing/`，0.1.417 升版时它的依赖钉留在 0.1.416——主模块的 `bump_version.mjs` 只搬四处、
`check_release_ready.mjs` 没看它、根目录 `moon fmt --check` 也扫不到它。这一版把这几处空白
都补成机读约束。

### 变更

- `scripts/bump_version.mjs` 第五处目标：`testing/moon.mod` 的 `walkzzz/torch@x.y.z` 依赖钉；
  mtest 自身的版本钉（`walkzzz/mtest@0.1.90`）不许被碰；自检 `allFive` / `testingOk`。
- `scripts/check_release_ready.mjs` 新增 `testingPinProblem()` 与 `facts.testingPin`：
  `testing/moon.mod` 存在时核其主模块依赖钉等于 `moon.mod` 版本；缺钉判「缺少依赖钉」，
  不一致判「与 moon.mod 不一致」并给出修复命令；发布包没有 `testing/` 时记 `present:false` 跳过。
  自检新增 `testingPin` 三态（匹配 / 过期 / 缺少）断言。
- `scripts/check_probe_tests.mjs` 扫描目录补上 `testing/`（此前只扫主模块九个包）。
- `.github/workflows/ci.yml` 的 `mtest` 作业单列一步 `moon fmt --check`（`working-directory: testing`）。
- `docs/ci.md` / `docs/mtest.md` 同步。

### 判据

- 上线现场抓住一次真实漂移：`node scripts/check_release_ready.mjs` 在 0.1.417 树上报
  `testing/moon.mod 钉的 walkzzz/torch@0.1.416 与 moon.mod 0.1.417 不一致`（rc=1），
  这正是 0.1.417 发布后留下的空档；对齐后 rc=0。
- 过期钉不被 bump 猜着改：钉还是 0.1.416 时 `bump_version.mjs 0.1.418 --dry-run` 把
  `testing/moon.mod` 记入 `unmoved` 并 rc=1；对齐到 0.1.417 后五项全进 `changed`。
- 本版真实 bump 输出 `changed` 五项含 `testing/moon.mod`（0.1.416 → 0.1.418）。
- `check_probe_tests.mjs` 实测扫描 481 个文件 / 1545 条 `test`，`problems: []`；
  bump 前 quality-only 本地镜像 37/37。

## [0.1.417] - 2026-12-29

Sprint 263（缺口 G12 第五切片）：`IndexSelect` 进图。上一版给了 eager 内核，这一版把它接进
`OpKind` —— 词汇表 58 → 59、wasm 声明 49 → 50，形状规则独立成一条。

### 新增

- `ir.OpKind::IndexSelect`（拼写 `index_select`，arity 2，attr 0 = 轴）：形状规则把被选轴替换
  成索引长度，其余轴原样保留；索引必须是 rank-1，rank-0 数据拒。
- 执行侧直接调 `ops.index_select`，图上与 eager 是同一个内核（用例逐位对拍三组轴）。
- `Nonzero` 仍留在 eager，理由写进 `docs/limits.md` 与路线图：输出宽度由数据决定，而节点
  形状必须在前进之前声明；接线要先给上界、运行期再裁，是单独一版的事。

## [0.1.416] - 2026-12-29

Sprint 262（测试与发布链）：把 `walkzzz/mtest@0.1.90` 接入为**外部测试套件**。主模块
`moon.mod` 零改动——mtest 目前只能 native 编译（模块级依赖 `hongweifei/lua`），并进主模块
会让 wasm / wasm-gc / js 三个目标直接失效。

### 新增

- `testing/` 独立模块 `walkzzz/torch.testing`（`preferred_target = "native"`，依赖
  `walkzzz/torch@0.1.416` + `walkzzz/mtest@0.1.90`）：`suite.mbt` 的 `suite_manifest()` 指纹、
  `suite_cases_test.mbt` 的 28 条 mtest 表驱动用例、`suite_test.mbt` 的 runner 入口。
- `tools/mtest.mjs`：跨平台 runner。在仓库根写临时 `moon.work`（成员只有 `.` 与 `./testing`，
  mtest 本身仍从注册表解析）→ `testing/` 下 `moon test . --target native` → `try/finally` 删掉
  `moon.work`（`--keep` 保留现场）。`.gitignore` 追加 `moon.work`。
- `.github/workflows/ci.yml` 新增 `mtest` 作业（ubuntu-latest，`needs: quality`）：
  安装工具链 → `moon update` → `node tools/mtest.mjs`。
- `docs/mtest.md`：为什么独立成模块、怎么跑、文件清单、28 条用例表、接入踩坑记录。

### 判据

- `node tools/mtest.mjs` 实测 `[mtest] total=28 passed=28 failed=0`，
  `Total tests: 2, passed: 2, failed: 0.`，退出码 0；跑完 `moon.work` 不存在。
- 28 条分十组：逐元素二元 5、逐元素一元 8、matmul 1、conv2d 表 3（1×1 核 / pad1 的 2×2 全 1 核 /
  stride2 的 2×2 全 1 核在 4×4 上得 `[14, 22, 46, 54]`）、归约 1（sum / mean / max / argmax，
  argmax dtype 为 I32）、softmax 1、layer_norm 1、batch_norm 1、autograd 3（手算 dx `[5, 9]`、
  dw `[1, 1, 2, 2]`；叶子梯度累加 `[2, 4] → [4, 8]`；`no_grad` 阻断记录）、nn 1、
  优化器表 3（sgd / adam / adamw 各 200 步：末步 loss < 1e-4 且 w ≈ `[2, 2, 2]`，容差 1e-2）。
- 失败映射：`run_registry` 不抛异常，`suite_test.mbt` 显式断言 `summary.total == 28` 与
  `summary.failed == 0`，并逐条打印 `FAIL <name> :: <message>`；只看 `moon test` 退出码会把
  全红误读成通过。
- `manifest fingerprint` 断言指纹四段（`shape=[2, 2]`、`lr=0.1`、`grad=on`、`registered=0`），
  不是只打印不断言的探针。
- 主模块不受影响：`moon.mod` 未改；根目录 `moon test --target native` 实测 1612/1612，
  输出不含 `torch.testing` 任何用例；`testing/` 下 `moon fmt --check` 通过。

## [0.1.415] - 2026-12-29

Sprint 261（缺口 N-G6）：`nonzero` / `argwhere` / `index_select`。下游清单里这是唯一还
悬着的性能硬阻塞——MoE 路由一直是 O(n·e) 手扫，因为「哪些行属于专家 j」在这套算子集合
里拼不出来：`argsort` 的顺序对，但要先数一遍 1 的个数，而且只能一列一列排。

### 新增

- `ops.nonzero(t)` → `I32` 张量 `[count, rank]`，行主序坐标。`NaN` 计为非零（`NaN != 0.0`）、
  `-0.0` 计为零，与 `torch.nonzero` 同一条判据。输出宽度依赖数据本身，所以不进 IR：
  节点形状必须在前进之前已知。非连续视图按 `strides` 读底层、报逻辑坐标。
- `ops.argwhere(t)`：同一判据的第二个名字，用例逐位断言两者相同。
- `ops.nonzero_indices(t)` → `Array[Int32]`：1-D 向量，或 `[n, 1]` 单列（`narrow(mask, 1, j, 1)`
  的真实形状）。更宽的形状仍拒：本仓没有 `squeeze`，拒掉单列等于让调用方无路可走。
- `ops.index_select(t, dim, indices : Array[Int32])`：任意轴取片，负下标按轴长解析，
  重复下标在反向累加；`dim = 0` 与 `take_rows` 逐位一致。

### 修正

- 下游 0.1.414 清单的 N-G9 / N-G10 落到 `docs/limits.md`：零长度因果掩码由调用方短路；
  eager 的 `sort` 一次给 `values + indices`，IR 里是 `Sort` / `Argsort` 两个节点。

## [0.1.414] - 2026-12-29

Sprint 260（缺口 G11 剩余）：四个「下游每天都在手写」的算子补齐。它们的难点都不是算得
对不对，而是**并列与边界怎么说**。

### 新增

- `ops.maximum(a, b)` / `ops.minimum(a, b)`：逐元素取大 / 取小，NumPy 广播。
  并列处梯度 **各 0.5**（与 PyTorch 一致：平局没有赢家，把整份梯度给左边会让答案取决于
  参数顺序）；`NaN` **向值传播**（`NaN > x` 四个方向都为假，若照「谁大取谁」写会静默
  把 `NaN` 换成有限数）。
- `ops.cumsum(t, dim~=-1)`：沿 `dim` 的前缀和，按 `outer × len × inner` 拆；反向是
  **后缀和**（位置 `i` 的输入进所有 `j >= i` 的输出），不是再算一遍前缀和。
- `ops.one_hot(t, num_classes~)`：整数类别 id → `[..., num_classes]` 的 0/1，输出 `F32`、
  不带梯度。下标 dtype 必须是 `I32` / `I64`，浮点下标整张拒绝。

### 判据

- 广播：`[2,1] × [1,3] → [2,3]`，且 `a` / `b` 的梯度都按广播**累加**回来
  （`a` 得 `[0.5, 2.5]`、`b` 得 `[0.5, 1.0, 1.5]`——这三个数同时钉住平局、赢、输三种份额）。
- `minimum(NaN, 2.0)` 与 `minimum(2.0, NaN)` 都给出 `NaN`：两个方向各一条断言。
- `cumsum` 两个轴各一条期望值；反向用 `ones` 种子得 `[3,2,1]` 每行——写成前缀和会得到
  `[1,2,3]`，两者在对称输入上都能「看着合理」，所以必须挑非对称种子。
- `one_hot` 秩 1 与秩 2 各一条形状断言（类别轴追加在最后）；四个拒绝逐字断言消息。
- **一个被删掉的守卫**：`one_hot` 最初有 `raw != raw.floor()` 的整性检查，实测发现它永远
  不亮——`from_data(..., dtype=I32)` 在构造期就把 `0.5` 截成 `0.0`。装不响的守卫读起来像
  保护，所以删掉，并留一条断言记录「小数在下标张量里已经是整数，入口只拦浮点 dtype」。

### 兼容性

- 只追加名字，不改变任何既有算子。
- `cumsum` 依赖 `ops` 张量的行主序连续性（`Tensor::from_owned` 保证）；带非平凡 stride
  的输入需要先 `contiguous`，本仓暂无该 API。

## [0.1.413] - 2026-12-29

Sprint 259（缺口 N-G1 / N-G2 / N-G4）：三件事都指向同一处——**布尔掩码和数值被当成了
同一类东西**。布尔张量做算术被静默钳位成 0/1，因果掩码只有「1 = 可见」一种极性，而缩放
只有「加一个常数」没有「减一个常数」。

### 新增

- `ops.sub_scalar(t, v)`：与 `add_scalar` 对称，梯度 1.0（常数项不进梯度）。
- `ops.causal_forbid_mask(t_len, s_len, offset~=0)`：与 `causal_mask` 极性互补，
  `mask[i][j] = j > i + offset`（1 = 屏蔽）。下游拿它去 `masked_fill` 才是「填掉未来」，
  而不是先取反再填。
- 布尔算术改为**具名拒绝**：`add`/`sub`/`mul`/`div`/`neg`/`add_scalar`/`sub_scalar`/
  `mul_scalar`/`div_scalar` 九个入口在入口处就抛 `InvalidArgument`，消息逐字为
  `\{what} on a bool tensor is not defined: bool is a mask, not a number; convert it with to_dtype(f32) first`。

### 判据

- 保留掩码与屏蔽掩码**逐格互补**：任何一方为 1 处另一方必为 0（这是判据，不是把上三角写两遍）。
- 下游组合：`[2,2,3,3]` 的分数 + `[3,3]` 的屏蔽掩码 → 上三角被填 `-1e9`、下三角保原值，
  且第二个 `[3,3]` 组同样被填（广播确实到达）。
- 布尔算术：九个自带名字的入口逐个断言抛出**逐字消息**（前缀是调用名），另外五个数学一元核
  （`exp` / `log` / `abs` / `sqrt` / `pow_scalar`）共用泛化名 `arithmetic`；同一用例再断言
  `to_dtype(f32)` 之后 `add` 得 `[2,0]`——拒绝的是「当数是数」，不是「布尔不能参与计算」。
- 被改写的旧用例：`mixed_precision` 里「bool 存储塌成标志、仍然能加」原先断言 `add(b,b)` 得
  `[1,0]`，等于把静默错值钉成契约；本版改为断言拒绝，并把 `to_dtype(f32)` 后的 `[2,0]` 留下。

### 兼容性

- **行为变更**：布尔张量的算术从「静默按 0/1 参与、结果仍 BOOL」变成抛 `InvalidArgument`。
  受影响写法只有一种：拿掩码直接做算术；改成 `to_dtype(f32)` 后语义等价且结果类型诚实。
- 只追加名字（`sub_scalar`、`causal_forbid_mask`），图词汇表与 wasm 声明不变。

## [0.1.412] - 2026-12-29

Sprint 258（缺口 G12 第四切片）：`equal_mask` 是库里唯一的比较，于是「保留大于阈值的分数」
「丢掉低于 eps 的行」这类下游每天要做的事，都得在调用方写成循环，而循环正是广播被丢掉的
地方。

### 新增

- `ops` 追加四个比较内核：`less` / `greater` / `less_equal` / `greater_equal`，与
  `equal_mask` 共用一次广播遍历（`cmp_mask`），输出仍是 `F32` 的 0/1 掩码。
- `ir.OpKind` 追加四个变体（54 → 58）：`Less` / `Greater` / `LessEqual` / `GreaterEqual`，
  arity 2、逐元素、形状取广播形状。`WasmBackend` 声明 45 → 49（它们都是逐元素，缺的不是 kernel）。

### 判据

- 四个谓词逐元素对拍，并单独钉住「`<=` / `>=` 不是 `<` / `>` 的取反」：相等处两者都为 1。
- `NaN` 在四个方向上都落在 0：`!greater_equal` 在 `NaN` 上是 1.0 而 `<` 是 0.0 ——
  这正是「把 `<` 写成 `!>=`」这个错法的唯一可观测点。
- `-0.0` 与 `0.0` 的相等仍是 1.0：符号零不进掩码。
- 掩码不带梯度（`requires_grad` 假、`grad_fn` 空），因为可微的比较是直通估计器，没人要过。

### 兼容性

- 只追加名字，旧图文档照常加载；`equal_mask` 的语义、dtype 与消息前缀不变（它现在走
  `cmp_mask`，但报错仍以 `equal_mask` 开头）。

## [0.1.411] - 2026-12-29

Sprint 257（缺口 G12 第三切片）：排序与比较在图里还是空白，下游解码器的 top-k / 采样 /
掩码统计都得绕回 eager。

### 新增

- `ir.OpKind` 追加三个变体：`Sort` / `Argsort` / `EqualMask`（51 → 54）。五个投影与三张
  穷举清单同步，`WasmBackend` 声明 44 → 45、排除 7 → 9。
- `Sort` 是 `ops.sort` 的 `values` 半边，`Argsort` 是它的下标半边：eager 一次给出两样，
  而图节点只有一个输出槽，拆成两个节点才让 arity 说实话。轴走属性 0（默认 `-1`），
  `descending` 走属性 1（`0`/非 `0`）。
- `EqualMask` 按广播形状出结果，且保持 `F32` 而不是改成 `BOOL`：S27 记录的契约就是
  「`equal_mask` 产出 F32 掩码、掩码消费者接受它」，图侧不该顺手换一种。

### 判据

- `sort` / `argsort` 与 eager 逐元素对拍；`dim=0` 选一个**每列都会变**的输入，否则丢属性
  照样绿；`descending` 另算一条全部倒序的期望值。
- `equal_mask` 走 `[2,1] × [1,3] → [2,3]`：输出取广播形状而不是左操作数的形状。
- 轴越界由 `dim_of` 在建图期拒掉，`sort` 与 `argsort` 各报一次自己的算子名。

### 兼容性

- 只追加名字，旧图文档保持可加载（`mtorch-graph/2` 的算子表是开集）。
- `sort` / `argsort` **没有**被 wasm 子集声明：一趟稳定比较扫描不是逐元素或收缩核，
  没有低级化实现时声明进来等于让下游在 wasm 上拿到一份错的降级程序。

## [0.1.410] - 2026-12-29

Sprint 256（缺口 G12 第二切片）：激活、对数概率、因果掩码与行散射在图里还写不出来，
`silu` 是表里唯一的激活，`tril` 与 `index_add` 只有 eager 侧有。

### 新增

- `ir.OpKind` 追加五个变体：`Gelu` / `LeakyRelu` / `LogSoftmax` / `Tril` / `IndexAdd`
  （46 → 51）。五个投影与三张穷举清单同步，`WasmBackend` 声明 39 → 44（排除仍 7 个）。
- `LeakyRelu` 的斜率与 `LogSoftmax` 的轴走节点属性（默认 `0.01` / `-1`）；
  `Tril` 的 `diagonal` 限制在 `[-cols, rows]` 内——出了这个范围掩码全 0 或全 1，
  写出 `1e9` 的人想问的不是这个。
- `IndexAdd` 吃三个操作数（`t`、`index`、`src`），轴走属性；形状规则与 eager 逐字一致：
  **只有被散射的那一轴允许不同**，其余轴必须相等。

### 兼容性

- 仍然只追加名字，`mtorch-graph/2` 旧文档照常加载；已有算子的语义未变。

## [0.1.409] - 2026-12-29

Sprint 255（缺口 G12 第一切片）：IR 的算子词汇表比 `ops` 少 22 个，解码器图里躲不开的
`exp` / `log` / `sqrt` / `repeat` 都写不出来，下游只能在 IR 外面直接调内核——规划器与
跨后端一致性随之失效。

### 新增

- `ir.OpKind` 追加六个变体：`Exp` / `Log` / `Abs` / `Sqrt` / `MaskedFill` / `Repeat`
  （40 → 46）。`to_str` / `parse` / `arity` / `is_elementwise` / `is_compute_heavy` 同步；
  形状推断、图执行与 wasm 声明一起接上，`WasmBackend` 声明 33 → 39（排除仍 7 个）。
- `Repeat` 是**平铺**语义、计数右对齐：计数短于输入秩、为负、或乘完超过 `numel` 上限时
  各自点名拒绝。
- `MaskedFill` 的填充值是节点属性 0、掩码是第二操作数，输出形状为两者的广播形状。

### 兼容性

- 只追加 `OpKind` 名字，`mtorch-graph/2` 旧文档照常加载；新增算子不改变已有算子的语义。
- 下游若自行按 `OpKind` 数量写死分支（例如 `match` 穷举），需要补上这六个分支；
  这正是「追加名字」与「改联邦接口」的区别所在。

## [0.1.408] - 2026-12-29

Sprint 254（下游缺口 ②④）：`matmul` 只认 2 维，`nn.Linear` 也只能靠 reshape 绕过它，
批量吞吐被逼到调用方去写循环；`from_data` 会 raise，把「读一段已知长度的常数」整条链都染上
`raise`。

### 新增

- `ops.matmul` 接受 rank>2：末两轴收缩，左边全部是批；右操作数是 rank-2 时按批复用
  （`x @ W` 的形状）。批维按**积**比对，不一致时报 `matmul batch dimensions differ`。
  反向逐批计算，广播权重的 `dW` 是各批之和。
- `ops.linear` 随之接受 rank>2 输入与 1 维 bias。
- `Tensor::from_data_unchecked`：与 `from_data` 同样的拷贝与 `dtype` 截断，去掉长度校验，
  签名不带 `raise`。契约是调用方保证长度；不满足时后续读取按数组越界 panic 处理。

### 变更（不兼容）

- `matmul` 对 rank>2 操作数不再报错。原先断言「rank-3 被拒」的用例改为「rank-1 被拒」，
  消息由 `matmul expects rank-2 tensors` 变为 `matmul needs at least rank 2, got {ar} and {br}`。

## [0.1.407] - 2026-12-29

Sprint 253（下游缺口 ①②③ 的一部分）：`moonmind` 的缺口清单指出 MoE 只能"E 个专家
全算 + 权重置零"，以及每个 LLM 都要手工造因果掩码。两条都补上。

### 新增

- `ops.index_add(t, dim, index, src)`：把 `src` 的第 `k` 块沿 `dim` 加到 `t` 的
  第 `index[k]` 行，重复下标按出现顺序累加；负下标按 Python 习惯解析；反向同时给
  `t` 与 `src` 两条腿。`scatter_add` 的逐元素末轴语义原样保留。
- `ops.tril_mask(t, diagonal=0)`：`[.., R, C]` 最后两维的下三角**布尔**掩码。
- `ops.causal_mask(t_len, s_len, offset=0)`：`[T, S]` 布尔因果掩码，`T != S` 与
  「key 全在左侧」（`offset = S - T`）都直接支持。

### 修正

- 9 处定向破坏全部被杀：赋值代替累加、末轴硬编码、`d_t` 丢失、负下标不解析、
  块数不校验、`tril_mask` 的 `diagonal` 反向、`causal_mask` 的 `offset` 忽略、
  `causal_mask` 边界取 `<`、`tril_mask` 批维串用首块下标。

## [0.1.406] - 2026-12-29

Sprint 252（G10 收口：采样）：0.1.403–0.1.405 把 decoder 的层、缓存与 GQA 补齐了，
但**生成仍然做不了**——`softmax` 有了、`topk(dim)` 有了，没有 `multinomial`，也没有
`cumsum`，按累积概率抽一次在 `[B, 32k]` 上是 O(V²)。这一版补上这条路径。

### 新增

- `nn.top_k_mask(logits, k, dim=-1)` / `nn.top_p_mask(logits, p, dim=-1)`：返回同形状
  的 logits，被排除的位置是 `-inf`。`top_k` 按「`>=` 第 k 大」保留，并列值不砍
  （与 `torch.topk` 的按下标砍不同，理由写在用例里）；`top_p` 累计超过 `p` 的那个
  token 保留，且**至少留一个**（`p` 极小时退化成「只留 argmax」，不是「全屏蔽」）。
- `nn.sample_ids(logits, temperature=1.0, top_k?, top_p?, seed?)`：每行抽一个下标。
  用 **Gumbel-max**（`argmax(logits/T + g)`，`g = -log(-log(u))`）——与「softmax 后按
  累积概率抽一次」分布等价，但只需逐元素运算与 argmax，绕开缺失的 `cumsum`。
  掩码在加噪声之前施加：`-inf` 加任何有限噪声仍是 `-inf`，不需要额外的「不许选」分支。
- `nn.sample_greedy(logits, dim=-1)`：每行 argmax，并列取最先出现的位置。

### 为什么放在 `nn` 而不是 `ops`

抽样对 logits 不可导。放进 `ops` 会让「可微算子」这条包级契约变模糊，也会有人指望
它在 `OpKind` 里有个表示——它不是能进计算图的原语。

### 退出

`nn` 225 → 239；全仓 1554 → 1568（`moon test` 全绿）。新增六条错误消息已登记
`docs/errors.md`；`docs/usage.md` §8.12 给出四个自查判据。

## [0.1.405] - 2026-12-29

Sprint 251（G10 第三条）：分组查询注意力。0.1.404 的缓存让解码能写出来了，但它按
`kv_heads == heads` 写死；Llama-2 70B 之后的公开权重基本都是 `kv_heads < heads`，
而缓存省下的那部分内存正好落在 `kv_heads` 这几行上——不接 GQA，缓存省的是别人的数。

### 新增

- `nn.MultiheadAttention::new_grouped(embed_dim, heads, kv_heads, seed?)`：`heads` 个
  query 头共用 `kv_heads` 组 k/v。`k_proj`/`v_proj` 的输出宽度收窄到
  `kv_heads * head_dim`，`q_proj`/`out_proj` 不变。
- `apply` / `apply_cached` 都走分组路径；`kv_heads == heads` 时 `expand_kv_heads`
  原样返回，因此 **`new` 的行为逐位不变**（这是本次的第一条判据）。
- `apply_cached` 的缓存存**未展开**的 k/v（`[B, kv_heads, S, Dh]`），读取时才展开。
  顺序反过来——先展开再 append——形状照样合法，省内存的点会正好被抹掉。

### 映射是连续的

`heads = 4, kv_heads = 2`：query 头 `{0,1}` 读 key 头 `0`，`{2,3}` 读 `1`。
平铺（`{0,2}` 读 `0`、`{1,3}` 读 `1`）的形状、参数量、可读性全都一样，只有逐头对拍
分得开——所以测试里把每个 query 头对应的那组 k 单独拿出来，与「切片 + `concat`」
这条不同路径得到的参考值比。

`@ops.repeat` 对给定轴是**平铺**语义（`[k0,k1]` 重复两次得 `[k0,k1,k0,k1]`），因此
`expand_kv_heads` 先把 head 轴拆成 `(kv_heads, 1)`，重复那个大小为 1 的轴，再合并。

### 退出

`nn` 219 → 225；全仓 1548 → 1554（`moon test` 全绿）。新增两条错误消息已登记
`docs/errors.md`：`MultiheadAttention kv_heads must be positive, got 0`、
`heads 6 must be divisible by kv_heads 4`。

## [0.1.404] - 2026-12-29

Sprint 250（G10 后半之一）：`nn.KVCache` + `MultiheadAttention::apply_cached`。0.1.403
把 decoder 的层补齐了，但推理还是「一个 token 重算整个前缀」——缓存不是性能优化，
是解码能不能写出来的门槛。GQA 仍是待办。

### 新增

- `nn.KVCache`：`new(heads, head_dim)` / `len()` / `append(k, v)` / `keys()` /
  `values()` / `reset()`。形状是 `[B, H, S, Dh]`，`S` 每次 `append` 增长；`B`/`H`/`Dh`
  由第一次 `append` 钉死，之后不一致直接拒——一个静默混了两种形状的缓存，给出的答案
  错得没有任何形状错误会报出来。
- `MultiheadAttention::apply_cached(x, cache, keep?)`：`x` 是 `[B, T, D]`（通常 `T = 1`），
  新 k/v 追加进缓存后，query 行看全部缓存，按**跨越缓存边界**的因果对齐（第 `i` 行是
  绝对位置 `past + i` 的 token，可见 key 为 `0 ..< past + i`）。
- `keep` 是覆盖**整条 key 轴**的 `[S]` 布尔掩码（`1` = 可见），正是解码时 padding 掩码
  的形状：prefill 阶段的左侧 padding 必须在后续每一步仍然被屏蔽，所以掩码要跨
  `past + T`，而不是只覆盖新的 `T`。

### 与既有 API 的关系

`apply(x, causal=true)` 一次算完整段，梯度沿序列传播；`apply_cached` 逐段算并复用前缀，
两者在**数值上必须逐位一致**——这条恒等式就是本次唯一的强判据：

```
逐 token 走缓存  ==  整段一次性 causal 前向
```

对齐差一格（`past` 写成 `past + row`、漏 append、每步 reset、把 `causal=true` 直接传下去）
这几种错法的形状全都合法，答案全都是「一个可读的数」，只有这条恒等式能拦住。

### 测试

- 全仓 1543 → 1548（`nn` 219）。新增 5 条：逐 token 解码对拍整段（`1e-5`）、
  prefill 两步 + 两步解码、缓存形状/空读/几何守卫、`keep` 掩码跨轴与「无 key 可看」拒绝、
  梯度经缓存回到前缀。

## [0.1.403] - 2026-12-29

Sprint 249（G10 前半）：`nn` 补上 decoder 栈缺的三件——`RMSNorm`、`RoPE`，以及让
`MultiheadAttention` 真的能吃 batch 和掩码。外部复核 `mtorch-缺口总清单-0.1.397.md`
的 G10 记录：这三件此前要么必须手写，要么直接被拒（`batch = 2` → 报错），移植一个
decoder-only 模型得先写一层壳。

### 新增

- `nn.RMSNorm`：`x / sqrt(mean(x²) + eps) * weight`，无均值减法、无偏置，带 `Module`
  实现。判据按「与 `LayerNorm` 只差减不减均值」写：常值行 `LayerNorm` 给 0、`RMSNorm`
  给 1，单测直接钉这条（随机输入下写错的实现也能给出接近的数字）。
- `nn.rope_theta` / `nn.rope_table` / `nn.apply_rope`：半轴分块约定（slot `j` 与
  `j + dim/2` 共用角度），对齐 Llama/Qwen 权重与 `rotate_half`；`offset` 支持 KV 缓存
  续写。单测钉的是**相对位置**：`dot(rope(q, m), rope(k, n))` 只依赖 `m - n`，以及
  「两个位置同时平移不改变分数」。写成「前后半各转一次」的实现同样保持范数、看不出问题，
  只有这条性质会暴露。
- `MultiheadAttention::apply(x, mask?, causal?)`：接受任意 `B`（`[1, T, D]` 行为不变），
  掩码直接转给 `scaled_dot_product_attention_4d`（`BOOL` = keep，浮点 = 加到分数上），
  `causal=true` 建严格下三角。两者可同时给，等于合取。

### 变更

- `MultiheadAttention` 的秩守卫文案从 `expects a [1, T, D] input` 改为
  `expects a [B, T, D] input`。**这是本次唯一一处会打到既有断言的变化**：两个老测试
  原本钉的正是「batch = 2 被拒」，现在反过来钉「batch = 2 被接受、最后一维错被拒」。
  拒绝的仍然是**秩**：`[T, D]` 分不清 `T` 是批次还是序列，必须写成 `[1, T, D]`。
- 三处投影改成 `reshape` + 一次 `permute` 到 `[B, H, T, Dh]`，替掉原来逐头 `narrow`
  再 `concat` 的写法；批量下少 `4 * H` 次切片。

### 测试

- 全仓 1532 → 1543（`nn` 包 214）。新增 10 条：`RMSNorm` 三条（方向、常值行、权重与
  输入的梯度对拍有限差分）、零行与四条拒绝、`theta` 定点值、范数保持、相对位置、
  offset 与长表行一致、批量与逐样本逐位可比、因果遮蔽、掩码只留允许的 key。

## [0.1.402] - 2026-12-29

**广播的两副面孔，以及 `topk` 终于能选轴。** 外部复核
`mtorch-缺口总清单-0.1.397.md` §10 第 5 项（G11）的后半。

### 新增

- **`repeat(t, repeats)`**：按每个轴**平铺**，计数列表右对齐（短于秩直接拒绝，因为少一个
  计数是 `reshape` 的语义，不是 `repeat`）。反向是**累加**散射：一个源元素被读
  `repeats[k]` 次，每一份拷贝的梯度都要落回它。
- **`expand(t, shape)`**：把长度为 1 的轴**拉伸**（也允许在前面加轴）。目标轴必须等于源轴
  或由 1 拉伸，`2 → 3` 直接拒绝——那需要一个没人为之写过规则的采样语义。`-1` 表示
  "保留这个轴"，省得翻译脚本时改形状列表。反向把整条拉伸轴求和回那一个元素。
- **`topk(t, k, dim=-1, largest=true)`**：加了 `dim`。"每列取 top-k"此前只能写成
  转置 + topk + 转置。实现改为 `sort` + `narrow`，不再保留第二份行内索引算术。

### 变更

- `topk` 的内部实现由"自带插入排序"改为复用 `sort`：稳定次序、`NaN` 判据、
  "梯度落在记录位置"三条规则原本在 `topk` 与 `sort` 各有一份。`k` 的取值范围校验
  （`1 <= k <= size`）保留在 `topk`，并补了一条 `k = size + 1` 的用例。

### 修

- `sort` 的输出偏移改用**输出自己的**连续 strides，与输入偏移分开。实测 2026-12-29：
  本库现在造不出非连续张量（`Tensor::transpose` 是**复制**而非视图），所以这一条今天
  是防御而非活 bug，证据文件里如实记为"该状态构造不出来，破坏杀不掉"。

### 测试

- `ops/g11_second_sprint248_wbtest.mbt`：10 条。平铺与拉伸的正反向、`-1` 占位、
  `expand` 拒绝 `2 → 3`、`repeat` 拒绝短计数、`topk` 的 `dim` 与反向落点、
  `k = size + 1` 的边界、`sort` 对已物化转置的轴算术。

## [0.1.401] - 2026-12-29

**移植脚本时最常撞上的那几个算子，以及"掩码必须同 dtype"这条旧边界。**

来自外部复核 `mtorch-缺口总清单-0.1.397.md` §10 的第 5 项（G11 高频子集）。

### 新增

- **`where_`**：`select` 的同义入口。`where` 是 MoonBit 的保留字，`pub fn where`
  无法解析，所以用尾部下划线；查脚本时 `git grep where_` 不会把 `where` 子句一起捞出来。
- **`zeros_like` / `ones_like` / `full_like`**：继承 `t` 的形状、dtype、device，
  **不**继承梯度历史（常量不该在图上留一条值为零的分支）。
- **`masked_select(t, mask)`**：按行主序取掩码为真的元素，返回 1-D；反向只回到被选中的
  位置，其余恰为 0。
- **`sort(t, dim=-1, descending=false)` / `argsort(...)`**：任意轴（负轴允许），稳定排序，
  `values` 可导、`indices` 不可导（`argsort` 返回 `I32`）。`NaN` 当作最大值，与
  `topk` / `max` / `argmax` 同一判断；反向按**记录下来的位置**散射，而不是重新排一次。
- **`chunk(t, n, dim=0)` / `split(t, sizes, dim=0)`**：由既有 `narrow` 组合，不丢尾巴
  （`chunk` 用上取整宽度）；`split` 的尺寸之和必须等于该轴，短一截直接拒绝。
  `narrow` 的名称此前已存在于 `ops/index.mbt`，这里直接复用而不是再写一份索引算术。

### 变更

- **掩码 dtype 放宽**：`select` / `masked_fill` / `masked_select` / `where_` 接受 `BOOL`
  掩码，或与数据同 dtype 的掩码；其余仍抛 `DTypeMismatch`。此前一律要求同 dtype，
  `masked_fill(scores, scores > 0)` 会以 `f32 vs bool` 失败，绕法（乘 `-1e30`）在 scores
  超过 `1e30` 时失效。S62 当时把"拒绝"当作契约写进了 `ops/mask_dtype_wbtest.mbt`，
  这次连测试一起改写并在注释里写明理由：`@ops.attention` 从 0.1.396 起已吃 `BOOL`
  掩码，两个掩码入口对同一参数各说一套是更坏的状态。

### 文档

- `docs/errors.md` 增 1 行（掩码跨设备）。
- `docs/limits.md` §3 增 3 行：掩码 dtype 边界、切片是拷贝不是视图、`sort` 的 NaN 位置。
- `docs/usage.md` §8.7 新增一节示例。

## [0.1.400] - 2026-12-29

**损失的三种汇总方式，以及一个进程级的随机种子。**

两条都来自外部复核的 `mtorch-缺口总清单-0.1.397.md` §10：G08 的收尾（`reduction`）与 G30
（`manual_seed` / `seed_state`）。

### 新增

- **`reduction` 参数**（G08 收尾）。`cross_entropy` / `nll_loss` / `bce_loss` /
  `bce_with_logits_loss` / `mse_loss` 现在都接受 `reduction~ : String = "mean"`，
  取值 `"mean"` / `"sum"` / `"none"`。此前只有标量均值一个出口：批内想给样本加权、
  想拿逐样本损失做难例挖掘、想按 token 数自己归一，都得先把 logits 拆开自己算，而
  自己算的那一步梯度通常就断了。
  - `"none"` 返回未归约张量：分类损失形状 `[N]`（`ignore_index` 的位置是 `0.0`，
    不是 `NaN`），逐元素损失与输入同形；反向对**每一项**用它自己的上游值缩放，
    这是按样本加权能成立的前提。
  - `"sum"` 是同一个累加器不除；`"mean"` 是默认值，不传参数的老调用逐字节不变。
  - 三种取值共用一份未归约缓冲区（`reduce_loss`），不是三条实现。
  - 拼错的取值抛 `InvalidArgument: loss reduction must be one of mean/sum/none, got
    '…'`，不静默按 `mean` 算。
- **`manual_seed` / `seed_state` / `set_seed_state` / `clear_seed` / `is_seeded`**
  （G30）。`rand` / `randn` / `uniform` 在 `seed=-1` 时走到的是**不带 key 的
  `chacha8()`**，那不是熵而是一条固定流：同一个进程内两次调用、两个进程之间都返回
  同一组数（`seed_alias_wbtest` 早已钉住"两次负种子调用完全一致"）。于是权重初始化、
  `Dropout`、打乱各自只见一条流，既换不了也复现不了，想拿第二条流只能把种子手工穿进
  每个调用点。
  - `manual_seed(s)` 之后，未显式传 `seed` 的抽样从全局流取，且每次抽样**前进一格**，
    所以"第 1 批 / 第 2 批"可作为一个**序列**复现，而不是同一批再来一次。
  - `seed_state()` 返回 `(base, offset)`，`set_seed_state` 把它们一起搬走：只存种子
    不存位置，恢复后会重放已经消费过的批次（每个 epoch 都拿同一批数据，loss 曲线
    看着正常、模型在过拟合它）。
  - 全局状态用两个 16 字节字段拼成 32 字节 ChaCha8 键，映射是单射；先把 `(base,
    offset)` 折成一个 `Int32` 再取键会碰撞，而碰撞是看不见的——流看着随机，只是
    不是调用方要的那条。
  - 没有调用 `manual_seed` 时行为与 0.1.399 完全一致（那条固定流原样保留），显式
    `seed=` 也不受全局位置影响。

### 文档

- `docs/errors.md` 增 4 行（`reduction` 判据，以及 `bce` 两句与 `reduction` 相邻的
  旧文案）。
- `docs/limits.md` §3 增三行：全局随机状态的范围、没有 `manual_seed` 时那条固定流、
  `reduction="none"` 的形状与反向缩放。

## [0.1.399] - 2026-12-29

**写得出、读不回：序列化名单两侧漂移；以及 `to(CUDA)` 的假搬运。**

两条来自外部对 0.1.397 **已发布产物**的复核（G28 / G06 的 device 半边），加一条同族
的 G07 与一条小 API G29。

### 修复

- **`F64` 张量能存能读**（G28，P0）。`serialize` 写的是 `DType::to_str` 的输出，
  `deserialize` 的 `dtype_from_str` 却只认 `f32/f16/bf16/i32/i64/bool` ——
  `dtype=F64` 的张量存成 `"dtype":"f64"`，读回抛 `unknown dtype 'f64'`。F64 是唯一
  无损档，也是落盘对拍最常用的档，所以这条等于"落盘→加载"链路只要碰 F64 就断，而
  报错看起来像文件坏了。
  证据：`tensor/format_roundtrip_sprint245_wbtest.mbt`，其中一条**枚举写侧能产出的
  全部 dtype**（不只是补 `f64`），因为名单漂移是这条缺口唯一的成因。
- **设备串读写对称**（G06 的 device 半边）。`device_from_str` 补 `cuda:<i>` /
  `npu:<i>` 解析：写侧一直写 `Device::to_str` 的输出，读侧只认 `cpu` / `wasm`，
  于是 `.to(CUDA(0))` 过的张量存得下、读不回。序数按写侧能产出的取值精确认——
  `+0`、`-1`、` 1`、`1x`、超出 `Int32`（`4294967296` 会回绕成 `0`）全部仍然拒。
  证据：同文件，含 `NPU(12)` 多位数与六个非法名。
- **`to(CUDA(i))` / `to(NPU(i))` 抛 `BackendUnsupported`**（G07）。此前它静默成功，
  张量标着 `cuda:0`、每一步算术仍在 CPU 上跑：用户以为在用 GPU，拿到更慢的 CPU 数字。
  `from_data(device=CUDA(0))` 仍接受标签（元数据要它），被拦的是用户要求的那次搬运。
  证据：`tensor/device_and_dtype_sprint245_wbtest.mbt`，两个 host 设备仍可搬。
- **新增 `Tensor::to_dtype(dtype)`**（G29）。`to` 换设备、`to_dtype` 换 dtype，此前只有
  一半：f64 张量喂 f32 层只能出图手写数组，梯度断在调用点。反向是恒等（每个元素是
  自己的导数），梯度按**源** dtype 累加。`no_grad` 下不记图。证据：同文件 4 条。

### 说明

- 三条修法的共同点是「写侧与读侧共用一个字符串」：名单式解析迟早漂移，所以用例直接
  枚举写侧的全集，而不是补一个缺失项了事。
- 0.1.398 已于本次发布前上架（`walkzzz/torch@0.1.398`），复核方在 0.1.397 上测到的
  G02 / G09 缺口在已发布版本里已修（G37 已闭环）。

## [0.1.398] - 2026-12-29

**原地写保护：图建好之后被改过的权重，反向不再静默按新值算；`Embedding` 有
`padding_idx` 了。**

两条来自外部复核清单（G02 / G09）。G02 是清单里唯一被标 P0 的：训练照跑、loss 照降、
梯度是另一个函数的梯度。G09 是 pad 行被当成真词训练。

### 修复

- **`backward` 拒绝被原地改写过的图**（G02）。每个张量加了一个写计数器 `version`，
  每个图节点在建图时把父节点的计数器快照进 `parent_versions`；`backward` 走图前逐边
  比对，不一致就抛 `InvalidArgument: one of the tensors needed for gradient computation
  was modified in place after the graph was built (tensor #N, shape …, version 0 -> 1)`。
  核对发生在任何缓冲区被写之前，所以**被拒的调用不改动已累积的梯度**。
  计数器的写入口：`set_at`、`SGD` / `Adam` / `RMSprop` 的 `step`、`Embedding::load_table`、
  检查点装载，以及给直接写 `data[i]` 的调用方准备的 `mark_modified()`。
  实测（`probe5` #65 的形状）：`x = [1, 2]`, `y = sum(x*x)`, `x.set_at([0], 10)`,
  `y.backward()` 改前给 `grad[0] = 20`（新值的导数），改后 `InvalidArgument`。
  证据：`tensor/inplace_guard_sprint244_wbtest.mbt` 6 条、
  `optim/version_guard_sprint244_wbtest.mbt` 3 条，含"forward → backward → step →
  forward → backward 的循环照常工作"（每步都会移动计数器，靠下一次前向重新快照）。
- **`Embedding` / `embedding_gather` 支持 `padding_idx`**（G09）。
  `Embedding::new(n, d, padding_idx~ = -1)` 把该行初始化为 0（PyTorch 同口径），
  `apply` 把它传给 `embedding_gather`；gather 在反向散射里跳过该行，所以 pad 位置
  拉不动那一行。`padding_idx < -1` 或 `>= 行数` 在构造点就抛 `IndexOutOfBounds`——
  `-2` 永远不会等于任何索引，属于"装好了但永不触发"的假保护。
  证据：`nn/embedding_padding_sprint244_wbtest.mbt` 6 条（零初值、pad 行零梯度、
  不传时行为不变、越界拒绝、ops 直调、三步训练后仍为 0）。

### 说明

- **`x.data[i] = v` 观察不到**：`data` 是对可变数组的公开字段，MoonBit 没有写屏障。
  这条边界写进 `docs/limits.md` §1，并给出 `mark_modified()` 作为显式声明。`detach()`
  共享同一块缓冲区，经 detach 的写同样不计入原张量的计数器。
- 计数器只在**建图**与**走图**两个时刻被读，前向/反向的数值路径没有新增一次乘法。

## [0.1.397] - 2026-12-29

**三处「静默错值 / 静默丢信息」：同一张图重复 backward 的梯度放大、错误 payload
在通用 catch 里丢失、损失函数没有 `ignore_index`。**

这三条来自外部对 0.1.396 的独立复核（`mtorch-缺口总清单-0.1.396.md` 的 G01 / G14 /
G08），都属"训练照跑、loss 照降、结果不对"或"日志里只剩变体名"的形状，而且都不需要
新数据结构就能堵上，所以放在同一个版本里。

### 修复

- **同一张图重复 `backward` 不再乘性放大梯度**（G01）。`acc_grad` 对父节点是累加，
  而中间节点（`grad_fn` 不是 `None`）的 `grad` 缓冲在两次反向之间从不清理：第二遍
  走图时，中间节点把上一遍的梯度**再加一次**给父节点。实测 `y = round(square(square(x)))`
  在 `x = 2` 连续反向 4 次得到 `[32, 96, 192, 320]`，而每遍重建图得到
  `[32, 64, 96, 128]`；`zero_grad()` 只清叶子（`grad = None`），所以"清一下再反向"
  也是错的。修法：`backward_impl` 在播种前把 `order` 里所有 `grad_fn != None` 的节点
  的 `grad` 置 `None`，叶子照旧累加（`optim` 依赖的语义不变）。副作用是复用图不再
  持有上一遍的中间缓冲（G26 的一半）。
  证据：`tensor/backward_repeat_sprint243_wbtest.mbt` 5 条，其中"深度图"一条在去掉
  清理后由 `64` 变 `96`，即定向破坏可复现。
- **`TorchError` 的 payload 能进日志了**（G14）。`to_str` 一直带着那句原因，但
  `catch { e => e.to_string() }` 拿到的是 `walkzzz/torch/core.TorchError.InvalidArgument`
  —— 变体名、没有原因，`docs/errors.md` 那张"写给人看"的表在日志里等于不存在。
  新增 `impl Show for TorchError`（转调 `to_str`）与固有方法 `TorchError::to_string`
  （`impl` 未 promote 时不能当方法调，MoonBit 的报错原文就这么写），文案仍只有
  `to_str` 一个主人。
  证据：`core/torch_error_show_sprint243_wbtest.mbt` 3 条（六个变体逐个前缀、空原因、
  通用 catch）。
- **`cross_entropy` / `nll_loss` 支持 `ignore_index`**（G08）。签名各加
  `ignore_index? : Int32 = -100`：命中该值的样本既不计入均值、也不产出梯度（整行
  保持零缓冲），均值除以**存活样本数**而不是 `N`；全部命中时抛
  `InvalidArgument` 而不是回一个 `NaN`。默认 `-100` 落在 `[0, C)` 之外，从不匹配合法
  类别，所以不传参数的老调用逐字节不变。
  证据：`ops/loss_ignore_index_sprint243_wbtest.mbt` 6 条，含"均值除以存活数"与
  "`ignore_index` 可以点名一个真实类别"。

### 说明

- 没有改 `reduction` / `label_smoothing`：这两项要动返回值语义（标量 → 张量），
  单独一个版本做，避免把"少一个参数"和"返回值换了形状"混在同一次变更里。
- 需要在反向里"保留图"的写法（`grad of grad` 的 GAN 交替）现在语义等于 PyTorch 的
  `retain_graph=True`：再走一遍得到的是**新增**的一份梯度，而不是上一遍的两倍。

## [0.1.396] - 2026-12-29

**4-D 注意力：`[B, H, T, Dh]` + 掩码 + 因果，掩码按 PyTorch 的极性读。**

`scaled_dot_product_attention` 只吃 `[B, T, D]`：解码器要的 `[B, H, T, Dh]` 得先摊成
`B*H` 个 3-D 样本再自己拼回去，掩码与因果更是完全没有入口。新增
`scaled_dot_product_attention_4d(query, key, value, mask?, causal?, scale?)`。

### 新增

- `ops/scaled_dot_product_attention_4d`：`[B, H, T, Dh]` × `[B, H, S, Dh]` × `[B, H, S, Dv]`，
  `B * H` 沿既有 3-D 路径逐片计算并 `concat` 回去，反向仍由 autograd 图给出。
- `mask` 收两种形状（`[T, S]` 全体头共享、`[B, H, T, S]` 逐头不同）与两种 dtype：
  `BOOL`（**非零 = 保留**，与 `masked_fill` 的「非零 = 替换」相反，极性在实现里换一次）
  或与分数同 dtype 的加性偏置。
- `causal~`：键 `j > i` 的分数在缩放**之后**被屏蔽，与 `mask` 按合取叠加。
- `scale?`：不给时用 `1/sqrt(Dh)`；给了就是给的，`0.0` 也是一个合法缩放。
- `ops/attention_4d_sprint242_wbtest.mbt`：7 条断言（手算掩码 softmax 对拍、因果确实改变
  结果、BOOL 极性、逐头/共享掩码一致、空行拒绝、rank/dtype 拒绝、梯度在屏蔽键上为零）。

### 行为边界（明确不做的事）

- 掩码把某一行屏蔽成空时**拒绝**，不给均匀分布。softmax 对「全 `-1e30` 的行」返回均匀
  分布，那是用「什么都不看」算出一个看着合理的数，属于静默错值。
- `causal` 且 `T > S` 直接拒绝并点名行号，理由同上。
- **没有** `dropout` 参数：ops 层没有训练态，这个参数要么一直在开（eval 数字每次不同、
  无法复现），要么一直没开（参数被静默忽略）。`nn.Dropout` 放在调用方。
- **没有**做浮点偏置掩码的「全屏蔽行」检查：`-inf` 与 `-1e30` 与「很小的权重」在没有阈值
  的情况下不可区分，这一侧面留给调用方。

### 兼容性

纯新增，3-D 入口与既有 `nn.MultiheadAttention` 不变。

## [0.1.395] - 2026-12-28

**非标量 `backward()` 不再静默播种 `ones`，而是拒绝；要任意输出的 VJP 请写 `backward_with(seed)`。**

此前对形状 `[2]` 的输出调用 `backward()`，梯度按「对 `sum(y)` 求导」计算，不报错。
`mul(x, x).backward()` 因此给出 `2x·ones` 而不是「`y` 对自己的 VJP」——训练照跑、loss 照降、
梯度是另一个函数的梯度。PyTorch 在这里直接报错，MTorch 现在也一样。

### 新增

- `Tensor::backward_with(seed)`：显式给上游梯度，算 `seed · y` 的 VJP。对应 PyTorch 的
  `torch.autograd.grad(y, x, grad_outputs=seed)`。
- `tensor/backward_seed_sprint241_wbtest.mbt`：三条断言（拒绝并逐字比对消息、`ones` 与
  `zeros` 两种 seed 得出不同梯度、形状不符时 `ShapeMismatch`）。

### 变更

- `Tensor::backward()` 现在要求输出 `numel == 1`，否则 `InvalidArgument`：
  `backward() needs a scalar output or an explicit seed: got shape …`。
- `backward_with(seed)` 要求 seed 与输出同形，否则
  `ShapeMismatch: backward seed of shape … does not fit output of shape …`；不做隐式广播，
  因为广播后的 VJP 等于悄悄换了求和权重。
- 仓内 12 处「向量 loss 靠隐式 ones」的既有用例改成显式种子（`nn/dropout_wbtest.mbt`、
  `optim/clip_nonfinite_sprint73_wbtest.mbt`、`optim/optim_wbtest.mbt`、
  `tensor/reshape_wbtest.mbt`、`tensor/autograd_sprint39_wbtest.mbt`）。

### 兼容性

对非标量输出调用 `backward()` 的代码从「算错但不报」变成「报错」。这是行为收紧，
调用方要么先 `sum()`，要么换成 `backward_with(seed)`。`backward()` 本就 `raise`，
不引入新的错误类型。

## [0.1.394] - 2026-12-28

**`F64` 加入：一个 `Double` 穿过核子函数后逐位不变。**

`DType` 从六个变体变成七个。新增的 `F64` 是唯一 `cast_value` 为**恒等**的浮点宽度 ——
其余三个浮点 dtype 都在写入时把值过一遍 `Float::from_double(...).to_double()`（`F32`）
或尾数截断（`F16`/`BF16`），这正是此前任何 f64 对拍都卡在 `6e-8` 相对误差的原因，
而不是算子本身的精度问题。

### 变更

- `core/dtype.mbt`：`DType` 增 `F64`；`size_bytes` = 8、`is_float` 认它、`to_str` = `"f64"`、
  `cast_value` 返回入参本身。
- `core/tolerance.mbt`：`F64.tolerance()` = `1.0e-11 / 1.0e-12`，只留给超越函数核的级数截断
  （`fast_ln` 首项遗漏 `3e-12`），不给存储留余量。

### 测试

- `core/f64_dtype_sprint240_wbtest.mbt`：`1.0/3.0` 进 `cast_value` 逐位相等；同一条还锁住
  `F32` 仍会舍入 —— 否则"恒等"这个性质哪天被推广到所有 dtype 也不会有人发现。
- `ops/f64_dtype_sprint240_wbtest.mbt`：`a=[0.1]`、`b=[1.0]` 的 `[1,1]@[1,1]`，`F64` 下逐位等于
  `0.1`，`F32` 下**必须不等于**。`0.1` 是二进制里没有精确表示的那个值，f32 最近邻是
  `0.10000000149011612`，两者差 `1.49e-9`。

### 兼容性

`DType` 是 `pub(all) enum`，**新增变体让外部对 `DType` 的穷尽匹配编译失败**。这是 `0.x`
允许的 PATCH 变更；不想跟的调用方用 `_ => ...` 兜底。仓内受影响的穷尽匹配只有
`core/dtype.mbt` 与 `core/tolerance.mbt` 两处，已在同一次提交内改完。

## [0.1.393] - 2026-12-28

**两份逐字重复的 DFS 换成一份；`dead_node_count` 与 `prune` 第一次被放在同一条等式上。**

`ir/prune.mbt` 的 `prune` 与 `dead_node_count` 各自写了一份一模一样可达性遍历（原 `:19–49` 与
`:95–127`，28 行逐字重复，只差后者顺手多数了一个 `live`）。S236 那轮扫描六个 survivor 全部成对出现，
根子就是这条重复：改一处必须双写，漏写一处，「留下的节点数」与 `dead_node_count` 就会互相矛盾。

### 变更

- **抽出私有 `Graph::live_nodes`**：两个函数共用同一份根标记 + 栈遍历。`prune` 拿它做重编号，
  `dead_node_count` 拿它数 `true`。语义逐字不变，库行数净减 14 行（库包 7403 → 7389，全仓 8844 → 8830）。
- **测试口径（native）**：全仓 7369/8830 = **83.45%**，仅库包 7309/7389 = **98.92%**（净减的是原本已覆盖的重复行）。

### 新增

- **`ir/prune_dead_count_agrees_sprint240_wbtest.mbt`（2 条）**：把两个对外函数钉在同一条等式上——
  `dead_node_count() == size() - prune().size()`，并同时断言「修剪后的图 dead 数为 0」「再修剪一次 size 不变」。
  六种形状各站一条：空图、未设 outputs（末节点是输出、前面全死）、outputs 只点名输入（全死）、重复 outputs、
  菱形全活、菱形只留一臂。此前的 `prune_wbtest` 只在具体图上分别断言两个数，从没让它们互为判据。
- 为什么这是增量而不是纯重构：两份实现彼此没有交叉判据，只有一处被改动时两个对外函数会给出互相矛盾的
  答案，而既有用例各自只看自己那一半。新用例把「两者必须一致」本身钉成回归。全仓测试 1434 → **1436**。

## [0.1.392] - 2026-12-28

**没人调用过的格式化函数、容差预算的等号那一侧，以及驱动里合成出来的种子。**

十二块面 70 个候选（`train` 的 `epoch_run`/`history_json`/`sweep`/`sweep_accum`/
`training_state`/`fit_early_accum`、三个 `gradcheck` 文件、`cmd/bench/metrics`、
`optim/schedule_trait`）：`train/epoch_run` 14/14、`train/history_json` 4/4、
`train/sweep` 8/8、`train/sweep_accum` 2/2、`train/training_state` 2/2、
`train/fit_early_accum` 2/2、`gradcheck/ops_check` 2/2 一次全杀；
`optim/schedule_trait` 零候选判 `insufficient-data`。八个 survivor 里五处是真缺口：

`cmd/bench/metrics.mbt:121` / `:123` 的 `ms * 100.0` 与 `ms * 10000.0` 改成 `/` 都存活：
`format_latency` **一次都没被调用过** —— 同一个包的 `metrics_wbtest.mbt` 只测
`percentile` / `summarize` / `plan_iterations`。`*` 改成 `/` 之后 `2.5 ms` 格式化出
`0.03`、`0.1234 ms` 格式化出 `0`，量级整个丢了。

`gradcheck/gradcheck.mbt:108` 与 `gradcheck/module_check.mbt:47` 的
`worst_abs <= atol + rtol * 1.0` 改成 `<` 后存活：既有用例都是「差远小于预算」或
「差明显超出」，**恰好等于**预算的那一格没构造过。这一格现在用自校准构造：
先用 `atol = 0` 跑一次取 `max_abs_error`，再把这个数本身当第二次的 `atol`，
等号两边精确相等；预算减半作对照，证明落在边界而不是「随便都过」。

`train/fit_plateau_accum.mbt:61` 的 `seed=base + index` 改成 `-` 后存活：既有两条用例
都不传 `seed`，`seed?` 分支整段没执行过。S233 遇到同一族问题时判
`insufficient-observation`；这次换成「把驱动拆开重跑」——第 `i` 轮的 loss 必须等于
单独跑 `train_epoch_accum(seed=base + i, epoch=i)` 的 loss，等式只看输出。

三格判等价（`cmd/bench/metrics.mbt:108` `:111` `:120`）：前两格在 `want` 恰好等于
钳位值时不进守卫，落到 `to_int()` 得到同一个数；第三格 `ms == 1.0` 时两条分支都
精确算出 `1.0`，打印同一个 `"1"` —— 新用例里 `format_latency(1.0) == "1"` 就是
这一格的观测见证。

新增三个文件四条用例：`cmd/bench/metrics_format_sprint239_wbtest.mbt`、
`gradcheck/tolerance_endpoint_sprint239_wbtest.mbt`（`check` 与 `compare_gradients`
两条支路）、`train/fit_plateau_seed_sprint239_wbtest.mbt`。五处定向破坏全部 killed
并点名，`finally` 还原后 SHA256 一致。复扫 `cmd/bench/metrics` 16/19、
`gradcheck/gradcheck` 8/8 valid、`gradcheck/module_check` 6/6、
`train/fit_plateau_accum` 2/2。库代码零改动，全仓 1430 → 1434（native；另三个
target 1433）。

## [0.1.391] - 2026-12-28

**折角的对称点、`eps` 的符号，以及一个从没有用例的包。**

扫十六块面（`core/mode`、三个 `numerics` 特殊函数、`numerics/fastmath`、`ops/embed`、
`optim` 的 `decay`/`groups`/`plateau_state`/`rmsprop`、`sysinfo`、`train` 的
`best_weights`/`fit`/`metrics`）落账 16 行：`core/mode` 1/1、`numerics/exp` 27/27、
`numerics/pow` 4/4、`numerics/tanh` 6/6、`ops/embed` 6/6、`optim/decay` 1/1、
`optim/groups` 4/4、`optim/plateau_state` 3/3、`train/best_weights` 7/7、`train/fit` 1/1、
`train/metrics` 10/10 一次全杀；`optim/stateful`、`optim/stepper` 零候选判
`insufficient-data`。六个 survivor 里四处是真缺口：

`optim/rmsprop.mbt:42` 的 `alpha >= 0.0` 改成 `>` 后存活：`alpha = 0` 是这个字段的
**合法下界**，既有用例用的是 `0.99` 与 `0.5` —— 中间值，两个端点都没碰过。
`rmsprop.mbt:121` 的 `sqrt(avg) + eps` 改成 `-` 也存活，原因不同：既有断言问的是
「第一步的步长与梯度尺度无关」「稳定后每步走 `lr`」，`g` 在 `g / (|g| ± eps)` 里约掉，
`eps = 1e-8` 的符号对这两条只算噪声。把 `eps` 调到与 `sqrt(avg)` 可比才有分辨力：
`alpha = 0`、`eps = 0.5`、`g = 1` 时加法版本给 `1 - 1/1.5`，减法版本给 `-1`。

`sysinfo/sysinfo.mbt:33` `:34` 是另一个形状的缺口：这个包只支持 native，
**此前一个用例都没有**，整面 MS = 0。`:33` 的 `1024.0 * 1024.0` 改成 `/` 让 1 字节
报 `1048576 MiB`，`:34` 的 `mib >= 1.0` 改成 `>` 让恰好 1 MiB 掉进 KiB 分支报
`1024 KiB`。`format_bytes` 的全部输出就是它的契约，判据只能是闭式字符串。

`numerics/fastmath.mbt:113` `:142` 的 `residual >= 0.5` 判等价：这一格不是没构造到 ——
既有 `i/400` 密扫里的 `t = 0.0625` 给 `turns = 0.5`、`octant = 0`、`residual = 0.5`
精确命中；它存活是因为八分圆方案的折角是 `sin` 的对称点，折与不折是同一个角的两种展开，
差异只落在两个截断多项式各自的 `~1e-12` 尾部，而既有容差是 `1e-9`。

新增两个文件三条用例：`optim/rmsprop_boundary_sprint238_wbtest.mbt`（`alpha = 0` 合法 +
`1` / `-0.1` 被拒；`eps` 加法项的闭式，并显式对照减法版本的去向）、
`sysinfo/format_bytes_boundary_sprint238_wbtest.mbt`（1 MiB 等号两侧 + 倍数 + 小数 +
零 + 负数）。四处定向破坏被四条用例分别点名，`finally` 还原后 SHA256 一致。
复扫 `numerics/fastmath` 38/40（两格等价）、`optim/rmsprop` 13/13、`sysinfo` 2/2。
库代码零改动，`optim` 165 → 167、`sysinfo` 0 → 1，全仓 1427 → 1430（native；另三个 target 1429，sysinfo 仅 native）。

## [0.1.390] - 2026-12-28

**字母表的两端、零维标签，以及「关系对了、式错了」。**

扫十五块此前未进过扫描的面 71 个候选：`ir/backend.mbt` 3/3、`ir/exec.mbt` 10/10、
`ir/exec_plan.mbt` 19/19、`nn/checkpoint.mbt` 4/4、`nn/embedding.mbt` 2/2、
`nn/freeze.mbt` 1/1、`nn/module.mbt` 1/1 一次全杀；`tensor/grad_flag.mbt`、`ir/op.mbt`、
`ir/retarget.mbt`、`nn/activation.mbt`、`nn/identity.mbt` 零候选判 `insufficient-data`。
五个 survivor 里四个是真缺口：

`ir/einsum.mbt:39` 的 `code >= 65` 改成 `>` 后存活：`'A'`（65）从字母变成非字母。
既有 spec 全用小写、字母都在中间，四个端点（`A` `Z` `a` `z`）一个没出现过。
`ir/einsum.mbt:193` / `:212` 的 `>= 0` 改成 `> 0` 也存活：`dims` 的未绑定哨兵是 `-1`、
合法值域从 `0` 起步，于是 `>= 0` 与 `> 0` 之间隔着**一个合法值** —— 维度为 0 的标签
被判成「没绑过」，同一操作数里的重复标签（对角形）被静默接受。这不是越界，是那一格。

`nn/seed.mbt:61` 的 `anchor + offset` 改成 `-` 存活：既有用例只问「两个默认实例权重不同」
「显式 seed 可复现」「`Int32::max` 不回绕」，一个减法同样满足 —— **关系对了，式错了**。
判据只能写成闭式：`(10,5) -> 15`、`(2147483640,10) -> 3`、`(2147483647,1) -> 1`。

新增两个文件三条用例：`ir/einsum_labels_sprint237_wbtest.mbt`（`"AZ,ZA->AZ"` 与
`"az,za->az"` 往返 + 推断形状，`"a_,_a->a"` 作对照；两条零维标签的对角形拒绝 + 一条
零维合法收缩的对照）、`nn/sub_layer_seed_sprint237_wbtest.mbt`（闭式五点 + 区间扫描）。
定向破坏四处全部 killed 并点名，`finally` 还原后 SHA256 一致。

`nn/dropout.mbt:56`（`rand >= p` → `>`）判等价：`p` 被构造器限在 `[0,1)`、`p = 0` 早退、
流是 chacha8 的 53 位格点，两式只在 `rand == p` 恰好相等时分叉，而 RNG 既不可定位也不能
查表。`revisit_if`：RNG 可注入固定序列、或 `Dropout` 接受显式 mask。库代码零改动，
全仓 1424 → 1427，四 target 全绿。

## [0.1.389] - 2026-12-28

**「恰好一格」的第六次出现：第一个节点、权重槽上界、节点 id 上界。**

扫六面 65 个候选：`tensor/compare.mbt` 9/9、`ir/attr.mbt` 1/1、`ir/audit.mbt` 11/11、
`ir/model.mbt` 13/13 一次全杀，`tensor/autograd.mbt` 6/7（`:166` 历史判等价），
`ir/prune.mbt` 22/24。轮前九个 survivor 里七个是真缺口，两个判等价。

`ir/prune.mbt` 六条（`:29` `:31` `:60` `:78` `:104` `:106`）指向同一个从未构造过的格：
**输出 / 边来源 / 根恰好是第 0 个节点**。既有夹具 `ir/prune_wbtest.mbt` 的输出指向 `add`
（id 3），第一个节点永远只是被消费的一方；`>=` 改成 `>` 之后四个变异体存活。
`ir/model.mbt:43`（`slot == input_count`）与 `ir/audit.mbt:45`（`id == n_inputs + n_nodes`）
同一形状：远越界（`99`）与负号（`-1`）都试过，恰好一格没有。

`ir/model.mbt:112` 是另一个方向：单输入模型里 `taken = taken + 1` 只被写一次、
**没有第二个读者**，加减等价；两个数据输入时第二个下标会变成 `-1`。

新增三个文件六条用例：`ir/prune_first_node_sprint236_wbtest.mbt`（输出就是第一个节点的
单节点图与「尾巴被剪、输出仍指第一个节点」两图，剪前剪后 `execute` 逐元素相同）、
`ir/model_inputs_sprint236_wbtest.mbt`（两输入相加按槽位顺序取用；权重槽 `== input_count`
与 `-1` 各拒一次，`0` 作合法对照）、`ir/audit_node_boundary_sprint236_wbtest.mbt`
（`node_ids = [1, 3]` 恰好一条问题，`[1, 2]` 零问题且 `is_executable`）。定向破坏七处，
四次 `finally` 还原后 SHA256 与改前一致。

两个等价（`ir/prune.mbt:60` `:78`）的理由写成一条可被重算的恒等式：**被保留的第 0 个节点，
重映射后的 id 恒等于 `input_count`** —— 升序压实使其成立，引用即保留使其闭合；
`revisit_if` 记「压实不再保序」。库代码零改动，全仓 1418 → 1424，四 target 全绿。

## [0.1.388] - 2026-12-28

**GRU 的前向从来没被「算对」过，只被「动过了」。**

扫十七块 244 个候选：`ops/einsum.mbt` 33/33、`ops/index.mbt` 31/31、`ops/reduce.mbt` 16/16、
`ops/elementwise.mbt` 18/18、`nn/norm.mbt` 19/19、`nn/attention.mbt` 6/6、`nn/transformer.mbt` 2/2、
`nn/conv.mbt` 2/2、`nn/batchnorm1d.mbt` 3/3、`nn/groupnorm.mbt` 5/5、`nn/pool.mbt` 2/2、
`nn/module_list.mbt` 2/2、`nn/compare.mbt` 2/2、`core/dtype.mbt` 6/6 一次全杀；
`nn/sequential.mbt` 射程内只有转发，0 候选判 `insufficient-data`。两个真 survivor 加四个重判的等价：

`nn/rnn.mbt:89` 与 `:90` 的 `2 * hidden` 改成 `2 / hidden` 都存活。`hidden = 4` 时门切片偏移
从 `8` 变成 `0`，候选门就吃到了 z 门那一片投影。既有用例
（`nn/nn_wbtest.mbt:468`）问的是形状 `[2,4]`、输出没有塌回初始状态、`state=None` 与全零等价、
四个参数张量都有梯度、`name()` 的字符串 —— **一条也没有读具体数值**。这是
「让被测符号消失」这一族的第六个变体，但方向不同：不是某个输入让符号恒等，
而是**断言根本没落到数值上**。只要断言只问「动过没有 / 形状对不对 / 梯度有没有」，
门切片挪到哪一片都能满足。

判据不写成 golden 数值（四个 target 浮点末位不敢保证一致），而写成**参考实现**：
新增 `nn/gru_reference_sprint235_wbtest.mbt`，从 `(cell : &Module).parameters()` 取四个张量，
按文件头文档里的公式手写 `z = σ(xz + hz)`、`r = σ(xr + hr)`、`n = tanh(xn + r * hn)`、
`h' = (1 - z) * n + z * h`，逐元素比（漂移上限 `1e-6`，失败时打印 `worst`）；第二条用例
直接钉「三个门是三条不同的切片」，并断言 z 片与 n 片不逐位相同。破坏 `:89` 与 `:90`
各一点红并点名 `:22`，还原后 SHA256 与改前一致；复扫 `nn/rnn.mbt` 6/6。

`ops/conv.mbt` 的四个 survivor（`:226` `s <= 0`、`:267` `best - best`、`:279` `nan_acc + (v - v)`、
`:305` `found >= 0`）换 seed 重扫又浮上来，于是把早前的「不可达」三个字重写成可复核的论证：
`s == 0` 构造不出来（`stride = 0` 映射到正 `kernel`）；累加器的有限值从不被读、只被问 NaN 性，
`inf - inf` 与 `inf + inf` 的差别只影响「进不进冷路径」而冷路径无 NaN 时是空操作；
`found == 0` 只可能是窗口首元素、那里 `best` 初始化时已是同一个 NaN 与下标。四条判等价，
`revisit_if`：一旦有人开始读累加器的数值，`:267`/`:279` 立刻变成可区分的真缺陷。

`nn` 包 194 → **196**，全仓 `moon test --target all` **1418/1418**（四个 target 全绿）。

## [0.1.387] - 2026-12-28

**容差的边界不是一格，是一条等值线 —— 恰好等于预算的漂移从来没被构造过。**

扫六块 59 个候选：`ops/math_kernel.mbt` 7/7、`nn/init.mbt` 8/8、`nn/lstm.mbt` 8/8、
`core/shape.mbt` 27/27 一次全杀；`ops/exp_kernel.mbt` 射程内只有接线与策略，0 候选、
判 `insufficient-data`（不记 MS 1.0）。一个真 survivor：

`core/tolerance.mbt:81` 的 `diff <= atol + rtol * |expected|` 弱化成 `<` 后仍然存活。
这是一条**闭区间承诺**：漂移恰好等于预算时算「在容差内」。既有用例覆盖的是两头 ——
`core/tolerance_nonfinite_wbtest.mbt`（S65 的成果）问的是 `±inf` 与 `NaN` 三条**先决判断**，
其余用例喂的是 `1e-9` 这类远小于预算的正常漂移；`diff == atol + rtol * |expected|`
落在两者中间，谁都不管它。

这条边界的形状和 S230–S232 那几轮不同：那几轮的边界是「数组上界 + 1 那一格」，靠构造下标就能钉住；
容差的边界是一整条**等值线**，要靠「让漂移恰好等于预算」的算术构造。于是新增
`core/tolerance_boundary_sprint234_wbtest.mbt` 三条，全部用二进制精确可表示的数，不拿容差去测容差：
`rtol=1, atol=0` 时 `expected=1 → actual=2` 的漂移恰为 1.0（真），负号两侧各一条，
`expected=4 → actual=8` 再走一格；`atol=2, rtol=0` 的纯绝对预算；`rtol=0.5, atol=1` 两项相加；
以及「预算按 `expected` 算、不按 `actual` 算」——`expected=0` 时 `rtol` 再大也只剩 `atol`。

三条断言都同时压住「越界一格必须是假」和「预算是按 `expected` 算的」，否则把函数改成
`true` 也能过 —— 闭区间的断言天生容易只写真的那一侧。

定向破坏 `:81` 得 2 红并点名（`:24` 与 `:40`），还原后 SHA256 与改前一致；复扫 9/9。
`core` 包 42 → **45**，全仓 `moon test --target all` **1416/1416**（四个 target 全绿）。

## [0.1.386] - 2026-12-28

**三句「只出现在源码里」的参数文案，一个会互换训练/验证集的符号，一次诚实承认判不了。**

扫十块 50 个候选：`train/fit.mbt` 1/1、`train/epoch_run.mbt` 14/14、`train/best_weights.mbt` 7/7、
`train/fit_early.mbt` 2/2 一次全杀；`train/nonfinite.mbt` 与 `train/fit_accum.mbt` 射程内没有算符落点，
0 候选、判 `insufficient-data`（与 `ir/op.mbt` 同型，不记 MS 1.0）。三个真 survivor：

`train/evaluate.mbt` 的 `:65` `batch_size <= 0` 弱化成 `<` 后存活。原因不是没人测，而是
**这三句话在仓库里只出现在源码里**：`git grep "evaluate batch_size must be positive"` 唯一的匹配是
`:67` 自己。`batch_size = 0` 被绕过之后拒绝仍然发生，但报的是下一层的
`"epoch_batches: batch_size must be positive"` —— 拒绝发生了、参数指错了层。
同句守卫在 `confusion_matrix`（`confusion_guard_sprint44:78/:87` 压 `0` 与 `-2`）、
`accum.mbt`（`accum_batch_size_sprint169:30`）、`accum_validated.mbt`（`accum_validated_batch_sprint190:42`）
都有判据，四个入口同一句话，独独 `evaluate` 空着。

`train/regress_validated.mbt:168` 的 `every <= 1` 弱化成 `<` 后存活，症状与上一行完全相同：
`every = 1` 落进 `:193` 的 `"split left 0 training and 8 validation rows"`，说的是数据不是参数。

`:187` 的 `i % every == 0` 改成 `!=` 会把**训练集与验证集整体互换**。既有用例都是 `every=4`、48 行，
互换后两边仍然非空（36/12）、曲线仍然下降、best 仍然恢复，所以它活了下来 —— 这是纯语义翻转，
连文案都不经过，只有「不训练也能看的两条 MSE」照得住：`epochs = 0` 时一步都不走，
收尾的 `train_mse`/`val_mse` 纯粹是「按哪个 split 量的」。把偶数行目标取成模型自己的输出、
奇数行加 10，正确实现是 `val_mse = 0` / `train_mse = 100`，翻转后恰好互换。

两处**判等价**：`train/accum_validated.mbt:52` 的 `micro_batch` 弱化后由 `train/accum.mbt:170`
接住，两处文案逐字相同（`"micro_batch must be positive, got {micro_batch}"`），公开接口行为不可区分，
不是假待办。

一处**判不了**（记 issue 保持 open）：`train/regress_validated.mbt:222`（以及 `fit_plateau.mbt:139`）
的 `seed = base + index` 改成 `base - index` 只换每个 epoch 的洗牌种子。要钉它，需要
「第 0 个 epoch 不动权重」的对照，而这条最便宜的路在本仓库被封死两次：`SGD::new(params, 0.0)` 被
`optim/sgd.mbt:32` 的 `judge_learning_rate`（`0.0 < lr`）拒绝，`SGD::new([], lr)` 同样拒绝空参数表。
两次都实测确认后删掉探针，改记 `insufficient-observation`，重开条件写在 issue 里。

新增 `train/evaluate_guards_sprint233_wbtest.mbt`（3 条：rank=1、目标数不匹配、`batch_size=0/-4`，
每条都带正面对照，避免「这个函数什么都拒绝」也能过）与
`train/regress_split_and_seed_sprint233_wbtest.mbt`（2 条：split 方向的 `epochs=0` 探针 + `every=1/0` 文案）。
定向破坏五条（`evaluate.mbt:54/:60/:65`、`regress_validated.mbt:168/:187`）全部点名到文件与行号，
还原后两个文件的 SHA256 与改前一致。复扫：`evaluate.mbt` 7/7、`regress_validated.mbt` 6/7
（只剩 `:222`）、`accum_validated` 7/8、`fit_plateau` 2/3。

`train` 包 267 → **272**、全仓 `moon test --target all` **1413/1413**（四个 target 全绿）。

## [0.1.385] - 2026-12-28

**四道守卫，边界那一格又漏了 —— 其中一条被绕过之后不崩，而是安静地读到邻居。**

扫七块 119 个候选：`train/accum.mbt` 38/38、`train/regress.mbt` 24/24、`train/history.mbt` 12/12、
`train/sweep.mbt` 8/8、`train/training_state.mbt` 2/2 一次全杀（后者 12.6 KB 里绝大多数是
文档字段键名与文案拼装，2/2 是分母小不是干净）。四个真 survivor：

`train/confusion.mbt` 的三处 `>=`（`:27` `count` 的行、`:30` `count` 的列、`:202` 目标类）
同时存活 —— 既有用例喂的是 `count(-1,0)`、`count(0,5)`、目标类 `5` 与 `-1`，
和 S230 同一个形状：远远越界与负号都试过，`== classes` 那一格没有。其中 `:30` 更贵：
`truth=0, predicted=classes` 时 `truth*classes + predicted` 恰好等于 `classes`，
也就是**第 1 行第 0 列**，守卫被绕过后返回的是另一格里的数字（那张表里是 `2`），
不是崩溃 —— 只看「不崩」的用例抓不到这类。

`train/validate.mbt:139` 的 `every <= 1` → `every < 1` 存活：`every = 1` 从未被构造过，
它会走后面的分裂守卫以「split left 0 training」拒绝（说的是数据，不是参数）；
`every = 0` 更险，被绕过之后 `i % every` 直接除零。同句在 `train/accum_validated.mbt:38`
**有**判据（`accum_validated_guard_sprint45:74`）—— 两个入口、一句话，一处有判据一处没有。

新增 `train/boundary_sprint232_wbtest.mbt` 三条：`count` 两轴边界（并先压住最后一格合法值
`count(1,0)==2`，否则三条 `==0` 只是在压「什么都返回 0」）；`confusion_matrix` 目标类
`== classes` 报 `target class 2 outside [0, 2)`，再补 `3` 证明措辞不受越界值来源影响；
`fit_validated` 的 `every=1`/`every=0` 都必须给**参数诊断**文案而不是分裂守卫文案。

定向破坏四条：`confusion:27` 与 `:202` 以越界取址 `PanicError` 被杀并点名 `sprint232:42`/`:61`，
`:30` 与 `validate:139` 各 267 中 266 过 1 红并点名 `:42`/`:88`；还原后四处 SHA256 一致。
修后复扫 `confusion.mbt` 28/28、`validate.mbt` 7/7、MS 均 1.0。

## [0.1.384] - 2026-12-28

**洗牌只被验过「同种子同结果」，从没被验过「这个种子给哪个结果」。**

扫四块 36 个候选：`train/topk.mbt` 9/9、`train/metrics.mbt` 10/10、`train/early_stop.mbt` 7/7
一次全杀，`train/batching.mbt` 10 个里 9 killed，唯一 survivor 是 `:17` 的 LCG 步进：

```text
(state * 1103515245 + 12345) & 0x7fffffff
```

`+` → `-` 后全套 1402 条仍然全绿。不是用例少，是既有断言**本来就不区分生成器**：
「同种子两次调用相同」对任何确定性生成器成立；「结果是 `0 .. n-1` 的排列」对任何正确洗牌成立；
「native / wasm / js 同值」只保证**同一份代码**在三处编译一致，管不了**跨版本** ——
常数换掉之后，上一版报告的 `seed=42` 那一轮批次分配再也复现不出来。而模块自己的文档写的是
「同一个种子必须产出同一个 epoch，否则报告过的一次训练跑不出来」。

新增 `train/shuffle_golden_sprint231_wbtest.mbt` 三条：三个具体排列（`(10,42)`、`(16,2026)`、
`(3,7)`，期望值按 Fisher-Yates 独立算参考值，不是从当前输出抄的）；`seed = 0` 回退到 `12345`
且与 `seed=12345` 同值、`seed=-1` 与 `0x7fffffff` 同值；`epoch_batches` 逐批走同一份排列、
`drop_last` 只裁尾巴（前面各批逐位不变）。

定向破坏 `:17` 与 `:47`（`% (i+1)` → `% (i)`，不在 survivor 里，顺手压的一次）各 264 中
261 过 3 红，均点名 `sprint231:23`/`:36`/`:46`；还原后 SHA256 一致。修后复扫
`train/batching.mbt` 10/10、MS 1.0。

## [0.1.383] - 2026-12-28

**图层的三条上界守卫，喂过的都是「远远越界」的 id —— 边界本身从未被构造。**

扫十三块共 143 个候选（`optim/state.mbt` 12/12、`tensor/compare.mbt` 9/9、
`ops/take_rows.mbt` 9/9、`ir/exec.mbt` 10/10、`ops/pad.mbt` 17/17、`ops/select.mbt` 5/5、
`ops/embed.mbt` 6/6、`ops/util.mbt` 11/11、`ir/exec_plan.mbt` 19/19 一次全杀；
`ir/op.mbt` 零候选判 `insufficient-data`），三个真 survivor 全在 `ir/graph.mbt`：

```text
:51   if offset < 0 || offset >= self.nodes.length()   "graph node {id} does not exist"
:80   if idx < 0 || idx >= limit                       "node input {idx} is not yet defined"
:112  if idx < 0 || idx >= limit                       "graph output {idx} is not defined"
```

三处的 `>=` 改成 `>` 后同时存活。既有用例分别喂的是输出 `99`
（`ir/graph_refusals_sprint182_wbtest.mbt:39`）、输入 `9`（`ir/shape_refusals_sprint185:66`）、
`node(0)`（`ir/serialize_wbtest.mbt:135` 的负号那一侧）—— 也就是**远远越界**与
**负号**，差的那一格恰好是 `idx == limit`，也就是唯一能把 `>=` 与 `>` 区分开的输入。

新增 `ir/graph_boundary_sprint230_wbtest.mbt` 三条，每条都钉守卫的**两侧**：
`limit` 被拒（`node(3)`、`add_node` 输入 `3`、`set_outputs(3)` 各自点名文案），
`limit - 1` 被接受（`node(2)` 读出 id 2、`add_node` 用上一个节点当输入、`set_outputs(2)` 成功）。
只压拒绝面不够：那样把守卫放宽成 `idx > limit` 仍无人看守。

定向破坏：`:51` 触发 `PanicError`（越界取数组），点名 `sprint230:48`；`:80` 与 `:112`
各点名 `sprint230:60` / `sprint230:75`（212 中 211 过）。修后复扫 `ir/graph.mbt`
10 个有效候选 10 killed（另 2 个是 `:152`/`:154` 字符串拼接的无效变异体），MS 1.0。

同批两处判**等价**，都带 `revisit_if`：

- `tensor/autograd.mbt:166` `while i >= 0` → `i > 0`：`collect_order` 的后序里 `order[0]`
  是「没有父节点」的那个节点，而任何带 `grad_fn` 的节点都至少有一个父节点 ——
  跳过下标 0 恒为无操作。
- `ir/planner.mbt:148` `prior >= 1.0e30` → `>`：哨兵只在 `prior == 1.0e30` 时有差别，
  此时 `moved ∈ {1e30, 1e30 + switch}` 永远不满足严格的 `moved < picked_cost`
  （初值就是 `1e30`），两条路径的结果同值。

## [0.1.382] - 2026-12-28

**Adam 的 `beta` 守卫守着半开区间 `[0, 1)`，上端压过、下端的合法端点从没被构造过。**

扫四块：`tensor/format.mbt` 10 个候选 9 killed、`ir/serialize.mbt` 2/2、
`optim/plateau.mbt` 8/8、`optim/adam.mbt` 16 个候选 14 killed。
两个真 survivor 在 `:36`（Adam）与 `:74`（AdamW）——同一句守卫：

```text
if !(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0) { ... }
```

把 `beta1 >= 0.0` 改成 `> 0.0`（同句的 `beta2` 一起），两处同时存活。既有用例
`optim/ctor_guard_wbtest.mbt:61` 只压了区间的**上端**（`beta1 = 1.0`、`beta2 = 1.5` 必须被拒）
与 `lr` 两个方向，全部用例里 `beta = 0` 一次都没出现 —— 而「完全不要动量」正是
`beta1 = 0`，它是这个半开区间里合法的那个端点。守卫把端点拒掉，所有用例仍然全绿。

这与前三轮形状不同：S225（下标恒 0）、S226（仿射 `beta` 恒 0）、S228（向量恒 0）都是
**零作为加法单位元抹掉了被测符号**；这一轮不是抹符号，是**端点从未被构造**。

新增 `optim/adam_zero_beta_sprint229_wbtest.mbt` 两条：`p = 1.0`、`g = 0.5`、`lr = 0.1`、
`beta1 = beta2 = 0`、`eps = 0.5` 时手算 `m = 0.5`、`v = 0.25`、`bias = 1 - 0^t = 1`，
一步更新 `0.05`（`p = 0.95`）、两步更新量不变（`p = 0.90`，同时钉住 `1 - beta^t` 这个写法）；
AdamW 在 `weight_decay = 0` 时同值，并再压一次 `beta1 = -0.1` 仍被拒 —— 收紧下界不等于
把负值合法化。

定向破坏 `:36` 与 `:74` 各改一处：分别点名 `sprint229:31` 与 `sprint229:52` 红
（165 中 164 过）。修后复扫 `optim/adam.mbt` 16/16、MS 1.0。

`tensor/format.mbt:174` 的 `<=` → `<` 判为**等价**而非缺口：容差 `1e-3·(1+|stored|)` 是
非二进制小数，而 `stored` 与 `computed` 都是 f32 定量后的二进制数，二者永不可能精确相等，
`<` 与 `<=` 在所有可达输入上同值。`revisit_if`：容差若改成 `2^-10` 这样的二进制常量，
边界立刻可达，必须补一条正好落在边界上的用例。

## [0.1.381] - 2026-12-28

**`l2_distance` 的减号，只在「一边是零向量」的用例里被验过。**

扫四块从未进过扫描的面：`ops/bmm.mbt` 4/4、`ops/attention.mbt` 7/7、
`ops/scatter.mbt` 8/8 一次全杀（这三个小核的实现是「切 batch 复用 `matmul` /
`softmax`」或「窗口累加」，变异射程内的算符本来就少），`tensor/tensor.mbt` 16 个里
15 killed，唯一 survivor 是 `:261` 的 `l2_distance`：

```text
let d = self.data[i] - other.data[i]
```

`-` → `+` 之后，全仓库唯一的值断言 `tensor/device_move_sprint36_wbtest.mbt:98` 照样过 ——
它的 `a` 是 `[0.0, 0.0]`，`0 - 3` 与 `0 + 3` 平方后一样；`b.l2_distance(a)` 只是同一式子的
另一个方向，不是第二条判据。这是 S225（`log_softmax` 的 `+ i`，`i` 恒 0）、
S226（`batch_norm` 的 `+ beta`，`beta` 恒 0）之后同一形状的第三例：**判据的输入让被测的
那个符号消失了**。

新增 `tensor/l2_distance_nonzero_sprint228_wbtest.mbt` 一条，四个断言：两边都非零
（`[1,2,3]` 对 `[3,6,3]`，差 `(-2,-4,0)`，期望 `sqrt(20)`）；对称；自身距离为 0
（写成和会变成 `2·||a||`）；只差一个坐标时距离恰为 1 且两个方向都对。

定向破坏 `:261` 的 `-` → `+`：断言红，`msg` 里打出 `7.2111…` vs want `4.4721…`；
还原后 SHA256 一致；修后 `tensor/tensor.mbt` 16/16 MS 1.0。库代码零改动，
`tensor` 122 → 123，全仓 1396 → 1397。

另记一次环境事故：首轮扫 `tensor/tensor.mbt` 时本机离线 50 分钟、进程被硬杀，恢复后先核
工作区（`git diff tensor/tensor.mbt` 为空、`.csiv/变异.jsonl` 无半行）再重扫 —— 扫描与
门禁都会读写同一批源文件，不能并发。

## [0.1.380] - 2026-12-27

**`topk` 把「这一行从哪里开始」写了两遍（前向 + 反向），而两份都只在 rank 2 上被验过。**

扫四块从没进过变异扫描的判据面：`ops/pool.mbt` 26（25 killed，1 survivor）、
`ops/gather.mbt` 9/9、`ops/bce.mbt` 14/14、`ops/topk.mbt` 30（28 → 30 killed）。

`pool.mbt:17` 的 survivor 是等价：`s <= 0` → `s < 0` 只丢掉 `s == 0`，
而 `s = if stride == 0 { kernel } else { stride }` 且 `kernel > 0`，这一格不可达。
与 `conv.mbt:226` 是同一个「stride 0 表示用 kernel」约定的两处，
`revisit_if`：若哪天 `stride 0` 改成「不移动」，这里立刻变除零缺口。

`topk` 的两个 survivor（`:65` 前向、`:129` 反向）是逐字相同的五行坐标反解。
变异把 `size == 0` 改成 `size != 0`，等于除法永远除以 1、`rest` 不再递减。它在 rank 2 上
**完全不可见**：只剩一次除法，而 `o < shape[0]` 恒成立，`rest / size` 永远是 0。既有唯一
的多行用例 `topk_edges_sprint13_wbtest.mbt:52` 输入 `[2,3]` 转置成 `[3,2]`，正好是 rank 2。

新增 `ops/topk_rank3_line_base_sprint227_wbtest.mbt` 两条，都用 `[2,3,3]`（六条线）：

- 前向：六条线的 argmax 位置**互不相同**（`1,2,0,1,0,1`）、值也不同，`largest=false`
  的 12 个值逐元素钉住；
- 反向：梯度只落在六条线各自被选中的槽位（扁平 `1,5,6,10,12,16`）。

写的时候两处笔误都被测试当场抓住，记进证据：`largest=false` 我一开始只写了三条线的
期望值（6 个元素 vs 实际 12 个）；最后一条线的槽位写成 17（实际 16）。

定向破坏：`:65` 让**两条**新用例同时红，`:129` 只让梯度那条红 —— 正好印证两份反解
各管一段（前向错了值就错，反向错了值对而梯度错）。还原 SHA256 一致；修后 `topk`
30/30 MS 1.0。库代码零改动，`ops` 270 → 272，全仓 1394 → 1396。

## [0.1.379] - 2026-12-27

**`batch_norm` 的 `beta` 在每一份用例里都是 0，`gamma`/`beta` 的梯度从来没有被读过。**

扫 `ops/norm.mbt`（41 个候选，38 → 41 killed）与 `ops/loss.mbt`（33，一次 1.0）。
`loss.mbt` 的 1.0 是记录而不是运气：`cross_entropy` / `nll_loss` / `mse_loss` 的
空批次与 target 长度那两轮已经磨过。

`norm.mbt` 的三个 survivor 全在 `batch_norm`，且都不是守卫问题：

- `:116` 前向 `xhat * gamma + beta` 的 `+` → `-`：每一份 `batch_norm` 用例的 `beta`
  都是 `[0, 0]`（`einsum_norm_guard_sprint53_wbtest.mbt:135`、`batch_norm_empty_batch_sprint151_wbtest.mbt:14`），
  `+0` 与 `-0` 同值；
- `:146` / `:147` 的 `gg[ch] += dy*xhat`、`gb[ch] += dy` 改成 `-=`：`gradcheck` 的
  `row_vjp` 只对**输入**做中心差分（`check_vjp(f, x, cotangent)` 里没有参数张量），
  而 `y` 对 `gamma`/`beta` 是仿射的 —— 仿射系数错号只改变 `dL/dgamma`、`dL/dbeta`，
  不影响 `dL/dx`。`layer_norm` 的 `gamma`/`beta` 走原语组合，错不进手写累加器；
  `batch_norm` 手写了 `gg`/`gb`，却没有一条用例读过它们。

新增 `ops/batch_norm_affine_and_param_grad_sprint226_wbtest.mbt` 两条，输入
`[1,2,3,1]`（通道 0 `[1,2,6]`、通道 1 `[0,-4,-2]`，`eps=0`）：

- 前向：`gamma=[2,-0.5]`、`beta=[0.5,1.25]`，逐元素对手算值；
- 参数梯度：cotangent **非均匀**（`[1,-2,0.5|3,0.25,-1]`），断言
  `gamma.grad=[0.6943651,3.3680484]`、`beta.grad=[-0.5,2.25]`。

写用例时踩到两个会让人白写的坑，都记进证据：`xhat` 的和**天然为 0**（中心化的定义），
所以 `dy` 全 1 时 `sum(dy*xhat)` 恒为 0，`gg` 的错号两边都一样；`[1,C,1,1]` 单像素时
`xhat` 恒为 0，`gg` 同样退化。取 `H=3` 且 cotangent 非均匀，两个坑才都绕开。

定向破坏三处全部是**断言红**并点名新用例（与上一轮「三处崩溃 + 一处断言」相反，
这一轮判据真在钉数值），还原后 SHA256 一致；修后 `norm.mbt` 41/41 MS 1.0。
库代码零改动，`ops` 268 → 270，全仓 1392 → 1394。

## [0.1.378] - 2026-12-27

**`log_softmax` 只验过末轴，`gelu` 的奇次项被 5e-2 的容差吞掉——两处都不是守卫写错，
而是判据挑的位置太舒服。**

这一轮扫了两块内核：`ops/matmul.mbt` 85 个候选（82 killed，MS 0.9647）与
`ops/activation.mbt` 53 个（49 → 53 killed，MS 0.9245 → 1.0）。

`matmul.mbt` 的三个 survivor（`:38` `:72` `:82` 的 `+ 4 <= dim` → `<`）是**累加顺序**
变化：最后一块从四路展开退给 `dot_transposed`，数学对象不变，相对误差 ~1e-16，仓库对
`matmul` 全是容差断言 —— 按契约等价放行，`revisit_if` 写「哪天承诺逐位可复现」。
（同批先采 60/85 再补全，补全没有新增 survivor，但 60 个也不能拿来当结论。）

`activation.mbt` 的四个 survivor 分两组：

- `log_softmax` 的 `outer = numel / (dim_size * inner)`、`base = o * dim_size * inner + i`
  （`:206` `:213` `:245`）：全部既有用例都走 `dim=1` 的二维输入，`inner == 1`，于是 `i`
  恒为 0、`*` 与 `/` 同值。**同一文件里的 `softmax` 有 `dim=0` 的 `[3,4]` 梯度用例，
  它的 `i` 会跑到 3 —— 两个函数共用一套布局代码，只验过其中一个。**
- `gelu` 的 backward 重算 `inner = c * (x + 0.044715 x³)`（`:62`）：符号反向让
  `gelu'(1)` 从 1.08296 变成 1.08699（**0.37 %**），而唯一覆盖它的是 `gradcheck` 的
  `row_vjp`，容差 5e-2。缺陷藏在「比数值噪声大、比容差小」的那一段。

新增 `ops/activation_axis_and_gelu_sprint225_wbtest.mbt` 两条：

- `log_softmax(x, dim=0)` 于 `[2,3]`，三列输入差取 **3 / 4 / 8（互不相同）**——若三列同差，
  「丢掉 `i`」的错版仍会让三列看起来一致，用例会变成同义反复；断言每列的差、每列的绝对值
  （`-d - ln(1+e^-d)`）与 `sum(log_softmax)` 的梯度 `1 - 2·softmax`；
- `gelu` 的 backward 在 `x = 1.0` / `-1.5` 处与中心差分对齐，不重写算式。

**步长是这一轮最贵的一课**：`from_data` 默认 `F32`，仓库 `core.DType` 没有 `F64`，
`h = 1e-5` 的中心差分在 f32 存储下量出的不是导数（实测 1.08480 vs 真值 1.08296，
误差 0.17 %，比要抓的缺陷还大）。改 `h = 1e-3`、容差 `2e-4·(1+|numeric|)` 才让量化噪声
（~6e-5）与缺陷（0.004）分开。

定向破坏四处：`:206` `:213` `:245` 都是负下标**崩溃**（点名 `log_softmax` 用例，只证明
`i > 0` 这条路被走到了），`:62` 是**断言红**。另做一次不崩溃的破坏确认断言在干活：
`:213` 的 `+ i` 改成 `+ 0`（三列都读第 0 列）→ 红在「第 1 列的差」。还原后 SHA256 一致。
库代码零改动，`ops` 266 → 268，全仓 1390 → 1392。

## [0.1.377] - 2026-12-27

**`transpose` 的一句守卫守两个轴，既有用例各占一个格子——`a0 == rank` 从来没被访问过。**

这一轮扫了四块没进过扫描的判据面：`tensor/view.mbt` 35 个候选、`ops/reduce.mbt` 16、
`ops/elementwise.mbt` 18、`tensor/create.mbt` 11，共 80 个。后三块一次 16/16、18/18、
11/11 全 killed（MS 1.0）——它们被早年的空集 / NaN / 上界轮次磨过。`view.mbt` 剩 1 个
survivor（MS 0.9714）：`:136` 的
`if a0 < 0 || a0 >= rank || a1 < 0 || a1 >= rank` 把 `>=` 改成 `>` 仍全绿，因为
`create_view_sprint37_wbtest.mbt` 试的是 `transpose(-3, 0)`（`a0 < 0`）与
`transpose(0, 2)`（`a1 >= rank`）—— **`a0 == rank` 没人碰过**。

后果不是文案不对，而是**拒绝面掉级**：`transpose(2, 0)` 在 rank 2 上会拿 `shape[2]`
去写 `out_shape`，越界读成 `PanicError`，调用方的 `try { } catch { e => … }` 捕不到。

新增 `tensor/view_transpose_axis_boundary_sprint224_wbtest.mbt` 一条：`(2,0)`、`(0,2)`、
`(2,2)` 三个组合报同一句 `transpose dimension out of range`（把两个轴的边界钉在同一份
判据上，将来拆成两句守卫、只改一句也会红），外加 `transpose(-2, -1)` 仍然合法且数据
真的交换——免得上面三条只证明了「什么都会被拒」。

定向破坏 `:136` 的 `a0 >= rank` → `a0 > rank` 点名新用例（形态是进程崩溃，因为
`PanicError` 不可捕获，这本身证明该格子是越界读而不是拒绝）。还原后 SHA256 一致；
修后 `tensor/view.mbt` 35/35 killed、MS 1.0。库代码零改动，`tensor` 121 → 122，
全仓 1389 → 1390。

## [0.1.376] - 2026-12-27

**`ops/conv.mbt` 第一次进扫描：`91` 个候选里 `12` 个存活，全部落在「通道数、样本数、
窗口行列都等于 1」这个角上——多通道卷积的 backward 一直没被验证过。**

抽样 20 个时只报 3 个 survivor（MS 0.85），补全 91 个后是 12 个（MS 0.8681）。这 12 个
的共同形状是**都只在一个坐标取 0 时才与正确值重合**，而既有用例恰好把那个坐标钉死在 0：

- 通道段：`w_o = oo * c * kh * kw`、`in_c = in_n + cc * h * w`、`w_c = w_o + cc * kh * kw`；
  既有梯度用例全是 `[1,1,4,4]` 对 `[1,1,3,3]`（`c==1, o==1`），`examples/cnn_train.mbt`
  是 `1→4` 通道（仍 `c==1`）。**「权重梯度写进相邻通道」「用了别的输入通道的权重」
  这种错，形状对、元素数对、不报错。**
- batch 段：`in_n = nn * c * h * w` 与 `gx`/`gw` 的分配长度；只补 `c>=2` 不够，
  `n==1` 时 `nn / c` 与 `nn * c` 都是 0。
- 窗口原点：`max_pool2d` 的 NaN 兜底扫描里 `(nc*h + oh*s + yh) * w` 与 `row + ow*s + yi`；
  既有五条 NaN 用例全是 `2x2` 输入 + 核 2 + stride 2，只有一个窗口，两个乘数恒为 0。
  偏移反向时兜底扫描会**去看隔壁窗口**，看不到 NaN 就把该窗口池化成有限的极大值——
  与 S61/S62 修掉的 `-1.0e308` 哨兵同属「NaN 被当成实数」，只是从值换成了地址。

新增 `ops/conv_channel_bookkeeping_sprint223_wbtest.mbt` 三条，`1x1` 核把通道维度与窗口
几何分开，判据是精确整数而不是容差：

- `c=2, o=3`：`dL/dx[c] = Σ_o w[o][c] = [101.5, 1010.25]`、`dL/dw[o][c] = Σ_pos x[c] = [7, 10]`
  三段各自拿到自己的值；
- `n=2, c=2, o=2`：样本 1 的 `[101, 1010]` 不许写进样本 0（写错即 `[202, 2020, 0, 0]`）；
- `4x4` + 核 2 + stride 2 四个窗口，NaN 分别放在**偏移之后才够得着**的 idx 14 与 idx 7，
  同时钉住兜底路径的梯度落点（四个窗口各 1 分，落在 5 / 7 / 13 / 14）。

定向破坏七处：`:141` 红 `:26`、`:296` 红 `:60`、`:137` 红 `:47`，其余五处（`:133`
`:134` `:156` `:157` `:293`）是索引越界**崩溃**而非断言红——按纪律同样算 killed，但证据里
写明「崩溃」不等于「数值被钉住」。还原后 `SHA256` 一致。

修后同 seed 全采 91 个：**87 killed / 4 survived / MS 0.956**。剩下 4 个（`:226` `s<=0→<`、
`:267` `best-best→best+best`、`:279` `nan_acc+(v-v)→-`、`:305` `found>=0→>`）逐条论证为
等价并写 `revisit_if`，不补后门用例。库代码零改动，`ops` 263 → 266，全仓 1386 → 1389。

## [0.1.375] - 2026-12-27

**`optim/` 第一次进扫描：裁剪的 `norm + 1.0e-6` 改成减号，全套仍绿——而在亚 eps 区间
那等于把梯度反向放大。**

`clip_grad_norm` 与 `clip_grad_norm_per_param` 都用 `max_norm / (norm + 1.0e-6)` 缩放，
那个 `1e-6` 的作用是把分母推离 0。既有用例全部落在 `norm >> 1e-6` 的区域，加减 `1e-6`
的差别淹没在容差里，于是 `+→-` 存活（`optim/sgd.mbt:163`、`:224`，MS 0.9）。能看见的区域是
`max_norm < norm < 1e-6`：`norm - 1e-6 < 0`，缩放因子变负，梯度**方向反了还被放大**
（`norm` 越接近 `1e-6` 放大越多）；`norm == 1e-6` 正好除以 0，整条梯度变 `inf`。
裁剪存在的理由是「把爆炸的一步压回预算内」，反向放大是它最不该做的事。

新增 `optim/clip_epsilon_sprint222_wbtest.mbt` 三条，判据写在契约层（方向不变 / 结果有限 /
幅度不超预算），不钉算式本身——换成 `norm.max(1e-6)` 这类等价写法应当仍然通过：

- 全局裁剪 · 方向：`grad 5e-7`、`max_norm 1e-7` → 结果为正且 `|g| ≤ 1e-7`（减号写法给 `-0.2`）；
- 全局裁剪 · 零点：`grad 1e-6` → 有限、非 NaN、为正（减号写法给 `inf`）；
- 逐参数裁剪：同区间下方向不变，且返回的范数不许虚报成比预算更大。

同一个包的另一半是**等价变异**，按纪律不补用例：`optim/scheduler.mbt:51`、`:85` 的
`if epoch <= 0 { return base }` 改成 `<=→<` 后，`epoch == 0` 走 `pow(gamma, 0)`，
IEEE 下恒为 `1.0`，与直接返回 `base` 逐位相同；负数 epoch 的整数除法向零截断同样得 0。
补用例只能钉分支而不是行为，记在证据里并写明 `revisit_if`（改成连续插值就变真缺口）。

定向破坏两处：`:163` 红两条（`:55` 方向、`:67` 零点有限）、`:224` 红一条（`:82`），
还原后 `SHA256` 一致。修后 `optim/sgd.mbt` 全采 20 个 **20 killed / MS 1.0**；
`scheduler` 保持 12/14。库代码零改动，`optim` 160 → 163，全仓 1383 → 1386。

## [0.1.374] - 2026-12-27

**`ir/shape_infer.mbt` 第一次进变异扫描：68 个候选里 4 个存活，全都是「既有用例把输入挑得太好」，
没有一个是等价变异。**

这一层是 shape 契约唯一的静态判据（565 行里 93 行含比较），此前从未进过扫描。`--seed 232`
采 14 个先暴露 3 个，全采后补出第 4 个：

| 位置 | 变异 | 既有用例为什么沉默 |
|---|---|---|
| `stack` 轴插入 `if k == d` | `==→!=` | 只试过 `[2,2] + [2,2]`，方形操作数让「2 插哪儿」都得 `[2,2,2]` |
| `gather` 非轴越界 `k != d && index[k] > data[k]` | `!=→==` | 只让被 gather 的那根轴变宽（合法），非轴加宽一次没试过 |
| `conv2d` 的 numel 连乘 `total = total * d` | `*→/` | 输出元素数都装得进 cap，乘和除都得「不超过」 |
| `dim_of` 的轴上界 `d < 0 \|\| d >= rank` | `>=→>` | 越界轴一律用 `7` 这种远值试，`d == rank` 这个**边界本身**没人试过 |

新增 `ir/shape_infer_gaps_sprint221_wbtest.mbt` 四条：

- **stack** 操作数用 `[2,3]`，三个插入位置都断（0 / 1 → `[2, 2, 3]`，2 → `[2, 3, 2]`）；
- **gather** 两侧都断：被 gather 轴加宽合法（`[2,3]` + `[2,5]`），非轴加宽被拒且点名
  （`gather index axis 0 is 3, wider than the data's 2`）——变异是把守卫**反向**，只断一侧会漏掉一半；
- **conv2d** `2 * 2 * 32768 * 32768 = 2^32`：每个因子都远低于 2147483647，只有连乘能看见；
- **`dim == rank`** 按名字被拒（`dimension 2 out of range for rank 2`），负端 `-rank` 归一为 0 仍合法。

定向破坏四处，各跑一次，全部点名新用例：`k!=d→k==d` 红在 `:50`、`total*d→total/d` 红在 `:72`
（该报 cap 却 `no error`）、`k==d→k!=d` 红在 `:40`（`[2,2,2] != [2,2,3]`）、`d>=rank→d>rank`
红在 `:73` 且是 **PanicError**（守卫一旦放到 `>`，`shape[rank]` 就是越界读，用例名把这件事写在标题里）。

一个必须记下的构造坑：conv2d 走 `add_node` 声明真实输出形状时，`add_node` 自己就按 numel 拒收（S68），
图根本建不起来——测到的是 `add_node` 而不是 infer 的连乘守卫。所以那条用例声明装得下的假形状
`[1,1,1,1]`，再直接调公开的 `Graph::infer_shapes`；`verify` 不行，它会先比声明与推断，把这条变成
`ShapeMismatch`。

`ir/shape_infer.mbt:533` 那个 `idx >= values.length()` 是**结构性不可达**的索引安全边界（S185 的注释
写明：`add_node` 与 `graph_from_json` 都会先拒同样的引用，而 `Graph` 只能经 `add_node` 构造），
`>=→>` 存活属于「按公开 API 不可达」，不记成缺口、也不写用例从后门构造非法图。
库代码零改动，`ir` 205 → 209，全仓 1379 → 1383。

## [0.1.373] - 2026-12-27

**`scatter_add` 的索引守卫是 `idx < 0 || idx >= last`，而上界只被「远远越界」的
输入试过：把 `>=` 改成 `>`，全套用例仍绿。**

`ops/scatter.mbt:38` 拒绝越界索引，`last = t.shape[rank-1]`。既有拒绝用例传的是
`5` 而 `last = 3`——它证明「有东西会被拒」，不证明**边界就是边界**。唯一能区分
`>=` 与 `>` 的值是 `idx == last`，也正是最危险的那个：写入位置变成
`row * last + last`，即**下一行的第一个元素**。所有形状检查都通过，不抛异常，
一行更新悄悄落到另一行上。

新增 `ops/scatter_index_bounds_sprint220_wbtest.mbt` 两条，三侧都钉：

- **`idx == last` 必须被拒**，且消息点名该索引与合法半开区间
  （`scatter_add index 3 at 3 outside [0, 3)`）——守卫一旦放宽，这条会静默成功；
- **`idx == -1` 同样被拒**（`at 0` 点名位置），两条拒绝之后基张量与源张量逐元素未变；
- **`idx == last - 1` 必须合法**且落在每一行的最后一列：`[2,3]` 两行各三个元素都指向
  列 2，结果必须是 `[0,0,6, 0,0,15]`——守卫一旦收紧到 `>= last - 1`，最大合法索引
  会被拒；这一条同时把 `row * last + idx` 的行内步长钉住。

定向破坏三处：`idx >= last → > last`（新用例名出现，整个测试进程被越界写带崩，
`rc=4294967295`）、`idx < 0 → <= 0` 红、`idx >= last → >= last - 1` 红；还原后
`SHA256` 一致，复跑 8/8 killed，`MS 0.875 → 1.0`。库代码零改动，`ops` 261 → 263，
全仓 1379/1379。

同批扫过 `ops/select.mbt` 5/5、`ops/take_rows.mbt` 9/9、`ops/util.mbt` 11/11、
`ops/pad.mbt` 17/17、`core/dtype.mbt` 6/6，均 `MS 1.0`；`core/device.mbt` 的六个
候选全是 `String + String`，`+ → -` 不通过类型检查，判 6 个 `invalid`、`MS` 不可测。

## [0.1.372] - 2026-12-27

**`einsum` 的标签闸门是 `'A'..'Z'` 与 `'a'..'z'` 两段区间，四个边界字符一直没被
走过：把任一端的比较改成严格不等，全套用例仍绿。**

`ops/einsum.mbt:74` 的 `einsum_is_label` 决定「这个字符能不能当标签」：

```
(code >= 65 && code <= 90) || (code >= 97 && code <= 122)
```

变异实测（seed 107）把 33 个候选全部跑完，只剩第 74 行存活。既有的 spec 全是
`i/j/k/b` 这类区间内部的字母，所以 `>= 65 → > 65`（拒掉 `'A'`）、`<= 90 → < 90`
（拒掉 `'Z'`）、以及小写的同一对，都不会让任何断言变红。失败方式是最难查的那种：
一份**合法**的 spec 因为用了字母表两端的名字被判「不是 ASCII 字母」，调用方却拿不到
任何提示——而且 `A`/`Z` 恰好是「按字母表给维度起名」最自然的开头与结尾。

新增 `ops/einsum_label_boundary_sprint219_wbtest.mbt` 两条，两侧都钉住：

- **四角必须可用**：`"AZ,Zq->Aq"`（大写两端）、`"za,aq->zq"`（小写两端，`'z'` 同时
  出现在输出侧）、`"aZ,Zq->aq"`（同一条 spec 里大小写混用）三种拼法，都与
  `"ij,jk->ik"` 在同样两个张量上逐元素相等。只钉这一侧会让区间**悄悄变宽**。
- **区间外的邻居必须仍被拒**：`'@'`(64)、`'['`(91)、`` '`' ``(96)、`'{'`(123)
  四个字符逐个断言报出 `InvalidArgument: einsum label '…' is not an ASCII letter`，
  消息里点名是哪个字符。只钉这一侧会让区间**悄悄变窄**。

定向破坏五处（四端各改严格不等 + 起点放宽到 64）逐个变红，还原后 `SHA256` 一致；
整体复跑 33/33 killed，`MS 0.97 → 1.0`。库代码零改动，`ops` 用例 259 → 261，
全仓 1377/1377。

同批扫过 `nn/pool.mbt`（2/2）、`nn/linear.mbt`（3/3）、`nn/init.mbt`（8/8）、
`nn/batchnorm1d.mbt`（3/3）、`nn/groupnorm.mbt`（5/5）、`nn/embedding.mbt`（2/2）、
`train/early_stop.mbt`（7/7）、`train/history.mbt`（12/12）、`train/topk.mbt`（9/9），
全部 `MS 1.0`；`ops/solve.mbt` 无可变异位置，脚本判 `insufficient-data` 退 3，
不记 1.0。

## [0.1.371] - 2026-12-27

**`Conv2d::new` 交给初始化策略的 `fan_out = out_channels * k * k` 被改成整数除，
没有任何用例变红——因为默认初始化的界只读 `fan_in`，而 Conv2d 的用例从来没传过
`init~`。**

`nn/conv.mbt:44-45` 把两个扇出数算出来递给 `init.tensor(...)`：

```
fan_in  = in_channels  * kernel_size * kernel_size     ← 变异即红（默认初始化读它）
fan_out = out_channels * kernel_size * kernel_size     ← 变异全绿
```

`Init::default()` 的 `uniform_bound` 是 `1/√fan_in`，`fan_out` 在那条路径上根本
不参与；只有 `xavier_uniform` / `xavier_normal` 的界是 `√(6/(fan_in+fan_out))`。
所以这一处的判据藏在「非默认初始化」这条没人走过的路上。

新增用例不复刻分布统计（`max/min` 只是逼近边界，会抖），而是把「层传进去的两个数」
直接钉住：同一个种子、同一个形状，一条用 `Init::xavier_uniform()` 建层，另一条用
`Init::xavier_uniform().tensor([out, in, k, k], fan_in=in*k*k, fan_out=out*k*k, seed=同)`
显式构造——两份权重必须**逐位相同**。再加一条非零对照：`fan_out=0` 的那份必须
不同，否则说明 `fan_out` 压根没进界。

定向破坏：`fan_out` 换成 `/` 后新用例红并点名；`fan_in` 换成 `/` 后红（`init_wbtest`
的默认界用例也一起红）。两次还原 `SHA256` 一致，`MS 0.5 → 1.0`（本轮该文件只有
2 个有效变异，`smallSample: true`，只作趋势）。库代码零改动。

同批扫过 `nn/transformer.mbt`（2 个有效变异，`MS 1.0`，`smallSample`）与
`nn/attention.mbt`（6/6 killed，`MS 1.0`）。

## [0.1.370] - 2026-12-27

**`LSTMCell` 的四个门按 `[i; f; g; o]` 摞在同一个投影里，切片偏移是 `2 * hidden`
与 `3 * hidden`；把这两处换成 `/` 后没有任何用例变红。**

变异实测（`nn/lstm.mbt`，seed 53）首跑 `MS 0.5`，四个 survivor 全落在切片偏移上：
第 103、104 行是 g 门的 `2 * hidden`，第 109、110 行是 o 门的 `3 * hidden`。
既有的 LSTM 用例断言形状、`c` 会动、`h'` 的 tanh 上界、四个参数都拿到梯度——
**门序本身没有一条数值判据**，摆错位置时上面四条一起通过。

新增两条解析值用例（不是 golden 输出）：

- 输入通路：权重清零，g 门四行置 100（`tanh(100) == 1.0`），再把某一行置 200
  （`sigmoid(200) == 1.0`），看 `c'`/`h'` 是否按公式移动。`prev_c = 2` 让四个分支
  两两可分：baseline `(1.5, 0.5·tanh 1.5)`、i 探针 `(2.0, 0.5·tanh 2.0)`、
  f 探针 `(2.5, 0.5·tanh 2.5)`、o 探针 `(1.5, tanh 1.5)`。
- 隐藏通路：同样的探针改放在 `h_proj`、`prev_h = 1`。第一版只做输入通路时，
  `gh` 的两处切片（104、110）仍存活——那里 `prev_h = 0`、`h_proj` 全零，`gh`
  恒为 0，切哪一段都一样。

四处定向破坏（103/104/109/110 逐个换成 `/`）都让新用例变红，还原 `SHA256` 一致；
`MS 0.5 → 0.75 → 1.0`（8/8）。库代码零改动。

## [0.1.369] - 2026-12-27

**`Dropout` 的种子判定是 `seed >= 0`，把 `>=` 改成 `>` 后全套 191 条 nn 用例仍绿——
因为既有的三条种子用例用的是 `seed=3` / `4` / `9`，没有一条落在下界 `0` 上。**

`seed=0` 是合法输入：它是闭区间的下界，也是 `Linear::new` 的同一约定（`seed >= 0`
复现遮罩序列，负值派生独立流）。改成 `>` 之后 `0` 掉进派生支，key 变成
`-1 - fresh_id()`，每构造一次就不同——「可重建模型」这件事在 `seed=0` 上静默消失，
而没有任何断言看得见。

新增两条：

- `seed=0` 两次构造必须抽出逐位相同的遮罩（64 个元素、`p=0.5`，偶然相同的概率
  是 2^-64），并断言遮罩里仍有存活元素，防止「两次都全丢」冒充「相同」。
- `seed=0` 与同参数的无种子构造十次里至少九次不同，防止把 `0` 当成「没给种子」。

定向破坏（`>=` → `>`）后新用例红并打出「seed=0 没有复现」，还原 `SHA256` 一致。
同一文件的第 56 行（`draw >= p` → `draw > p`）仍存活，判为**等价变异体**：
两者只在 `draw` 恰好等于 `p` 时分岔，而从外部无法把 RNG 拨到那个点上——
`MS 0.6 → 0.8`，剩下的 0.2 按等价记录，不留假待办。库代码零改动。

## [0.1.368] - 2026-12-27

**把 `epoch <= 0` 的早退改成 `<`，`CosineAnnealingLR` 第 0 步的速率就比 `base` 多 1 ulp——
而没有任何断言看得见。**

`optim/scheduler.mbt` 里两个日程器都写着 `if epoch <= 0 { return self.base }`。变异到 `<`
之后它们分道扬镳：

- `ExponentialLR` 还是返回 `base`。IEEE 754 规定 `pow(g, 0) == 1.0`，`base * 1.0 == base`，
  这条是**等价变异体**：不是漏测，补断言也杀不掉它。
- `CosineAnnealingLR` 走公式 `min_lr + (base - min_lr) * (1 + cos 0) / 2`。`cos 0 == 1.0`、
  `* 2 / 2` 精确，于是它退化成 `min_lr + (base - min_lr)` ——在部分 `(base, min_lr)` 上
  **不是** `base`，差 1 ulp。实测：`base = 0.1199045109325068`、`min_lr = 0.05731828245026754`
  时公式给 `0.11990451093250681`；`base = 0.7320846591262061`、`min_lr = 0.09635513716836891`
  时给 `0.732084659126206`（偏小）。两个方向都有。

### 这一版做了什么

`optim/scheduler_epoch_zero_sprint213_wbtest.mbt`：上面两组 1-ulp 对各自断言 `lr(0)`
**逐位**等于 `base`，负 epoch 与 0 同口径（早退而不是外推），并加两条「过了 0 必须真的衰减」
（否则「永远返回 base」也能满足前面几条）。指数日程器的 0/负 epoch 一并钉住，文件头写明
它对 `<` 不敏感、是等价变异体。

定向破坏第 132 行 `<=` → `<`，该用例红并打出**差 1 ulp 的实数**：
`0.11990451093250681 != 0.1199045109325068`（rc=2）；还原后 `SHA256` 一致。
同 seed 复跑变异：`MS 0.75 → 0.875`，第 132 行从 survived 变 killed，第 85 行仍 survived
（等价，已判）。

### 为什么这不是「为了 1 ulp 发一版」

训练循环几乎都从 epoch 0 开始：`lr(0)` 是这条早退承诺的**全部内容**，1 ulp 不可见，
但「与 `base` 逐位相同」这句话本身是可断言、也可被改坏的。变异的用处就在这里——
它把一句只有自然语言写着的承诺，变成一条会红的判据。

## [0.1.367] - 2026-12-27

**同一个文件、同一个变异，可以报 `MS 0.875` 也可以报 `MS 0.625`：差别不在代码，在命令跑了谁。**

`tensor/view.mbt` 第 277 行是 `cat` 反向闭包里的 `chunk * t.shape[0]`。把它改成 `/`，
用 `--cmd "moon test -p walkzzz/torch/tensor"` 跑变异，结果是 **survived**——
看上去像「cat 反向的行数乘法没人盯」。

换成 `-p walkzzz/torch/ops` 复跑，同一个变异 **killed**：盯住它的两条断言都在 ops 包里，
`ops/cat_grad_sprint69_wbtest.mbt` 当场红。反方向同样成立：同一文件在 ops 口径下
`MS 0.625`、三个 survivor 全部落在 tensor 包内部的路径上，而看住那些路径的断言在 tensor 包里。

所以这两个数字都不是这个文件的 `MS`，只是各自口径的 `MS`。这不是库的缺陷，
是**读数字的方式**错了——工具当时只报 `cmd` 字符串，不报它覆盖了谁。

### 这一版做了什么

- **`ops/cat_grad_rows_sprint212_wbtest.mbt`**：两个行数**不同**的块（`[2, 2]` 与 `[1, 2]`）
  反向，权重逐元素不同。此前两条 cat 反向用例的块首轴都是 1（`[1, 2]`）或是 1 维（`[3]`），
  「按行切」与「按尾宽切」在那种形状上算出来的长度一样，只有行数不为 1 的块能分开。
- **技能侧（1.49.0）**：`变异.py` 输出新增 `scope` 段（`package` / `consumers` / `restricted` / `hint`），
  由项目自己的 `moon.mod` + `moon.pkg` 算出「变异落点还被谁引用」，`-p` 收窄时报出提示；
  规则 12 新增 ⑥「口径是结论的一部分」。库代码仍然零改动。

### 这一版的判断

口径错误有两个方向，都必须自己交代：`-p` 指本包而消费方还有断言 → `MS` 偏低、
survivor 是假象；`-p` 指别的包 → 本包自己的用例根本没跑，`MS` 既不是上界也不是下界。
单包口径的数字不与其它轮比较，也不单独充当「断言弱/硬」的证据——要结论就跑整仓用例。

## [0.1.366] - 2026-12-27

**库代码这一版没改一行：改的是「测试能不能分辨上限判据」。把 `numel` 累加器的
`n <= numel_limit` 改成 `<`，全套 1368 条一条都不红。**

判据本身是对的。`core/shape.mbt` 的累加器在 `n` 越过上限后停止增长，于是
`[2147483647, 2]` 会继续乘到 4294967294 再拒。可这条边界上没有断言：S68 那批用例
（`46341^2`、`65536^2`）在**第一个轴就**越限，`<` 与 `<=` 给出同一结果。变异测试把
这件事指了出来——`变异.py` 对 `core/shape.mbt` 首跑 `MS 0.875`，唯一的 survivor 就是
第 69 行的 `<=` → `<`。

那个 survivor 不是等价变异体。`[2147483647, 2]` 的形状要两倍元素数，`<` 让累加器
停在上限、跳过 `n > numel_limit` 的拒绝，返回一个合法样的 `2147483647`——正是 S68
修掉的「形状说四十亿、计数说一半」，只是落在边界的另一侧。

### 三条用例与两次见证

- `[2147483647]`、`[2147483647, 1]`、`[1, 2147483647]` 返回 `2147483647`：上限本身合法
  （这三条 `<` 也接受，是**对照**不是见证）。
- `[2147483647, 2]` 与 `[2147483647, 1, 1, 2]` 报 `needs 4294967294 elements, above the
  2147483647 limit`：部分积**恰好**落在上限后还得继续乘。见证在这两条。
- `[2147483647, 2, 0]` 仍是 `0`：0 轴继续优先于越限。

负向见证是定向破坏：把第 69 行改成 `n < numel_limit`，新用例红
（`"" != "InvalidArgument: shape [2147483647, 2] needs 4294967294 …"`，rc=2），
还原后 `SHA256` 与破坏前一致。同一 seed 复跑变异，`killed 8 / survived 0 / MS 1.0`。

`docs/limits.md` 的「元素数的上限」行补上这条边界与它此前无断言的事实。
来源是变异测试（`变异.py`，`MS` 门槛 0.6）：覆盖率看不见这件事，断言才看得见。

## [0.1.365] - 2026-12-26

**上一版记下的那个洞：`check_errors` 的反向核对只认「以 `raise` 开头的新增行」，于是改消息字面量等于没改。**

0.1.364 改 `narrow` 的消息时，`check_errors.mjs` 报的是 `reverse.checked = 0`——
改的是 `raise` 下一行的字符串，`raise` 行本身是上下文行。门是绿的，但它一条都没看。
`docs/errors.md` 的 `narrow [` 行当时是手工补的。**这不是文档问题，是判据选错了对象：
对象是「一条 `raise` 语句携带的消息」，不是「一行开始于 `raise`」。**

### 三处改动，缺一条这个洞就还在

1. **按语句收集**：语句从任意上下文行或新增行里的 `raise` 开始，按括号平衡收集到闭合；
   语句里有**任一**新增行即进入核对。删除行既不开语句、也不参与平衡——已删的代码不该决定现状。
2. **括号平衡要先剥字符串**：消息里本来就常带括号（`narrow [{start}, {end}) out of range …`
   的 `)`），不剥就会把多行语句提前截断，后半句整段丢失、锚点落空。
3. **diff 取 `--unified=3`**：`--unified=0` 没有上下文行，而语句头通常正是上下文行——
   不带上上下文，第 1 条永远等不到 `raise` 出现。**前两条都对、只漏这一条，`checked` 仍是 0**（本轮实测）。

### 证据

- 自检新增三条探针：语句头是上下文行、消息行是新增行 → **必须被抓到**（此前漏）；
  语句头是上下文行、消息行被删 → **不该进核对**；消息带 `)` 且跨行 → 后半句的锚点**必须在**。
- 负向验证打真文件：`node scripts/check_errors.mjs --since=v0.1.363` 报 `checked: 1`、ok；
  把 `docs/errors.md` 里 `narrow [` 那行删掉即红，并点名
  `「) out of range for size」（登记行要同时含锚点和源文件「ir/shape_infer.mbt」）`；`git checkout` 还原即绿。
- `check_local_mirror` ok、`check_release_ready --verify-gates` ok（`mixingChecked: true`）、本地门禁 37/37。
- 测试基线不变（1365/1365）——这一版改的是门禁自身，没有新增 `test`。

## [0.1.364] - 2026-12-26

**这一次不是「两条路两个结论」，是两条路抄了同一句错：`narrow` 的上界在 `Int32` 里回绕后，两边一起放行。**

```
narrow(zeros([3]), dim=0, start = 2^31 - 1, length = 1)
  start + length = 2^31 -> 回绕成 -2^31
  -2^31 > 3 为假        -> 判据通过
  out_shape[0] = 1      -> n = 1 -> 读 xdata[0 + (2^31 - 1) * 1]
  越界读是 panic，不是 TorchError：调用方的 try 救不了
```

`ops/index.mbt` 与 `ir/shape_infer.mbt` 写的是同一句 `start + length > dim_size`，
所以 S207 / S208 那种「两侧说法不同」的检测手法在这里无用——**两侧说法一致，且一致地错**。
判据本身错了，跨路比对就只能确认错误被复现，不能发现错误。

### 修复

两侧都把上界算在 `Int64` 里：`end = start.to_int64() + length.to_int64()`，越界即拒。
消息的形态不变（`narrow [{start}, {end}) out of range for size {dim}`），
但 `{end}` 现在是真值：`2147483648` 而不是回绕出的负数——**报错里能直接看出「你给了一个装不进 Int32 的窗口」**。

### 证据

- 新用例 `ir/narrow_range_overflow_sprint209_wbtest.mbt`：溢出例断言推断侧的具体文案，再断言执行侧
  说出同一句；另一条合法对照（`[3]` 上取 `[1, 2)` → 形状 `[2]`，两条路都通过）。
- 新用例 `ops/ops_index_wbtest.mbt` 的 `narrow rejects a window whose end overflows Int32`：
  直接调 `narrow`（不经 IR），证明执行侧不再靠 panic 兜底。
- 修前（RED）：`Total tests: 205, passed: 204, failed: 1` —— 推断侧 `<accepted>`。
- 修后：`ir` 205/205、`ops` 258/258，全仓 **1365/1365**（较上版 +3），
  `moon check --deny-warn` 四目标全绿，`.mbti` 无变化。
- `docs/errors.md` 新增 `narrow [` 行（含「两侧一起放行」这句，以及上界为何要在 `Int64` 里算）。

### 记一笔：这一轮的反向核对是「空过」的

`check_errors.mjs` 报告 `reverse.checked = 0`：消息字面量改了，但承载它的 `raise` 行没动
（改的是下一行的字符串），而反向核对只扫**新增的 `raise` 行**。所以这条消息的改动没有被要求登记，
`docs/errors.md` 的 `narrow [` 行是本轮手工补的。**这不是文档问题，是那道门有一个洞**——下一轮处理。

## [0.1.363] - 2026-12-26

**`pad` 的同一道上限，只有执行侧在判——推断侧不只是放过，它算出了一个负数轴长。**

S207 修完 `conv2d`，同族的下一处来得更快：0.1.312（S156）给 `ops/pad.mbt` 加了
`numel_cap` 上限，`pad(zeros([1,1,1]), [2147483647, 0])` 在 `Int32` 里回绕成 `-2^31`，
负长度把进程以 `PanicError` 打死——那一版的修法是「加法先抬到 `Int64`，逐轴判一次上限」，
**只改了执行侧**。形状推断的 `Pad` 分支仍是 `out[axis] + left + right`：

```
pad([1, 1, 1], 最后一轴 pad [2^31 - 1, 0])
  infer_shapes -> 接受，返回 [1, 1, -2147483648]
  execute      -> 拒：pad result needs 2147483648 elements on axis 2, above the 2147483647 limit
```

比 `conv2d` 那一处更隐蔽：`conv2d` 是「接受后执行才拒」，这里是「接受**且给出一个负的形状**」——
装载校验通过、`Graph::verify` 拿一个负轴长去和声明比对，`numel` 跟着为负，
随后的 `ShapeMismatch` 说一句与真实原因无关的话。**负数尺寸从来不是「形状」，它是回绕的痕迹。**

### 修复

`ir/shape_infer.mbt` 的 `Pad` 分支复制执行侧那段 `Int64` 算术与同一句文案
（`pad result needs {N} elements on axis {k}, above the {cap} limit`）。

多轴乘积越限仍由执行侧的 `tracked_output` 那道 `@core.numel` 拒绝——这一点与 `ops/pad.mbt`
的注释保持同一口径：这里只挡「单个轴自己就装不下」。

### 证据

新用例 `ir/pad_cap_infer_parity_sprint208_wbtest.mbt` 仍走「先取执行侧那句话、再要求推断侧
说出同一句」：溢出例、负数 pad、轴数超过秩三例，外加合法的对照（`[1,1,3]` pad 后 `[1,1,6]`，
两条路都通过）。

- 修前（RED）：`Total tests: 203, passed: 201, failed: 2` —— 溢出例推断侧 `<accepted>`；
  另一条是我自己把「两个 pad 对」当成了超秩（秩 3 上两对是合法的，改成四对才是超秩）。
- 修后：`ir` 203/203，全仓 **1362/1362**（较上版 +3），`moon check --deny-warn` 四目标全绿，`.mbti` 无变化。
- `docs/errors.md` 的 `pad result needs` 行补上 `ir/shape_infer.mbt` 与「推断侧晚修一版时的表现」。

## [0.1.362] - 2026-12-26

**`conv2d` 的同一个参数，装载校验与执行两条路给出两个结论——其中一个是「接受」。**

上一版把判据收成一份之后，同一族的下一处露出来的方式更直接：0.1.317（S161）把负 padding 的
判据挪到参数那一行、0.1.312（S156）把输出尺寸算术抬到 `Int64` 并加 `numel_cap` 上限，
**两处都只改了执行侧** `ops/conv.mbt`。形状推断那边还是老写法：

```
conv2d padding = -1（4x4 输入、1x1 kernel）
  infer_shapes -> 接受（oh = 4 - 2 - 1 + 1 = 2），图装载成功
  execute      -> 拒：conv2d padding must not be negative
```

`padding = 2^30` 更坏一层：推断侧的 `x[2] + 2 * padding` 在 `Int32` 里回绕成负数，
于是报 `conv2d window larger than padded input` —— **真实原因是输出元素数装不下**，
用户会去改 kernel，而 kernel 是对的。

### 修复

`ir/shape_infer.mbt` 的 `Conv2d` 分支改成与 `ops/conv.mbt` 逐字同义的一段：

- 补上 `padding < 0` 判据，消息取执行侧原句 `conv2d padding must not be negative`。
- 输出尺寸算术抬到 `Int64`，并复制执行侧那段「逐步乘、越限即停」的写法（`out_h` 单独可达
  `2^33`，直接连乘会在 `Int64` 里回绕成负数，而回绕后的 `> cap` 是假）。
- 四句文案统一到执行侧：`conv2d stride must be positive`（原 `must be at least 1`）、
  `conv2d kernel larger than padded input`（原 `ShapeMismatch: conv2d window larger than padded input`，
  类型一并从 `ShapeMismatch` 改为 `InvalidArgument`）、`conv2d channel mismatch: {a} vs {b}`
  （原 `...: input {a}, weight {b}`）、`conv2d output needs {N} elements, above the {cap} limit`。

三条既有用例按新文案更新（`ir/shape_reject_sprint17_wbtest.mbt`、
`ir/shape_refusals_sprint185_wbtest.mbt`、`ir/shape_wbtest.mbt`）；最后一条原本只捕
`ShapeMismatch`，现在两种类型都捕——它要证的是「被报出来而不是被回绕」，不是某个类型。

### 证据

新用例 `ir/conv2d_infer_parity_sprint207_wbtest.mbt` 走的是上一版那条手法：先取执行侧那句话，
再要求推断侧**说出同一句**；另有一条整数对照（合法 `conv2d` 两侧都通过、形状 `[1, 2, 4, 4]`）。

- 修前实测（RED，三条失败）：`Total tests: 200, passed: 197, failed: 3` ——
  `stride must be at least 1 != ... positive`、`ShapeMismatch window larger != InvalidArgument conv2d
  output needs 2147483652 elements`、以及对照用例里我把输出形状索引写错（`[0]` 是输入而非节点输出）。
- 修后：`ir` 包 200/200，全仓 **1359/1359**（较上版 +3），
  `moon check --deny-warn` 四目标全绿，`.mbti` 无变化。
- `docs/errors.md` 四行同步（新增 `conv2d channel mismatch:` 与 `conv2d kernel larger than padded input`
  两行，`padding` 与 `output needs` 两行补上实现位置与「推断侧晚修一版时的表现」）。

## [0.1.361] - 2026-12-26

**上一版修好了那一处，这一版回答「凭什么知道那是唯一的一处」。**

0.1.360 把整数属性的判据移进 `ir/attr.mbt`，执行与形状推断共用一份。但这件事当时的证据全在
**那一处**：测试绿、CHANGELOG 写了、门禁跑了。没有任何一条能回答「`ir/` 下还有没有第十处
裸 `to_int()`」——而上一版之所以存在，正是因为 0.1.324 修完之后没有人问过这句话。

判据的单一出处不能被上一次修复「声明」，只能被一次扫描确认。

### 第十六道门：`check_attr_int_reads.mjs`（`attr-int-reads-gate@1`）

| 判据 | 内容 |
|---|---|
| R1 裸转换 | `ir/` 的生产代码里出现 `attr(...).to_int()` 或 `attrs[...].to_int()` → 红，逐处点名行号与原文 |
| R2 共享家 | `ir/attr.mbt` 里 `attr` / `int_attr_value` / `attr_int` 少一个 → 红（搬走就等于判据又分成两份） |

**刻意不判「所有 `to_int()`」**：`keepdim`（`attr(...) != 0.0`）与 `topk` 的 `largest`
（`attr(...) > 0.5`）读的是布尔语义，不走整数判据。判宽了会逼人为了过门去改语义，
而门禁一旦要求「改事实才过」，下一轮就会被绕过（定律 4 的老形态）。

自检喂 7 条样本：三个裸读形态（`attr(...)`、`attrs[...]`、`n.attrs[...]`）、合法的 `attr_int`、
`keepdim`、doc 注释里复述旧写法、`largest`——要求**恰好抓 3 条**，且共享家缺函数也报得出。
注释要被剥掉再判，否则上一版刚写的「旧写法 `attr(...).to_int()` 已废弃」会把自己判红。

负向验证按实测记录：把 `ir/shape_infer.mbt:254` 的 `attr_int(attrs, 0, 2.0, "max_pool2d kernel")`
改回 `attr(attrs, 0, 2.0).to_int()` → 门禁红并点名 `ir/shape_infer.mbt:254` 与那段原文；
`git checkout` 还原 → 立刻转绿（`bareCasts: 0`）。

### 接入

三处登记一次齐（S200 那张清单的第四次复用）：`docs/ci.md` 脚本表新增一行、
`.github/workflows/ci.yml` 在 `Roadmap versions` 之后显式跑 `--self-test` + 正式、
`scripts/quality_gate.ps1` 的 gate 数组插在 `check_roadmap_versions` 之后。
`check_release_ready.mjs --verify-gates` 首跑即 `ok:true`，`check_local_mirror.mjs` 的 R1
（镜像清单 ∪ `$skip` == 磁盘门）也一次过。

门禁 35 → **37 步**；测试数不变 **1356**；`moon check --deny-warn` 四目标全绿；`.mbti` 无变化。

## [0.1.360] - 2026-12-26

**同一张手搭的图，`infer_shapes` 与 `execute` 对同一个非整数属性给出两个结论。**

0.1.324 把执行路径上二十余处 `attr(...).to_int()` 收进 `int_attr_value`：先判整数、
再判 `Int32` 范围、最后才转。但**形状推断那一侧没有跟着改**——`ir/shape_infer.mbt` 里
九处属性读取仍是裸 `to_int()`，于是：

```
max_pool2d kernel = 2.5
  infer_shapes  -> 接受，按 k = 2 推出 [1, 1, 2, 2]
  execute       -> 拒：max_pool2d kernel must be an integer, got 2.5
```

一张图能通过装载前的形状校验、到第一次执行时才被拒；而拒绝的理由在装载那一刻本已可见。
更坏的是**拒绝的理由会被截断改写**：`reshape` 目标 `2.5` 在推断侧先截成 `2`，报出来的是
`reshape target [2] has 2 elements, input has 3` —— 把「你给了个小数」说成了「元素数不对」。
用户据此去数元素，怎么数都对不上。

这和 0.1.352 的 `topk` / `row_topk` 是同一族：**同一个判断两套实现**，差别不在结论对不对，
而在「谁先看到它」。

### 修复

- 判据从 `ir/exec.mbt` 挪到新文件 `ir/attr.mbt`（`attr` / `int_attr_value` / `attr_int`），
  成为执行与推断共用的唯一一份。判据只有一份，住在它到达的那一行旁边。
- `ir/shape_infer.mbt` 九处全部改走 `attr_int` / `int_attr_value`：`dim_of` 增加 `what` 参数，
  覆盖 Gather、`DimMean`/`DimSum`、Reshape、Transpose、Conv2d、MaxPool2d、AvgPool2d、
  Permute、Narrow、Stack、Concat、Pad、`TopK`/`TopKIndex`。
- `what` 标签与执行侧**逐字相同**（`mean_dim dim` 与 `sum_dim dim`、`topk k` 与
  `topk index k` 按算子分叉），否则读报错的人要为同一件事学两套词汇。
- `permute` 的判定次序也对齐了：执行侧原本先判「每个轴是不是整数」、推断侧先判「给了几个轴」；
  现在两侧都先数轴、再判整数，同一张坏图报同一句。
- `keepdim`（`attr(...) != 0.0`）与 `topk` 的 `largest`（`attr(...) > 0.5`）**刻意不动**：
  它们是布尔语义，不是整数属性。
- `docs/errors.md` 的 `must be an integer, got \{v}` 行，实现位置从 `ir/exec.mbt` 改为 `ir/attr.mbt`。

### 证据

新用例 `ir/shape_infer_attr_int_sprint205_wbtest.mbt` 不写死两份期望，而是断言
**两侧给出同一句话**——判据是一致本身，不是某一句文案；另有一条整数对照，
否则只证明了「什么都会被拒」。

- 修前实测：`moon test --target native ir` → `Total tests: 197, passed: 194, failed: 3`。
- 修后：`ir` 包 197/197，全仓 `1356/1356`（较上版 +3），
  `moon check --deny-warn` 四目标（wasm / wasm-gc / js / native）全绿，`.mbti` 无变化。

## [0.1.359] - 2026-12-26

**两段设计过程一共 145 个版本没有出处，而仓库里没有任何一道门看得到这件事。**

`docs/roadmap.md` 的开头写着「本文是申报范围之外的开发排期」，规则里还明确写着
「一个 Sprint 一个版号」「两条执行线各自 append 自己的 section」。实际发生的是：
S70 之后每一轮都只写了 `CHANGELOG.md`，roadmap 停在 **0.1.299**；再往前看，
**0.1.52–0.1.147（96 个版本，S 编号之前）从来没写进去过**。两段相加 145 版，
其中 73 个版本在 roadmap 里连一次出现都没有。

这件事为什么能藏这么久：`docs/limits.md` 有 `limits-gate@2`、`docs/errors.md` 有
`errors-gate@2`，而 `docs/roadmap.md` 一行校验都没有。它是唯一一份**只靠人记得去写**
的账本，于是它停在了最后一轮有人记得的那个版本。

### 补全

- `## Phase 0.5：S 编号之前（0.1.52–0.1.147）`：96 行表，每版一句「这一版想解决什么」，
  取自同号 `CHANGELOG` 段落，不补推断、不改写结论。
- `## Phase 7`–`## Phase 10`：0.1.310–0.1.358 全部 49 版，按族分组（形状算术的 `Int32` 回绕、
  判据的单一出处与门禁契约、体检扫描器、`to_int` 的饱和与截断、判据归错责、半条判据与整数性、
  不可达分支的三类处置、随机性独立性与账本）。
- `## 附录 A：版本索引（0.1.149–0.1.307 的 73 个版本）`：Phase 1–6 是按 Sprint 写的，
  这 73 版在其中只被「一节覆盖多版」地带着提过；附录补的是按版本号检索的那条路径。
- 顶部「版本：0.1.299」改成 0.1.359（**这个数字本身就是腐化的证据**：它比代码旧了 59 个版本）。

### 第十四、十五道门：`check_roadmap_versions.mjs`（`roadmap-versions-gate@1`）

规则写在文档里对下一轮没有约束力，所以补完立刻上锁：

| 判据 | 内容 |
|---|---|
| V1 缺版本 | `CHANGELOG.md` 有 `## [x.y.z]` 块，而 `docs/roadmap.md` 里没有 `0.1.N` → 红，逐版点名 |
| V2 头部过期 | roadmap 顶部「版本：x.y.z」不等于最新 CHANGELOG 块 → 红（本次的真实腐化方式） |

刻意不做的两件事：不要求每版单独一节（Sprint 一节覆盖多版是既成体例），
不核 roadmap 里出现的版本号都有 CHANGELOG 块（`0.1.999` 这类示例值合法）。

自检验三条：缺版本抓得到、`0.1.40` 不被 `0.1.400` 满足、头部过期报得出来。
负向验证按实测记录：把 `| 0.1.54 |` 改成 `| 0.1.954 |` → 红并点名 `0.1.54`；
把顶部改回 `0.1.299` → 红并写出两个数字。改回来即刻转绿。

`0.1.1–0.1.51` 没有 CHANGELOG 块（0.1.52 才开始记录），所以不在核对范围内，roadmap 里
也写明「这一段的历史只剩 `git log`，本文不替它编叙事」。

- `quality_gate.ps1` 33 → **35 步**；测试数不变 **1353**；`.mbti` 无变化。
- 接入按 S200 写下的「新增一道门要改三处」清单走：脚本表、`ci.yml` 的 `--self-test` 步、
  自检 JSON 的 `mixingProbes`——三条一次齐，`check_release_ready --verify-gates` 首次即 `ok:true`。

## [0.1.358] - 2026-12-26

**`NaN` 在一个排序里不算大也不算小，于是它谁都打不过、谁也打不过它。**

`topk` 的插入排序写的是三段裸比较（`largest ? prev > v : prev < v`、`prev == v`）。
`NaN` 对这三段全答「假」：它不会被判成「该留在原地」，于是往左滑到最前面；接着下一个有限值
也不大于/等于它，又把它往右挤。实测结果不是任何可以描述的次序：

| 输入 | indices | values |
|---|---|---|
| `[1, NaN, 2]` | `[2, 1, 0]` | `[2, NaN, 1]` |
| `[NaN, 1, 2]` | `[2, 1, 0]` | `[2, NaN, 1]` |

而 `docs/limits.md` 当时把这件事写成「含 NaN 的行按类索引顺序退化排列」——**没有任何输入会产生
索引顺序**。一行文档在描述一个不存在的保证，比没有这一行更糟：读者会据此认为 `indices` 至少还是
`0..k-1`。

`row_topk`（`train/topk.mbt`）是另一套实现，坏法也不同：只写 `best < 0 || v > best_v`，
于是 NaN 落在**第 0 列**时靠「不可被超越」赢下整行（`v > NaN` 永假），落在其它列时被当成最小跳过。
同一个坏分数，由它落在哪一列决定结论。

两处现在统一成 `max` / `argmax` 的口径：**`NaN` 是最大值**。`largest` 为真排最前、为假排最后，
多个 `NaN` 之间保留低索引在前（`NaN == NaN` 是假，这一条必须显式写，否则它们互相挤）。
顺带把 `topk(x, 1).values` 变成了可用的 NaN 检测；`row_topk` 与它一致。

用例 `ops/topk_nan_order_sprint202_wbtest.mbt`（4 条）、`train/topk_nan_row_sprint202_wbtest.mbt`（3 条）。
先验过能失败：把 `largest` 分支里的 `v != v → false` 翻成 `true`，ops 五处红；把
`best_v == best_v` 换成 `false`，train 两处红。`docs/limits.md` 那一行按实测重写。

1346 → 1353。

## [0.1.357] - 2026-12-26

**一个测试在仓库里躺了十三个版本，它从来没有通过或失败过——因为它没有断言。**

`train/probe_s188_control_wbtest.mbt` 是 S188 的一次对照实验：构造 `Linear(2, 1, seed=188)`，
用 SGD 跑两个 epoch，把 before / after / grad0 打出来。写它的目的是**看数**，看完数手抄进
正式用例，探针就留在原地了。十三个版本里它每次都「通过」，因为它没有任何能让它失败的东西。

这类条目的代价不是运行时间，是**它把测试总数抬高 1 而不提供任何证据**：`1347/1347` 里有 1 条
是假的，而「1347」这个数字此前被用来当「覆盖在长」的证据。

删掉它是零成本的；真正的问题是**它凭什么能留那么久**。所以本轮新增
`scripts/check_probe_tests.mjs`（`probe-tests-gate@1`）：

- 判据是「**打印了、且一个断言都没有**」。只判「没有断言」不行——实测会误伤 14 处正当写法：
  `check_grad` 一类把断言藏在辅助函数里、`fail("…")` 挂在 `if !cond` 上、以及「构造不 raise
  即通过」的冒烟用例。它们都不打印，所以「打印 + 无断言」正好把它们全放过，只抓住探针。
- 解析要跳字符串与注释：`nan_best_wbtest` 里有一条消息写的是 `"…pooled to \{y.data[0]}"`，
  按裸 `}` 数括号会把块提前截断。
- 自检喂 5 条样本（探针 / 断言后打印 / 调 `check_grad` / `fail(` / `inspect`），要求恰好抓 1 条。

接入走的是 S200 新写进 `docs/ci.md` 的那张「新增一道门要改三处」清单——脚本表、`ci.yml` 的
`--self-test` 步、自检 JSON 的 `mixingProbes`。**这次三处一次齐**，元门禁直接 ok（S200 那次是三条全中）。

1347 → 1346（删的是那条假用例，不是丢覆盖），门禁 31 → 33 步。

## [0.1.356] - 2026-12-26

**S199 修了两个常数，还有两个在等着。**

同一行写法在四个地方各写了一遍：

```moonbit
let base = if seed < 0 { 211 } else { seed }   // MultiheadAttention
let base = if seed < 0 { 307 } else { seed }   // TransformerBlock
let base = if seed < 0 { 401 } else { seed }   // GRUCell
let base = if seed < 0 { 407 } else { seed }   // LSTMCell
```

S199 修了前两个，本轮把后两个也换掉：`LSTMCell` 与 `GRUCell` 的两个子层（`x_proj` / `h_proj`）
现在由 `sub_layer_anchor` + `sub_layer_seed` 派生。修前实测：两个默认 `LSTMCell::new(2, 3)`
的 `x_proj.weight` 逐位相同；`seed = 407` 与不传 seed 得到同一个单元。

**这一轮真正的产出是把「扫一族」变成门禁。** 同一个错误在四个文件里出现四次，靠人记住
「还有别的地方」是不成立的——S199 的复盘里已经写了这一族，下一轮还是靠 grep 才找到剩下两个。
所以新增 `scripts/check_seed_defaults.mjs`（`seed-defaults-gate@1`）：

- 扫 9 个源码目录的 395 个 `.mbt`，抓 `if seed < 0 { <整数字面量> }`，单行与跨行两种形态都认，
  注释行不算。
- 自检喂四条样本（单行 `211`、跨行 `401`、一条注释掉的 `307`、一条反向的 `seed >= 0`），
  要求**恰好**抓到两条。
- 接入 `quality_gate.ps1` 与 CI。第一次接入时被仓库自己的三条元门禁拦下——新门必须登记进
  `docs/ci.md` 的脚本表、必须在 `ci.yml` 里显式跑 `--self-test`、`--self-test` 的 JSON 必须声明
  `mixingProbes`。**这三条拦得好**：它们正是「新门有没有长在体系里」的检查，只是以前没有新门，
  所以从没触发过。

`nn/seed_recurrent_sprint200_wbtest.mbt`（2 条 / 14 组断言）：两个默认循环单元不同、`seed = 401`
/ `407` 不再等于默认、`x_proj` 与 `h_proj` 互不相同、显式种子复现、顶端 `seed = Int32::max`
仍两两不同。先验过能失败：`LSTMCell` 换回 407，第一条红（`true is not false`）。

1345 → 1347，门禁 29 → 31 步。

## [0.1.355] - 2026-12-26

**两个默认的注意力层，是同一个层复制两遍。**

`MultiheadAttention::new` 的种子是这么写的：

```moonbit
let base = if seed < 0 { 211 } else { seed }
```

`TransformerBlock` 用的是同一个形状、另一个常数：`307`。三个后果：

1. **默认不复现变成了默认固定。** `-1` 本该表示「每次构造给一条新流」（`Linear` / `Conv2d` /
   `Dropout` 都是这个约定），这里却被一个固定常数顶替，于是 `MultiheadAttention::new(4, 2)`
   两次构造的 `q_proj.weight` **逐位相同**（实测 `q_default_same = true`）。堆两层注意力等于
   把同一层抄两遍——与 S193「两层 Dropout 遮同一批位置」是同一类退化，只是这次的坏处不是
   遮罩重复，而是初始化完全相关。
2. **`seed = 211` 是默认值的隐藏别名。** 没人知道这件事，文档里也没有——它只在源码里。
3. **`base + 2 / + 4 / + 6` 还在 `Int32` 里加。** `seed = 2147483646` 时三个偏移全部回绕成
   负数，`k_proj`、`v_proj`、`out_proj` 掉进同一条无种子固定流，于是**互相逐位相同**
   （S198 修的是同一个毛病的另一处）。

修法收进 `nn/seed.mbt` 的两个函数，两个复合层共用：

- `sub_layer_anchor(seed)`：显式 seed 直接作锚点；默认（负数）取 `1 + fresh_id() * 13`，
  每个实例一条不同的正起点。**不能用负数派生**——`chacha8()` 对任何负 seed 都是同一条固定流，
  这正是一开始要用常数 211 绕开的原因。
- `sub_layer_seed(anchor, offset)`：在 `Int64` 里加、再对 `2^31 - 1` 取模，结果永远落在
  `[0, 2147483646]`，既不回绕也不会落进哨兵。代价是 `seed = 0` 与 `seed = 2147483647`
  的子层会撞（差正好一个模数），可以接受：显式种子本来就没有全局唯一的承诺。

`nn/seed_compound_sprint199_wbtest.mbt`（3 条 / 13 组断言）：两个默认注意力不同、`seed=211`
不再等于默认、四个子层互不相同、显式种子仍复现；顶端 `seed = 2147483646` 时四个子层两两不同；
`TransformerBlock` 同样两两不同且显式种子复现。先验过能失败：把锚点换回常数 211，
第一条红（`true is not false`）；把 `sub_layer_seed` 换回 `Int32` 加法，第二条红。

1342 → 1345。

## [0.1.354] - 2026-12-26

**`seed = Int32::max` 时，权重跟着种子走，偏置不跟。**

`Linear::new` 与 `Conv2d::new` 给偏置派生种子用的是 `if seed < 0 { -1 } else { seed + 1 }`。
`seed + 1` 在 `Int32` 上会回绕：`seed = 2147483647` 得到 `-2147483648`，是负数，
于是偏置**落进了「不复现」那个哨兵**，从无种子的固定流里取值。

修前实测（`Linear(2, 2)`）：

| | 与默认 `Linear(2, 2)` 逐位相同？ |
|---|---|
| `seed = Int32::max` 的 weight | 否（跟着种子，正确） |
| `seed = Int32::max` 的 bias | **是**（与任何未指定种子的 Linear 完全相同） |

于是同一个模型里，一半参数可复现、另一半是固定流——比整层都不复现更难发现：把两次
`seed=Int32::max` 的输出对上，权重一致，看起来就「复现了」。这是 S192（`seed_bytes`
折叠）、S193（Dropout 两层同遮罩）之后同一族的第三个变体：**派生算术在边界换了一种含义**。

修法：新增 `nn/seed.mbt` 的 `bias_seed_of`，派生在 `Int64` 里做（与 0.1.335 的 `conv2d`
padding 用 `Int64` 是同一理由——调用方随手填的参数不该有能力回绕），溢出时落到 `0`。
`0` 只能由 `seed = -1` 撞上，而 `-1` 不走这条分支，所以不产生新的别名。`Linear` 与
`Conv2d` 都改用它。

`nn/seed_derive_sprint198_wbtest.mbt`（2 条 / 10 组断言）：`bias_seed_of` 的四个端点
（哨兵、常规、顶端两个）与「非负输入必得非负输出」；层次上钉住 `Linear` / `Conv2d` 的
bias 不再等于未播种流、相邻种子不与顶端撞车、同种子两次构造逐位重放（复现性没被修掉）。
先验过能失败：把 `bias_seed_of` 换回 `seed + 1`，两条测试都红，报 `-2147483648 != 0`
与 `true is not false`。

1340 → 1342。

## [0.1.353] - 2026-12-26

**又两条「不可达」写成了「还在」，于是把「已消除」这个标记本身做成有约束的。**

本轮把第 111、112 行核完，两条都和 S185 有关：

- **图节点越界守卫**：原文「该分支不可达」——读起来像分支还在。实际 0.1.345（S185）已把
  `Graph::infer_shapes` 里「读到尚未定义的值」那一道删了，只留一段注释（`ir/shape_infer.mbt:482`）。
  `Graph::add_node` 在追加时就拒同一个引用，而 `Graph` 只能经 `add_node` 长出来。
- **池化窗口**：原文「`oh<1` 后的守卫因此不可达」。同样在 0.1.345 删了。这里还有一层容易看漏：
  `ops` 侧的同一条算术是 0.1.335（S182）删的，形状推断侧是 0.1.345 —— **同一个判断在两个包里
  各删一次，相隔十个版本**。

于是给这一列加了一条约束（`limits-gate@2`）：**标了「（已消除）」的行必须写清是哪个版本删的**
（匹配 `0.1.\d{3}`），否则门禁失败。理由是「已消除」是一个承诺——它说这条边界曾经存在、现在
不在源码里了；没有版本号，这个标记只是「我听说了」，下一个人既无法核对，也不知道去哪个 release
里找。上线前量过：现有的 10 条已消除全部带版本号，所以这条规则没有迁移成本，拦的是下一次
「顺手标个已消除」。自证里带一组三条的样本（一条带版本、一条不带、一条不是已消除），
实测删掉版本号后 rc=1 并指出是「图节点越界守卫」那行。

这也补上 S195/S196 两次复盘里同一个缺口：`check_limits.mjs` 只保证**引用的文件还在**，
保证不了**被引用的分支还在**。现在「分支曾经在、什么时候不在」至少有一处可机读的记录。

1340/1340，无行为变更。

## [0.1.352] - 2026-12-26

**同一张表上又找到三条腐化，另有一条错误消息叫 `"unreachable"`。**

S195 修了 `docs/limits.md` 的两处脱节，顺手定下「每轮人工核 3 条」。这一轮照这个规则核了
第 52–62 行，命中三条：

- **`avg_pool2d` / `max_pool2d` 的输出尺寸下界**：登记写「保留为除法前的自证」，而这道守卫
  在 0.1.335（S182）就删了，`ops/pool.mbt` 现在只有注释。改成「已消除」。
- **`conv2d` 的输出尺寸下界**：同上，S182 删的是带 `Int64` 的那一道。这两条此前被写成
  「`conv2d` / `max_pool2d` 的输出尺寸下界」一行，把两处不同的算术压成一句，本轮拆开写清。
- **初始化器的 `None` 分支**：不可达是对的，但理由错得离谱——原文说「`Init` 只有 uniform /
  normal / zero 三种取值」，实际 `Init` 有 **7 个变体**。真正的原因是：进入该路径前
  `match self` 已吃掉 `Zeros` 与 `Normal`，`uniform_bound` 又返回 `None`（只剩
  `XavierNormal` / `KaimingNormal`），而这两者的 `normal_std` 都是 `Some`。结论一样，
  路径不同；照旧文字去读代码的人会以为 `enum` 里只有三种。

另有一条**面向使用者的文案缺陷**：`ops/elementwise.mbt` 的 `equal_mask` 用
`catch { _ => raise @core.InvalidArgument("unreachable") }` 表达「这一支走不到」。
这一句里有三个空缺——哪个函数、多少元素、原始原因——而且它此前不在 `docs/errors.md` 里，
是历史上「反向只查新增」漏掉的那批之一。改为
`equal_mask could not materialise \{n} output values: \{e.to_str()}`，并登记进错误表。

「走不到」不等于「崩了就没关系」：一支不可达的防御，唯一的产出就是它真被触发时那句话。
写 `"unreachable"` 等于把一个需要读源码才能回答的问题留给拿到它的人。

1340/1340，无行为变更。

## [0.1.351] - 2026-12-26

**登记表开始撒谎：两处「本该存在的分支」在代码里已经不在了。**

`docs/limits.md` 的「已知边界」表是这一整套判据的账本——每一行都在说「这条分支走不到，
理由如下，证据在第三列」。S192 顺手改了两条之后，本轮把整表过了一遍，发现两处腐化：

1. **`broadcast_index_map` 的零 stride 分支**：仍写着「该分支保留为除零防护」，
   而这条分支在 0.1.345（S189）就被删掉了——它和 `@core.reduce_grad_to_shape` 是同一份算术的
   两份拷贝，当时两处一起删，只在前者留了注释，账本没跟着改。改成「已消除」，并写清为什么
   不需要这条分支（`out_strides` 由 `out_shape` 推出，零 stride 蕴含 `numel == 0`）。
2. **`clip_grad_norm_per_param` 的无梯度分支**被登记了两次（S49 与 S67 各记一次，描述角度
   不同）。`optim/sgd.mbt` 里只有一处 `match params[i].grad { … None => () }`，合并为一行，
   两个用例文件都留在证据列。

两处都不是行为问题，是**账本与代码的偏差**：读者照着账本去找一条不存在的分支，比找不到更难。
没有新增自动判据——试过「把账本里的代码片段拿去源码里搜」，89 行里 20 行搜不到，
而其中绝大多数是描述（`NaN > worst`、`Inf - Inf`）而非逐字片段，误报率让门禁变成噪声。
所以这一条**只能人工定期核**，规则记在复盘里。

`check_limits.mjs`（每个引用路径必须存在、103 个）与 `check_errors.mjs`（消息双向）本轮
全部复跑通过，它们覆盖的是「引用是否还在」，覆盖不了「被引用的代码是否还在」。

1340/1340，无行为变更。

## [0.1.350] - 2026-12-26

**`fit(seed=)` 从来不保证权重可复现——只是以前碰巧可以。**

S193 把 `Dropout` 的流拆成每实例一条之后，"同一个 `fit(seed=42)` 跑两次得到同一组权重"
开始失效（实测：两次权重逐位分叉）。这**不是** S193 引入的回归，而是把一个一直存在的边界
暴露出来：`seed` 从头到尾只决定批序（第 `i` 个 epoch 用 `seed + i` 打乱），从不进模型。
S193 之前之所以看起来可复现，是因为**所有** `Dropout` 共享同一条固定流——两次运行一致，
是天花板的另一面（层与层也一致）。碰撞消失，碰巧也就消失了。

这一版没有改行为，改的是**说清楚**：

- `train/fit.mbt` 的 `fit` 文档写明 `seed` 的管辖范围（批序），以及要重放模型必须同时给
  随机层带种子（`Dropout::new(p, seed=…)`，与 `Linear::new` 同约定）。
- `docs/usage.md` 的训练示例后加了同一段，并给出两半的用例名。
- `docs/limits.md` 的「训练语义」表新增一行，含"为什么不在 `Module` trait 上加 `reseed`"
  的理由：重置某层的随机流不是模型的属性，加进去会给所有外部 impl 增加一个语义可疑的方法。
- `train/dropout_repro_sprint194_wbtest.mbt`（2 条 / 2 组断言）把两半都钉住：
  **无种子 dropout → 两次分叉**（`assert_false`，边界本身成为用例），
  **带种子 dropout → 两次权重逐位相同**（`assert_true`，承诺可达）。

1338 → 1340。

## [0.1.349] - 2026-12-26

**两层 dropout 丢的是同一批位置：正则化退化成"一层，跑两遍"。**

`Dropout` 把随机流存成字段而不是每次前向新建，注释也写明了理由（"每次新建会让每次前向
拿到同一个 mask——一个永远不会动的 dropout"）。但 `Dropout::new` 用的是
`@random.Rand::chacha8()`，不带种子，而 `chacha8()` 让每个实例都从同一个起点出发：**per
forward 独立**做到了，**per layer 独立**没做。于是同一模型里两个 `Dropout(0.5)` 层的遮罩
逐位相同（64 个单元丢弃同一批 32 个），dropout 的全部意义——独立噪声——在层间消失了。

`docs/usage.md` 当时写的是"每层持有一个随机流"，文档说的是设计意图，代码没做到。

修法与 `Linear::new` 统一：`Dropout::new(p, seed~ : Int32 = -1)`。`seed >= 0` 复现同一串
mask（重建模型能对上），默认 `-1` 用全局计数器派生一条新流（层与层独立）。派生键取
`-1 - fresh_id()`，落在负半轴，因此永远不会与调用方显式传的 `seed >= 0` 撞同一条流。

为此 `@tensor.seed_bytes` 提升为 `pub`：32 字节密钥是 `chacha8` 的性质，不是 tensor 包的
私有细节，`nn` 构造有状态层的流时需要用同一个形状（S192 刚修过它折叠 `Int32` 高位的问题，
这里的派生键用的就是修好后的单射版本）。

测试 `nn/dropout_stream_sprint193_wbtest.mbt`（5 条 / 11 组断言）：两层不共遮罩、十层两两
不同、显式 seed 复现且不同 seed 分离、单层两次前向仍推进、`p=0` 恒等与 `NaN` 仍被拒。
**注意**：默认构造的 `Dropout` 遮罩序列与旧版不同（旧版是所有实例共享一条流）。1333 → 1338。

## [0.1.348] - 2026-12-26

**被当成"刻意取舍"钉在测试里的东西，其实只是实现的副作用。**

`@tensor.rand` / `randn` 的 `seed` 是先折进 `seed % 100000000` 再写成 32 字节 ChaCha8
密钥的。`tensor/seed_alias_wbtest.mbt` 把这个折叠当作"固定宽度种子字符串的有意取舍"钉住，
断言 `seed=1` 与 `seed=100000001` 画出逐位相同的 16 个数。本轮核对折叠到底换来了什么：
**什么也没有**——补点（`prefix` 12 字符 + 十进制数字 + `.` 补到 32）本身就是定长，折叠唯一
的可观察后果是丢掉 `Int32` 的高位，也就是让相差一亿的两个种子共享同一个流。一个静默忽略
高位参数的 `seed` 比没有 `seed` 更糟：它看上去可控、实际不可控。

修法是删掉折叠，写整个 `Int32`。整数到十进制字符串是单射，`prefix(12) + 至多 11 字符
（`-2147483648`）= 23 ≤ 32`，定长仍然成立；`pad` 因此从 `mut` 变回 `let`，那条"长度上限
变化时的自证"`if pad < 0 { pad = 0 }`（`docs/limits.md` 里登记为不可达）连同 `mut` 一起删除——
`for 0..<pad` 对负上界本来就迭代零次，夹取从未改变过任何结果。

测试从"钉住碰撞"改写成"钉住折叠本该买到的性质"：一亿相隔的种子必须不同（`1/100000001`、
`0/100000000` 两对）、`Int32` 上界仍可复现、窗内种子照旧分离。负种子是另一条契约——
它不是熵，是固定的 `chacha8` 流——原样保留。**注意**：非负种子的随机流整体改变，
依赖旧 `seed` 值的产物需要重新生成（仓内没有 golden 依赖具体数值，全套测试逐位通过）。

同时把 `docs/limits.md` 里两条已被后续版本消除的登记改为"已消除"：`assert_ops_check` 的
行失败分支（0.1.347 拆出 `assert_op_checks(rows)` 后可注入坏行）与混淆矩阵的预测类守卫
（0.1.343 首批定宽后它是判据的下游）。1332 → 1333。

## [0.1.347] - 2026-12-26

**校验器的失败路径从来没有被产生过一次。**

`gradcheck/ops_check.mbt` 的 `assert_ops_check()` 唯一职责是"跑一遍检查，哪一行不过就报出
是哪一行、差多少"。覆盖率清单显示它报错的那两条分支都是零覆盖：

```moonbit
let detail = if row.note() == "" {
  "max_abs=\{…}, max_rel=\{…}"   // <-- UNCOVERED
} else {
  row.note()                      // <-- UNCOVERED
}
```

不是没测试——是**结构上不可达**：`assert_ops_check()` 只能配合 `ops_check()` 使用，而
`ops_check()` 现在全过。于是「失败时说什么」这段代码从未执行过，而它恰恰是这东西存在的
理由：检查全过的时候，断言器是一句 `ok` 就够的。

**二、入口被拆开，失败路径才可测。**

新增 `pub fn assert_op_checks(rows : Array[OpCheck]) -> Int32`，`assert_ops_check()` 变成
`assert_op_checks(ops_check())`。两件事同时解决：

- 失败行可以注入，两条 `detail` 分支各有用例；
- 调用方可以断言表的一个子集（`rows.filter(...)`），不必等到全部 op 齐备。

**三、这一版钉住的四件事。**

| 断言 | 证明什么 |
| --- | --- |
| 无数值的坏行 → `max_abs=0.25, max_rel=0.125` | 分支一真的被走到，且两个数按 report 取值 |
| 带 note 的坏行 → note 原样 | 分支二优先于 `max_abs`，因为 note 意味着该 op 直接 raise，report 里是占位 0 |
| 好行在前、坏行在后 → 仍报坏行 | 循环不早退 |
| 空表 → 通过且返回 0 | 没检查不等于通过，但也不该报错 |

`docs/errors.md` 补登 `gradcheck failed for \{name}: \{detail}` —— 这条消息此前从未被登记，
因为它此前从未被产生。

`1328 → 1332`（+4 条测试，8 组断言）。

## [0.1.346] - 2026-12-26

**同一族判据的第三份，又是最后一份。**

`batch_size <= 0` / `micro_batch <= 0` / `micro_batch > batch_size` 这三条判据在本仓出现三次：

| 位置 | 谁测的 |
| --- | --- |
| `train_epoch_accum`（`accum.mbt`） | S169 首测 |
| `train_epoch_mse_accum`（`accum.mbt`） | S182 补测 |
| `fit_validated_accum`（`accum_validated.mbt`） | **本版补测** |

S45 测过 `fit_validated_accum` 的另外五条（平坦输入、`every <= 1`、负 epochs、目标数与行数
不符、切分后没有训练行），恰好跳过这三条——因为它们是「和上面那个函数的同一件事」。
**「显然一样」正是前两份长期零覆盖的原因**，第三份也一样。

**顺带钉住判据顺序。** `batch_size` 单独判、并且判在最前（`accum.mbt` 有长注释说明为什么），
所以 `batch_size=0, micro_batch=0` 必须归咎于 batch 而不是 micro_batch——两者都错时，报的是
先判的那条。这条顺序在此前没有测试，改动两段顺序不会被任何用例发现。

`1325 → 1328`（+3 条测试，7 组断言，含 `micro_batch == batch_size` 这个 `>` 留下的边界）。

## [0.1.345] - 2026-12-26

**S185 定的规矩执行了，但搜法不对，所以漏了第三份。**

S181 在 `ops/util.mbt` 的 `broadcast_index_map` 里发现一段走不到的代码：

```moonbit
let coord = if out_strides[od] == 0 { 0 } else { flat / out_strides[od] % out_shape[od] }
```

当时的处置是**留一条注释说明它走不到**。S189 在 `core/shape.mbt` 的
`reduce_grad_to_shape` 里找到同一个分支——同一算术、同一注释、同一个 `contiguous_strides`
来源，只有循环变量叫 `out_dim` 而不是 `od`：

```moonbit
let coord = if out_strides[out_dim] == 0 { 0 } else { flat / out_strides[out_dim] % out_shape[out_dim] }
```

S185 的规矩是「删一处守卫后用同一算术、同一消息、借用注释全仓 grep 一遍」。这条规矩**执行了**
——但搜的是 S181 写下的那句话和那个标识符，而拷贝把标识符改了。**规矩对，搜法错。**

**为什么它走不到（算术）。** `out_strides = contiguous_strides(out_shape)`，右起累乘：
`stride[i]` 是 `shape[i+1..]` 的乘积。它等于 0 当且仅当某个后继维为 0，而那时
`numel(out_shape) == 0`，外层 `while flat < n` 一次都不进。广播本身由下一行
`if target[d] == 1 { 0 } else { coord }` 处理——那才是被拓宽的轴。

两处一并删除，各留注写明上面这段算术。`ops/conv_refusals_sprint181_wbtest.mbt` 的文件头
补了第三次复发的记录，并改写结论：**删守卫之后要搜的是算术，不是行文**——
`contiguous_strides(...)` 喂给一个 `== 0` 判断，这个形状才是线索；包着它的标识符可以自由
改名，而这一对里两个都改了。

行为不变（`1325/1325`，`reduce_grad_to_shape` 的 5 条与 `broadcast_index_map` 的 2 条仍在）。
覆盖率清单少两行，少一份拷贝。

## [0.1.344] - 2026-12-26

**S187 的规则说出口之后，剩下的就是机械核对：`&Trait` 的 `Trait` 必须是 `pub(open)`。**

三个 trait 站在同一个位置，全是 `pub`：

| trait | 谁收它 | 关着的后果 |
| --- | --- | --- |
| `optim.Optimizer` | 每个 `fit` 家族入口 | 写不了 LAMB、Adafactor、任何自定义更新式 |
| `optim.OptimizerState` | 想「把优化器存下来」的代码 | 只有四个内置优化器能走这条接口 |
| `optim.LrSchedule` | `fit(..., schedule=)` | 只能从内置调度器里挑 |

三个一并改 `pub(open)`，并去掉「为什么不是 `pub`」的疑问——注释里写清后果而不是只写结论。

**二、这一版真正的价值是「走通」，不是「打开」。**

解锁一个扩展点却不驱动它，等于换一种方式关门。新增
`train/custom_optimizer_sprint188_wbtest.mbt`：在 `train` 包里定义 `S188Opt`（朴素
`p -= lr * g`）、`S188Plan`（自定学习率规则），交给 `fit` 跑两个 epoch，断言

- `steps == 2`（每个 epoch 一步），
- `lr == 0.4`（`set_learning_rate` 写回的是最后一个 epoch 的 `rate_at(1)`），
- `seen == 4`（两个参数 × 两个 epoch 都拿到了梯度），
- 参数**真的变了**。

四个断言各挡一种「测试假装通过」的情形。第四条是这一版差点漏掉的，见下。

**三、fixture 差点把「没训练」写成「训练了」。**

第一版 fixture 是 `Linear(2, 1)` + 全 0 目标。`steps == 2`、`seen == 4` 都成立，
但参数**分毫未变**。原因不是优化器：`C == 1` 时 softmax 恒为 1，`cross_entropy` 恒 0，
梯度恒 0——换成 `@optim.SGD` 做对照组同样不动（实测 `grad0 == 0`）。

结论留在两处：`docs/limits.md` 记这条数学边界（**不加判据**，单 logit + sigmoid 是合法的
二分类写法，判它等于误伤）；测试里把「参数变化」写成断言，因为步数与梯度计数都能在
零梯度下成立。

`1322 → 1325`（+3 条测试，6 组断言）。

## [0.1.343] - 2026-12-26

**`nn.Module` 是 `pub` 而不是 `pub(open)`，所以「自带模块」这条路一直是关着的。**

写一个测试替身来验证别的东西时撞上：

```
Cannot implement trait '@walkzzz/torch/nn.Module' because it is readonly.
```

`fit`、`evaluate`、`confusion_matrix`、`count_parameters` 全都收 `&Module`，而这个 trait
在包外无法实现——用户想写残差块、自定义 head、带状态的层，只能退回 `Sequential` 拼现有层。
这不是「缺一个便利方法」，是**扩展点被声明成了封闭的**。改为 `pub(open)`。

**二、门一开，`confusion_matrix` 就露了一个静默错位。**

有了能改宽度的模块，测「批次间类别数变化」：

```moonbit
// forward 第一次返回 [2, 2]，第二次返回 [2, 3]
confusion_matrix(model, inputs, targets, batch_size=2)  // 4 个样本
```

修复前：返回 `classes=3, total=4, cell00=4` —— **3×3 矩阵，4 个样本，无报错**。
原因是 `classes = logits.shape[1]` 每批无条件覆盖，矩阵按最后一批的宽度分配，而 `pairs`
里存着前批的 `predicted`。前批的预测被放到一张它不存在时还不存在的网格上。

修复：首批定宽，后续批次不一致即拒——

```
confusion_matrix class count changed between batches: 2 then 3
```

**三、顺手删掉一道因为上面的错误才存在的守卫。**

`confusion_matrix` 里原有 `predicted < 0 || predicted >= classes`（`:194`）。它是覆盖率
清单上长期零覆盖的那一行，原因现在清楚了：`predicted` 来自 `row_argmax(logits)`，
而 `classes` 也来自同一份 `logits`，两者同源，**这道检查在自己的前提下恒假**。它唯一
可能成立的时候，正是上面那个 `classes` 被后批覆盖的 bug。修了 bug，它就变成了 S182 意
义上的「第二道判据」，删掉，原处留注写明算术。

**四、这一版的教训。**

前三轮（S182–S185）都是「同一件事做了两遍」。这一轮是它的反面：**一件事只做了一遍，
但那一遍在错误的位置**——判据之所以能偶尔成立，恰恰因为上游有一个 bug 在给它制造条件。
所以「零覆盖的守卫」有两种健康解释：它多余（S182），或者它依赖的那个错误还没被修。第二种
情况下，修上游会让下游那道自己消失，**不要先去补它的测试**——那会把 bug 的产物当成规格钉住。

`1322/1322`（+2 条测试，4 组断言）。`docs/errors.md` 新增一条。

## [0.1.342] - 2026-12-26

这一版没有改实现。它补的是 S182–S185 那串「同一件事写了两遍」之外的另一类欠账：
**一句话只写了一次、也确实只有一个出口，但没有任何测试阻止它被改坏。**

**一、`einsum` 的六条拒绝，两条零覆盖、四条无人守。**

`moon coverage analyze` 报 `ir/einsum.mbt:213`（对角形式）与 `:243`（`label_in` 的命中分支）
未覆盖。这两条是同一个原因：没有任何测试写过**第二个操作数重复标签**的 spec。

一条 `"ij,jj->i"` 同时到达两处——`b` 里的第二个 `j` 让 `label_in` 命中（`:243`），
`seen >= 0` 又让对角分支成立（`:213`）。再补 `"ii,j->j"` 覆盖第一个操作数重复的情形。

另外四条（尺寸不一致 ×2、输出标签无来源、输出标签重复）也一并钉住，并按实测的**顺序**
断言：尺寸检查先于对角检查，所以 `"ij,jj->i"` 配 `[3,3]` 与 `[4,4]` 报的是尺寸而非对角。

**二、为什么这一版值得单独发。**

`einsum` 的规格是一个小语言（`"ij,jk->ik"`），六条拒绝就是它的语法错误面。用户写错时看到的
是哪一句、顺序如何，全都只由这六行决定，而它们此前只有两条被间接验证过。改坏一条的症状不是
崩，是**把用户的错拼当成合法**——比如把对角判断反过来，`"ij,jj->i"` 会被当成收缩接受，然后
在 kernel 里算出一个形状与语义都不对的张量。

1320/1320（+3 条测试，7 组断言）。覆盖率清单上 `ir/einsum.mbt` 由 2 行降到 0。

## [0.1.341] - 2026-12-26

0.1.338 删掉三处死守卫时，只看了 `ops/`。这一版补上**没去找的那一半**：同样的守卫在
`ir/shape_infer.mbt` 里也有一份，而且是三份里的两份。

**一、抄算术时把守卫一起抄了。**

`shape_infer.mbt` 的 `MaxPool2d` 分支里，`if k > x[2] || k > x[3]` 之后紧跟
`if oh < 1 || ow < 1`，报同一句 `max_pool2d window larger than input`；`AvgPool2d` 同构。
两处都恒假（`k <= x[2]`、`stride >= 1` ⇒ 商非负 ⇒ `oh >= 1`）。

线索在源码里：`MaxPool2d` 那段带着一句注释「Checked before the division, as
`ops.max_pool2d` and `avg_pool2d` do」——说明它是从 `ops/` 抄过来的，连**已经被删掉的
第二道守卫**一起抄了。`AvgPool2d` 那段连注释都没抄全，只剩守卫。

删掉两处，各留一段注明算术理由与它是 S182 删除的第三份拷贝。

**二、同一族的第三类：不可达但该保留。**

`infer_shapes` 里还有 `node \{n.id} reads value \{idx} before it is defined`，同样是零覆盖。
但它**不该删**：`values[idx]` 需要索引安全，删掉之后越界会变成 panic 而不是一条消息。

而它确实不可达——`Graph::add_node` 在追加节点时就拒了同样的引用，`Graph` 也只能经
`add_node` 构造（`graph_from_json` 也走它）。所以这是 S182 分类里「走不到但该存在」那一类，
处置是**写清为什么**，不是删也不是补测试。可达的是 `add_node` 那句
（`node input 9 is not yet defined`），由测试钉住。

**三、`ops/conv_refusals_sprint181_wbtest.mbt` 的文件头改了。**

S181 在那里写过「`avg_pool2d` 的 `out_h <= 0` 走不到，所以不必测」。S182 删了它，S185 又发现
同一份拷贝在 `ir/` 侧。文件头现在写的是这句话被证明错了两次，而不是继续把它当规则。

1317/1317（+3 条测试）。覆盖率清单上 `ir/shape_infer.mbt` 由 3 行降到 1 行（剩的就是上面
那条索引安全边界）。

## [0.1.340] - 2026-12-26

上一版末尾说的那句「不可达的 `raise` 是线索，不是结论」，这一版就被自己的代码验了一次：
0.1.336 加的重排检测，有一个分支是**我自己写宽了**，等于把它关掉的开关。

**一、一句话关掉重排检测。**

0.1.336 加 `fingerprint`（位置加权和）是为了堵 `checksum` 看不见重排。实现里对「字段存在
但不是数字」是当没有处理：

```
"fingerprint":5   → 重排 data → 拒（fingerprint mismatch）
"fingerprint":"x" → 重排 data → **装载成功，无任何提示**
"fingerprint":null→ 重排 data → **装载成功，无任何提示**
```

实测确认（`tensor/probe_fp_sprint184_wbtest.mbt`，实测后删除）。所以检测不是被绕开，
是被**一个字符串**关掉了，而且没有任何提示。

**二、为什么 `checksum` 的同类宽松保留、`fingerprint` 的要收回。**

`checksum` 字段非数字时退化为重算（`None => computed`），那是 v0.1.32 之前的兼容窗口，
`format_wbtest.mbt` 明确钉住，不动。`fingerprint` 出现于 0.1.336，**没有旧文档**需要兼容
——0.1.336 之后的每一份文档都带着数字。有兼容包袱才允许宽松，没有包袱就没有理由宽松。

现在：字段存在就必须是数字，否则 `fingerprint is present but not a number`；字段缺失
（0.1.335 及更早的文档）仍然放行。

**三、剩下的那条边界，写进文档而不是假装没有。**

把字段整个删掉同样能绕过——「字段缺失」无法区分「旧文档」与「被剥掉字段的新文档」。
堵它需要文档级版本号（`mtorch-tensor/N`），本版没做。这条已写进 `docs/errors.md` 该行的
「已知边界」，不留给下一个人自己发现。

1314/1314（+2 条测试）。`docs/errors.md` 新增一行 + 原 `fingerprint mismatch` 行未改
（两条消息分别对应「值不对」与「值不是数字」）。

## [0.1.339] - 2026-12-26

这一版删掉了一条**并行的第二套文档解析器**：模型文档里那份 `graph.inputs`。

**一、四条消息从来没有出现在任何人屏幕上。**

`model_from_json_string` 自己解析一遍 `graph.inputs`，自带四句：

| 那四句（`model.mbt`） | 实际用户看到的（`serialize.mbt`） |
|---|---|
| `model graph input shape is not numeric` | `graph input shape holds a non-number` |
| `model graph input shape is not an array` | `graph inputs must be an array of shapes` |
| `model graph has no inputs` | `graph document has no array field inputs` |
| `model graph must be a json object` | `graph document must be a json object` |

原因是顺序：`model_from_json_string` 在 `model.mbt:170` 先调 `graph_from_json`，坏文档在那里
就被拒了，用的是右列那套词。左列四句只出现在源码、`docs/errors.md` 的缺席处与覆盖率清单里。

**二、这一次不是「删死代码」，是把两份读同一字段的解析器并成一份。**

`input_shapes_of(value)` 从 `graph_from_json` 里抽出来，`graph_from_json` 与
`model_from_json_string` 共用。结果：

- 模型文档对 `inputs` 的错误词汇与图文档**完全一致**（用户只需学一套）
- `ir/model.mbt` 少 30 行，四条不可达 `raise` 消失
- 少一处「两份解析会漂移」的可能——之前任何一边改口径，另一边不会跟着变

**三、行为差别（用户可见的只有一句）。**

非法 `inputs` 的模型文档，报错从 `model graph input shape is not numeric`（从来不会出现）
变成 `graph input shape holds a non-number`。合法文档的装载结果一字未变。

覆盖率 463 行 / 40 文件（上一版 467 / 41）；`ir/model.mbt` 从清单上消失。1312/1312
（+4 条测试）。`docs/errors.md` 无需改动——那四句从未登记，因为它们从未作为真实失败面存在。

## [0.1.338] - 2026-12-26

上一版把三处走不到的分支标成「故意不可达」，写在测试文件头上警告后来人别去补。
这一版把它们删了，并且补上了同一条链上**真正漏掉的那个成员**。

**一、三处死守卫：同一句话报了两遍，后一遍永远不成立。**

`conv2d`、`max_pool2d`、`avg_pool2d` 各自先判一次越界，再在算出 `out` 之后判一次，
两处 `raise` 的是**同一句消息**。后一处必然为假：

- `conv2d`：前面已判 `kh <= padded_h && kw <= padded_w`，`stride > 0`，所以
  `(padded_h - kh) / stride >= 0`，`out_h64 >= 1`。`out_h64 <= 0` 恒假。
- `max_pool2d` / `avg_pool2d`：前面已判 `kernel <= h && kernel <= w`，`s > 0`，
  同理 `out_h >= 1`。

留着它的代价不是「多两行」，而是**审计读到的是错的信息**：括号里那句 `out_h <= 0`
读起来像「还有第二种越界情形，第一道没覆盖」，实际没有；覆盖率也永远到不了它，
于是下一轮取证会把它当成欠测试去补（本轮开头正是这样）。三处一并删除，原处留注释
写明算术上的理由。

**二、同族漏测的第三个、第四个。**

`moon coverage analyze` 暴露的是「这一族里谁判了、谁没测」：`conv2d` 的
`kernel larger than...` 测了，`max_pool2d` 的同句没测；`train_epoch_accum` 的
`batch_size must be positive` 测了，`train_epoch_mse_accum` 的同句没测。

| 新测试 | 钉住 |
|---|---|
| `ops/pool_refusals_sprint182_wbtest.mbt` | `max_pool2d` 的 kernel 越界 / 零 kernel / 负 stride / 低秩四条 |
| `train/mse_accum_refusals_sprint182_wbtest.mbt` | `train_epoch_mse_accum` 的 batch_size / micro_batch / 顺序 / 低秩四条 |
| `ir/graph_refusals_sprint182_wbtest.mbt` | `Graph::new(0)`、`set_outputs` 越界、`execute` 输入数、`plan` 空后端 |

全部先实测再写下来。`train_epoch_mse_accum` 与 `train_epoch_accum` 一样，**先由
batch_size 自己答复**：`batch_size=0, micro_batch=0` 报的是 batch size，不是 micro
batch，否则消息指向错的旋钮。

**三、清掉一个留了十三轮的探针。** `accum_batch_size_sprint169_wbtest.mbt` 的头注释
写着「临时探针（S169 选题，定稿前删）」，一直在跑 `println`。现在改成断言，测试条数
不变。

覆盖率 467 行 / 41 文件（上一版 475 / 44）；`ops/pool.mbt`、`ir/exec.mbt`、
`ir/graph.mbt` 三个文件从清单上消失。1308/1308（+9 条测试）。

## [0.1.337] - 2026-12-26

这一版没有改一行实现代码。它改的是一件事：**`ops/conv.mbt` 与 `ops/pool.mbt` 声明了
九条拒绝，而没有任何测试到达过其中任何一条。**

`moon coverage analyze`（2026-12-26）把每一条都标成未覆盖。这不是「少写了检查」，
是「写了检查但没有东西守着它」——把任何一条比较改反，全部测试仍然全绿：

| 位置 | 那句话 | 覆盖前 |
|---|---|---|
| `conv2d` | `stride must be positive` | 未覆盖 |
| `conv2d` | `padding must not be negative` | 未覆盖 |
| `conv2d` | `expects 4-D input and weight` | 未覆盖 |
| `conv2d` | `channel mismatch` | 未覆盖 |
| `avg_pool2d` | `kernel must be positive` | 未覆盖 |
| `avg_pool2d` | `stride must be positive` | 未覆盖 |
| `avg_pool2d` | `expects a 4-D tensor` | 未覆盖 |
| `avg_pool2d` | `kernel larger than input` | 未覆盖 |

九条全部先实测、再写下来——每条当前都按它自己那句拒绝，所以 `ops/conv_refusals_sprint181_wbtest.mbt`
钉的是**已证实的行为**，不是提出的期望。

还有三处未覆盖分支是**故意不可达**的，这次在文件头写明了，免得下一个人当成漏测去补：

- `avg_pool2d` 的 `out_h <= 0`：上一句 `kernel > h` 已经先拒，走不到
- `broadcast_index_map` 的 `out_strides[od] == 0`：零维使 `numel` 为 0，循环不执行
- `nn/init.mbt` 的 `_ =>` 兜底：注释写着 by construction unreachable

1299/1299（+3 条测试，8 条断言组）。`cmd/main` 的 250 行未覆盖不是缺口：`moon run cmd/main`
全程 rc=0，覆盖率统计只跑 `moon test`，命令入口本来就不在里面。

## [0.1.336] - 2026-12-26

前两版用的是同一个方法：问「`checksum` 能测到什么，剩下的是什么」。形状改了它看不出
（0.1.334），dtype 改了它看不出（0.1.335）。这一版是同一堵墙的第三种：

**凡是保住总和的失真，`checksum` 都测不到。**

```
[1, 2]  -> checksum 3   （文档原样）
[2, 1]  -> checksum 3   -> 装载成功
[0, 3]  -> checksum 3   -> 装载成功
```

一个是**顺序**，一个是**等和的另一组数**。两者都装载成一个文档并未描述的张量，而
`checksum` 是这条路上唯一的完整性机制——它恰好对这两类改动是瞎的。

修复不改 `checksum` 的含义，而是**追加**一个位置加权和：

```moonbit
fn fingerprint_of(data : Array<Double>) -> Double {
  let mut acc = 0.0
  for i, v in data {
    acc = acc + v * (i + 1).to_double()
  }
  acc
}
```

`[1, 2]` 得 5，`[2, 1]` 得 4，`[0, 3]` 得 6——顺序和取值同时被固定下来。

写成**追加字段**而不是换掉 `checksum`，是因为换掉会让所有旧文档读不出来：
`fingerprint` 只在**存在时**参与校验，缺失时只判 `checksum`，所以 0.1.335 及之前写出的
文档仍然可读。这条兼容路径由测试钉住（`a document without a fingerprint still loads`）。

回归 `tensor/fingerprint_sprint180_wbtest.mbt` 4 条：重排被拒（且断言 `checksum` 仍
加成 3，证明拦下它的确实是新字段）；等和不同数被拒；本版写出的文档可往返；无
`fingerprint` 的旧文档仍加载。1296/1296。

## [0.1.335] - 2026-12-26

上一版修的是「文档的 `shape` 与 `data` 不一致」。这一版是同一处的下一层：**文档的
`dtype` 与 `data` 不一致**。

`checksum` 是求和，所以截断通常不改和——这正是两次都能藏住的原因：

```
{"dtype":"i32","device":"cpu","shape":[2],"data":[1.5,-1.5],"checksum":0}
  -> 装载成功，data 变 [1, -1]
```

截断前后和都是 0，而改写文件的人写下的正是他预期的那个和。以下四种修复前全部
装载成功，每一个都是一个与自己文档不符的张量：

| 文档 | 装载结果 |
|---|---|
| `i32 [2.5]` | `2` |
| `i64 [7.25]` | `7` |
| `bool [2]` | `1` |
| `i32 [1.5, -1.5]` | `[1, -1]`（checksum 两种算法相同） |

修复用存储精度的唯一执行点做判据：

```moonbit
if !dtype.is_float() && dtype.cast_value(n) != n {
  raise @core.IoError(
    "data entry \{n} is not representable as \{dtype.to_str()}",
  )
}
```

`cast_value(n) == n` 恰好就是「这个 dtype 装得下 n 而不失真」，所以一句话同时挡住
`i32` 的小数、`i64` 的小数，以及 `bool` 收到 `2`（`cast_value` 把任何非零变成 1，
这是 `bool` 唯一会丢信息的地方）。

浮点 dtype 刻意不判：`serialize` 写出的值已经是本 dtype 的精度，手写的 `f32` 文档
写 `0.1` 历来是接受并取整的，改它会把一个既有用法变成错误。

回归 `tensor/dtype_repr_sprint179_wbtest.mbt` 4 条：三种非浮点 dtype 各一条；
「截断保住和」那一条单独钉住（这是 checksum 天然看不见的构造）；合法整数与 `bool`
的 round trip 仍成立；手写 `f32` 文档仍取整不报错。1292/1292。

## [0.1.334] - 2026-12-26

上一版（`0.1.333`）修的是「计数器」里的截断。这一版沿着同一个 `to_int()` 往下
走一层，问：**还有谁在从文档读一个必须是整数的东西，却没问它是不是整数？**

答案是张量文档的 `shape`——而且是所有文档的底。模型权重、checkpoint、优化器
状态、续训状态，每一个拆到底都是张量文档。

实测（修复前）：

```
{"dtype":"f32","device":"cpu","shape":[2.5],"data":[1,2],"checksum":3}
  -> 装载成功，shape [2]，data 2 个
```

两条防线都看不见它：

- 截断后的 `[2]` 与 `data.length()` **正好吻合**，长度校验因此通过
- `checksum` 是对 `data` 求的和，与 `shape` 无关，所以「文档被改过」这件事它测不到

于是文档装载成一个形状与它自己所述不同的张量；下次保存时 `2.5` 已抹成 `2`，
原本写的是什么再也查不到。`-0.5` 与 `0.5` 同理（截断成 `0`，只是恰好会撞上长度
校验才没走漏）。

`ir/model.mbt` 的权重槽号（0.1.245）与 `ir/serialize.mbt::ints_of` 早就用
`n != n.floor()` 判过这一关，`nn/embed.mbt`、`nn/gather.mbt`、`nn/loss.mbt`
判索引时也是同一句。张量文档这次补上：

```moonbit
if n != n.floor() {
  raise @core.IoError("shape entries must be integers, got \{n}")
}
```

只判整数性。符号与乘积仍交给 `@core.numel`，`negative dimension in shape` 与
「above the limit」两句原封不动——负维度（文档被改过）和装不下（形状太大）是
两件不同的事，并进一句话就把这个区分丢了。

回归 `tensor/shape_integer_sprint178_wbtest.mbt` 3 条：小数被拒且同一文档的
整数版本仍能加载；多轴形状里任一维小数也拒；整数负维度仍报
`negative dimension in shape`（钉住新判据没有越界）。1288/1288。

## [0.1.333] - 2026-12-26

上一版刚把三个计数器读取点的范围判据抽成 `core.count_fits_int32`，第四版问题就
出在这个判据自己身上：它说了「fits」，却没说是整数。`to_int()` 除了**饱和**还会
**截断**，而 `1.9` 有限、非负、远小于 `2^31`——三条都过，然后静默变成 `1`。

实测（`optim` / `train` 三处读取点同形）：

- `"steps": 1.9` → 接受，读回第 **1** 步；写回 JSON 时 `1.9` 已抹成 `1`
- `"seen": 2.7` → 接受，读回 **2**；`bad` / `cooldown_left` / `reductions` 同理
- `"step": 0.5` → 接受，续训从第 **0** 步开始

危害比饱和更隐蔽：饱和至少跳到「二十亿」，一眼看得出不对；截断只差一点点，
`StepLR` 的 `step / step_size` 可能正好跨过档位边界，学习率曲线随之错位而
训练照常收敛到某个值——事后无法从检查点看出是什么时候走岔的。

同族的整数判据早就在了：`nn/embed.mbt`、`nn/gather.mbt`、`nn/loss.mbt` 三处
在用索引前都写了 `raw != raw.floor()`。计数器和索引是同一个约束——它必须是
一个整的个数，不是「差不多这么大的数」。

修复是把 `core.count_fits_int32` 补全成三段，三个读取点一行不用改：

```moonbit
value >= 0.0 && value <= numel_limit.to_double() && value == value.floor()
```

新消息一条不用加：三处延续各自原有的句子（`optimizer state records \{steps} steps`、
`training state records \{step} steps`、`plateau state records seen=\{seen}`），
所以读报错的人不必再学一句话。

回归：`core/count_int32_sprint177_wbtest.mbt` 一张判据表（合法三种 / 越界三种 /
小数两种 / 负与非数各一种，含 `NaN`），`optim/fractional_counter_sprint177_wbtest.mbt`
两条端到端（小数被拒且未写入、紧跟的整数值仍能加载；`plateau` 小数被拒且
`seen` 未动）。1285/1285。

## [0.1.332] - 2026-12-26

`ReduceLROnPlateau` 的四个计数器（`seen` / `bad` / `cooldown_left` / `reductions`）
的整个范围判据是 `x < 0.0`——和 `0.1.330` 修的优化器 `steps`、`0.1.331` 修的
`step` / `epoch` **是同一个形状**，第三次出现：

```
"seen":          1e999  -> 接受，to_int() = 2147483647
"bad":           3e9    -> 接受，to_int() = 2147483647
"cooldown_left": 1e999  -> 接受，to_int() = 2147483647
"reductions":    3e9    -> 接受，to_int() = 2147483647
```

危害比前两处更直接：`bad` 一旦饱和就恒大于 `patience`，续训**第一个没进步的 epoch
立刻降档，一路降到 `min_lr`**；`cooldown_left` 或 `reductions` 饱和则相反——之后
永远不再降档。两种都是「训练看着在跑、学习率曲线已经死了」。

修复分两半：

- `core/shape.mbt` 新增 `pub fn count_fits_int32(value) -> Bool`：`0 <= value <= 2^31-1`。
  判据上界复用已有的 `numel_limit`，不再是一个散落的字面量。这是给第四个读者的
  东西——`to_int()` 饱和而不报错这件事，此前只在三处注释里各写一遍。
- `ReduceLROnPlateau::load_state_json` 四个计数器各判一次，
  `plateau state records \{what}=\{value}`。**负数保留原句**
  （`plateau state records a negative counter`，`IoError`）——被改过的文档与
  「会饱和的值」是两种坏形状，消息分开才好分诊。`optim/state.mbt` 与
  `train/training_state.mbt` 的两处判据也换成这个谓词。

测试 `optim/plateau_counters_sprint176_wbtest.mbt` 三条：四个计数器的 `1e999` 与
`3e9` 都被拒且消息点名；`2147483647` 仍合法（上界是闭的，`Int32` 真能数到它）；
负数仍报原来的 `IoError` 句子。1282/1282。

## [0.1.331] - 2026-12-26

训练文档里两个计数器在结构体里是 `Int32`，读回来时的整个范围判据是 `x < 0.0`。
这句话放过两类值：`+inf`（对无穷的比较都有结果，`+inf < 0.0` 为假）和任何有限但
超过 2^31 的数。`to_int()` 把两者都饱和成 `2147483647`：

```
"step":  1e999  -> 接受，peek 得 2147483647
"step":  3e9    -> 接受，peek 得 2147483647
"epoch": 1e999  -> 接受，peek 得 2147483647
"step":  -5     -> 拒绝
```

于是一次续训从「第 2147483647 步」开始。所有读这个位置的调度器——
`WarmupCosineLR` 的 `step / total`、`StepLR` 的 `step / step_size`——都按一个从未
到达过的位置计算：余弦已经走完、阶梯已经除到底，学习率曲线静默错位，而训练照常
往下跑，日志上看不出任何异常。

修复在 `train/training_state.mbt::peek_in`：两个计数器都改成
`0 <= x < 2^31`，负数沿用原句（`training state records \{step} steps` /
`\{epoch} epochs`）。

这是 `0.1.330` 修优化器 `steps` 的同一形状：**判据只写了半边**，而两个文件判的是
同一个量，上一轮只修了其中一处。

测试 `train/training_step_bounds_sprint175_wbtest.mbt` 三条：`1e999` 在 `step` 与
`epoch` 上分别被拒；`3e9` 这种有限但越界的值也被拒（它和无穷一样会饱和）；边界值
`2147483647` 仍合法、`2147483648` 被拒。1279/1279。

## [0.1.330] - 2026-12-26

`check_buffer_layout` 数了恢复的缓冲里有几个数，从不看那几个数是什么。同族的
`RMSprop` 有一句自己的值判据（`square_avg` 不能为负），`Adam` 的 `v` 是**同一个
二阶矩**换个名字，一句都没有：

```
payload "v":[[-1.0]]        -> 接受，一步后参数写成 NaN
payload "v":["-Infinity"]   -> 接受，一步后参数写成 NaN
```

`step` 里算的是 `denom = v_hat.sqrt() + eps`，负的 `v_hat` 一开根号就是 `NaN`。

步数计数器是镜像的另一半：判据 `steps < 0.0` 对 `+inf` 为假，而
`inf.to_int()` 饱和成 `2147483647`——检查点自称跑了二十亿步，之后 Adam 的偏差
修正恒为 1，步长永远等于第一步，而这份状态写回 JSON 时还是合法的。

```
payload "steps": 1e999  -> 接受，steps 变 2147483647
```

修复在 `optim/state.mbt`：

- `check_second_moment(buffers, key)`：逐元素判负值，`v` 与 `square_avg` 共用，
  `optimizer state \{key}[\{i}][\{j}] is negative`。`RMSprop` 那句内联扫描删掉，
  消息一字不变。
- `state_steps(obj)`：`0 <= steps < 2^31`，否则 `optimizer state records \{steps} steps`
  （负数沿用原句）。

**只判符号，不判有限性**，这条线是刻意画的。`optim/nonfinite_state_wbtest.mbt`
（S64）钉着另一半：发散之后 moment 是唯一记录，`state_buffers` 特意走张量编码器
读回 `"NaN"` / `"Infinity"`，就是为了让这份检查点还能打开。发散的 `v = inf` 让
下一步更新为 0，那是 Adam 在「这个矩开不出根」时的诚实表现；而**负数**根本不可能
由 `step` 产生（平方梯度只加不减），只可能来自手改或别的工具——它才是把一份可读的
状态变成毒状态的那一种。`m` 是一阶矩，有方向，判据不外溢到它。

测试 `optim/state_second_moment_sprint174_wbtest.mbt` 四条：Adam 的负 `v` 与
RMSprop 的负 `square_avg` 报同一句话；负 `m` 仍被接受；`steps` 的 `1e999` 与 `-1`
分别被拒且消息分开；发散矩仍可读、续训后参数保持不动。1276/1276。

## [0.1.329] - 2026-12-26

学习率是检查点里唯一**允许**被改的超参——scheduler 每一步都在改它。于是它的
恢复路径是全文件里唯一没有判据的地方，而这个例外被当成了通行证。

`load_state_json` 里，`momentum`、`weight_decay`、`eps`、`beta1`、`beta2`、
`lr_scale` 全部走 `require_close`：与构造时不一致就拒。只有 `lr` 是直接
`self.lr = state_number(obj, "lr")`。**可移动不等于不必检查**：

```
payload "lr": -0.5    -> 接受，grad = +1.0 走一步 1.0 -> 1.5   （梯度上升）
payload "lr":  0.0    -> 接受，参数冻死
payload "lr":  1e999  -> 接受（Double 的 +inf），一步后 -inf
payload "lr":  0.5    -> 接受，一步后 0.5                       （正确）
```

同一句话在构造侧也漏了一半：七处判据都是 `!(lr > 0.0)`，它对 `+inf` 为假，
所以 `SGD::new([p], 1.0 / 0.0)`、`Adam::new`、`AdamW`、`RMSprop` 的三个构造器
和三个 `set_learning_rate` 全接受一个无穷步长。

修复分两处，都判在参数到达的那一行：

- `optim/state.mbt` 新增 `state_lr(obj)`：`lr >= 0.0 && lr < +inf`，否则
  `optimizer state records lr={lr}, which is not a usable learning rate`。
  **0 合法**——cosine 的 `min_lr = 0` 是合法的训练终点，从那里续训是真实发生过的
  状态，挡住它会让一批检查点读不回来。
- `optim/groups.mbt` 新增 `judge_learning_rate(lr, what)`，七处调用点换成它。
  先 `lr > 0.0`（保留 `must be positive` 原文），再 `lr < +inf`
  （`must be finite`）。顺序是刻意的：0 和负数继续报上一句，新句子只接管 `+inf`。

测试 `optim/lr_judgement_sprint173_wbtest.mbt` 三条：三个优化器的负 `lr` 恢复都被
拒；`0.0` 被接受且参数不动（对照组用 `0.5` 证明那一步确实跑了）；七个入口的
`+inf` 全被拒，且 `0.0` / `-0.5` 的消息仍是 `must be positive`。1272/1272。

## [0.1.328] - 2026-12-26

`SGD::new` 判 `lr`、判 `momentum`、判 `nesterov && momentum == 0`，**不判
`weight_decay`**。同族的 `Adam` / `AdamW` / `RMSprop` 早就拒这一条，只有 SGD 漏着。

`step` 里算的是 `grad = grad + weight_decay * p`。负系数不是「少正则一点」，
是**把权重推向增长**：

```
p = 1.0 的参数量，显式零梯度，lr = 1.0，weight_decay = -0.5
走一步 -> p = 1.5
```

「正则」让权重长了 50%。`NaN` 更安静：它过同一个 `!= 0.0` 判断，第一步就把
每个参数写成 `NaN`，而 `NaN` loss 通常被当成数据或学习率问题去找。

- `optim/sgd.mbt::SGD::new` 加 `!(weight_decay >= 0.0)` 判据（正向写法，`NaN` 一并拒）
- 回归 `optim/sgd_weight_decay_sign_sprint172_wbtest.mbt` 两条：负值与 `NaN` 都被拒；
  同参数同零梯度下 `+0.5` 让 1.0 变 0.5——同一个算式、相反方向，这就是符号必须被判
  而不是被写进文档的理由
- `moon test --target native` 1269/1269（新增 2 条）
- `.mbti` 无变化
- `docs/errors.md` +1 行，`check_errors` rc=0
- `quality_gate -QualityOnly` 29/29

## [0.1.327] - 2026-12-26

判据拒得对，名词说错对象——本轮两处，都在「包着别的层的层」里。

**错参数。** `TransformerBlock` 的 `ffn_dim` 默认 0，而 0 的意思是「4 × embed_dim」。
`embed_dim = 0` 时派生的宽度也是 0，于是 ffn 那条判据先命中：

```
TransformerBlock::new(0, 2)  ->  needs a positive ffn width
```

`ffn_dim` 是调用者**留在默认值**的那个参数，越界的是 `embed_dim`。与 0.1.325 的
`accum`（`batch_size = 0` 被报成「micro_batch 8 exceeds batch_size 0」）同一个形状。

**错层名。** `head` 越界时消息从 `MultiheadAttention` 出来，`num_features` 越界时
从 `BatchNorm2d` 出来：

```
TransformerBlock::new(8, 0)   ->  MultiheadAttention needs at least one head
BatchNorm1d::new(0)           ->  BatchNorm2d needs a positive num_features, got 0
```

读者写的是外层那个层，代码里根本没有内层那个名字。委托该转的是算术，不是归责。

- `nn/transformer.mbt::TransformerBlock::new` 加 `embed_dim < 1` 与 `heads < 1`，
  都排在 `ffn_width` 判据之前——顺序承载信息：被点名的应该是真正出错的那个
- `nn/batchnorm1d.mbt::BatchNorm1d::new` 补自己的 `num_features < 1`
- 整除关系（`embed_dim 6 must be divisible by heads 4`）不动：它同时点名两个参数，
  方向本来是对的
- `moon test --target native` 1267/1267（新增 4 条）
- `.mbti` 无变化
- `docs/errors.md` +1 行（`BatchNorm1d needs a positive num_features, got`），
  `check_errors --since=HEAD` rc=0
- `quality_gate -QualityOnly` 29/29

## [0.1.326] - 2026-12-26

`nn` 里有两种层：不占权重的层（`MaxPool2d` / `AvgPool2d` / `Embedding` /
`GroupNorm` / `LayerNorm` / `LSTMCell` / `GRUCell` / `Dropout`）都在参数到达的地方
拒掉无意义的尺寸；**占权重的层一个也不查**——`Conv2d::new` 五个尺寸参数全放行，
`Linear::new` 两个全放行，`BatchNorm2d` 只查 `momentum` / `eps`。

这一类缺陷不靠下游兜底，因为 **0 是一个合法的张量形状**：`[out, 0]` 的 `numel`
是 0，`Init::fans` 照常除，`matmul` 照常算。最安静的是 `kernel_size = 0`：

```
let layer = Conv2d::new(1, 1, 0)                    // 构造成功
let y = layer.apply(ones([1, 1, 4, 4]))             // apply 也成功
// y.shape = [1, 1, 5, 5]  <- 比输入更大
// y.data  = 25 个相同的 bias 值
```

空核累加不出任何东西，卷积退化成「把 bias 铺到网格上」；而输出网格还比输入大一圈，
因为输出高是 `padded_h - k + 1`，`k = 0` 每边多出一格可达。这一层能建、能跑、能训，
梯度全是 0——一个 typo 变成一个永远学不到东西的层。`stride = 0` 与 `padding < 0`
稍好一点：构造放行，`apply` 才由 `@ops.conv2d` 拒，晚一次调用，消息点的是 op
而不是调用者建错的那个层。

五条判据补在 `Conv2d::new`，两条补在 `Linear::new`（`[N,0] @ [0,out]` 得到的是
**全是 bias 的输出**，形状全对、梯度全 0），一条补在 `BatchNorm2d::new`
（`BatchNorm1d` 委托，两处报同一句话），一条补在 `MultiheadAttention::new`
——原来的 `embed_dim % heads != 0` 对 0 恒假（`0 % heads` 是 0），0 被当成
「能整除」放行到 `Linear::new(0, 0)`。

- `moon test --target all` 1263/1263（新增 5 条）
- `.mbti` 无变化：纯行为收紧，签名不改
- `docs/errors.md` 新增 9 行，`check_errors --since=HEAD` rc=0
- `quality_gate -QualityOnly` 29/29

## [0.1.325] - 2026-12-26

`accum` 一族三个入口（`train_epoch_accum` / `train_epoch_mse_accum` /
`fit_validated_accum`）都只有 `micro_batch` 的判据——必须为正、不得超过
`batch_size`——而 `batch_size` 自己一条也没有。

合法输入上看不出来：它会一路走到 `epoch_batches`，那里有 `batch_size <= 0` 的判据。
但 `micro_batch > batch_size` 排在前面，于是 `batch_size = 0` 的调用者看到的是：

```
InvalidArgument: micro_batch 8 exceeds batch_size 0
```

8 是 `micro_batch` 的默认值，完全合法；真正越界的是 `batch_size`。
**判据拒得对，话说的是另一个参数**——与 0.1.317 的「conv2d 负 padding 报
kernel larger than padded input」同一个形状。

`batching.mbt` / `evaluate.mbt` / `confusion.mbt` / `regress.mbt` 一直都各有
`batch_size <= 0` 的判据，只有 `accum` 这一族把这件事交给了下游。三处都补上，
并且放在 `micro_batch` 判据之前：两个参数同时越界时，先说话的是真正出错的那个。

- `moon test --target all` 1258/1258（新增 2 条）
- `docs/errors.md` 新增 `batch_size must be positive, got` 一行，`check_errors --since=HEAD` rc=0
- `quality_gate -QualityOnly` 29/29

## [0.1.324] - 2026-12-26

上一轮把 `gather` / `embedding_gather` 的索引范围判据搬到了 `Double` 域，理由是
`to_int` 会饱和。当时在同一份 `ir/exec.mbt` 里记了一笔：那里有二十余处
`attr(n.attrs, i, d).to_int()`，把图属性转成 `Int32` 交给 ops——轴、stride、
pool kernel、reshape 目标、topk 的 `k`——同一条饱和路径还在。

当时的自我安慰是「`ir/serialize.mbt::ints_of` 在读图时判过整数性与范围」。那只覆盖
**从文档读进来的**图。程序直接 `add_node` 构造的图不经过它，`attrs=[10000000000.0]`
的 softmax 节点会一路走到 `resolve_dim`，用户看到的是
`dimension 2147483647 out of range for rank 1`——一个他们从未写过的数。

这轮把那笔补上，并且按同一形状处理两条通道：

- **属性通道**：新增 `int_attr_value(v, what)` 与 `attr_int(attrs, i, fallback, what)`，
  先判整数（`v != v.floor()`，`NaN` 落在这条）、再判 `Int32` 范围、最后才 `to_int`。
  消息点名是哪个属性并原样回引：`softmax dim 10000000000 is outside the Int32 range`、
  `transpose dim0 must be an integer, got 0.5`。二十余处调用点全部换过来，名字逐个按上下文取
  （`conv2d stride` / `max_pool2d kernel` / `narrow length` / `topk index k` …）。
- **数据通道**：`int_values`（`take_rows` 的索引张量）原来只判整数性，范围交给下游。
  下游看到的是饱和后的 `Int32`，于是拒得对、说得错。范围判据移进来，与整数判据并排。

`inf` 在两个通道里都由范围判据落网：它的 `floor` 是它自己，整数检查放行。

- `moon test --target all` 1257/1257（新增 2 条）
- `docs/errors.md` 新增两行（`must be an integer, got` / `is outside the Int32 range`），
  `check_errors --since=HEAD` rc=0
- `quality_gate -QualityOnly` 29/29

## [0.1.323] - 2026-12-26

`gather` 与 `embedding_gather` 的索引存在 `Tensor` 里，也就是 `Double`。两处都写成
「先 `raw.to_int()`，再判 `row < 0 || row >= limit`」。这个顺序错了两回：

**一、判据测的是饱和器，不是索引。** `to_int` 不是检查型转换，它饱和：`2^32` 到达
`2147483647`，`-1e10` 到达 `-2147483648`。这一版恰好还是拒了（饱和值落在范围外），
所以从没暴露成 panic——但「拒得对」寄存在一个没有任何文档承诺的转换行为上。
改天 `to_int` 改成截断或回绕，`2^32` 就是 `0`，一个合法索引，静默读到第 0 行。

**二、消息报的是转换后的值。** 用户写 `4294967296`，被告知
「index 2147483647 outside [0, 3)」——一个他们从未写过的数字。
`ops/embed_index_wbtest.mbt` 甚至把这个饱和值当契约钉住了，注释还写着
「keeping that shape」。**测试钉住了一个实现细节，于是它变成了契约。**

修法是把判断搬到 `Double` 域：`raw < 0.0 || raw >= limit.to_double()`。
判据只看用户的输入，消息原样回引，`inf` 也在这一步落网——它的 `floor` 等于它自己，
前一步的整数性检查拦不住它（这条边界原来靠 `to_int` 饱和到 `Int32::MAX` 才被挡住）。

顺带删掉 `gather` 循环后那份重复的范围检查：`picked` 来自已经证明落在 `[0, limit)`
的 `Double`，`limit` 是轴长，转换精确。同一条规则写两遍，是两遍开始分叉的方式。

- `moon test --target all` 1255/1255（新增 2 条，改 1 条既有断言）
- `ops/embed_index_wbtest.mbt` 的 inf 断言从 `2147483647` 改为 `Infinity`
- `check_errors --since=HEAD` rc=0（消息锚点未变，未新增登记项）
- `quality_gate -QualityOnly` 29/29

## [0.1.322] - 2026-12-26

体检轮，没有新缺陷。前八轮修的每个 blocker 都长得一样：某个入口把用户给的输入当成
约定（负轴、负 padding、超上限、除零），算出一个看起来合法的数，然后在 `Array::make`
或下标处炸成 `PanicError`——不可捕获，调用方的 `try` 救不了。逐个入口手写探针是 O(n)
的，漏一个就重演一次。

改成扫描：

- `ops/shape_sweep_sprint166_wbtest.mbt`：固定种子 LCG 生成 60 组形状（rank 0–4、
  含 0 轴与长度 1），把 55 个 ops 入口全喂一遍，判据只有「正常返回」或「`TorchError`」。
  另一台扫描器对 rank 0–4 × dim −7..7 × `Int32` 极值打带轴入口。**文件跑完本身就是结论**：
  一次 panic 就会让进程退出。
- `ir/op_kind_contract_sprint166_wbtest.mbt`：`OpKind` 的四个分类函数是同一张表的四个投影，
  却各写各的 `match`。`moon coverage analyze` 显示 `is_elementwise` 两行**从没被执行过**——
  `pub`、零调用、零测试。钉四条定义级判据：`parse ∘ to_str` 恒等（41 个 op）、
  elementwise 的输出形状 = 广播后的输入形状、与 `is_compute_heavy` 互斥、`arity` 与
  `infer_shape` 的入参检查一致。
- `ir/model_reject_sprint166_wbtest.mbt`：`model_from_json_string` 的拒绝面同样未覆盖。
  未被执行的判据等于没有判据，所以把七类坏文档各喂一遍，要求抛 `IoError` 且消息点明原因。

两台扫描器零命中：0.1.315 起的那批修复在「讨厌输入」下没有残留的 panic 面。
这轮的产出是判据，不是修复：以后新增一个 op，把它加进扫描表就自动被覆盖。

体检轮本来可以到此为止。收尾时 `quality_gate` 红了——`moon check --deny-warn` 四个
目标全红，25/29。红因是我这轮新写的测试里两条 `deprecated`（`not(expr)` 应写 `!expr`）
和一条 `unused_value`（循环变量没用）。

真正的问题不是那两行测试，是**第 16 道门为什么全绿**。`check_deprecated_syntax.mjs`
数的是 `deprecated_syntax` 这一个类别名；`deprecated` 不叫这个名字，`unused_value`
也不叫。门名承诺的是「警告」，实现兑现的是「一类警告的名字」——判据小于承诺，就等于
没有判据。这与 0.1.318 那次 `mixingChecked: null` 被读成「没问题」是同一个错法：
**判据的覆盖面没人量过。**

现在门改成与 CI 同一把尺：跑 `moon check --deny-warn`，数全部 `Warning (<kind>)`，
零警告且退出码 0 才算过；schema 升 `no-compile-warnings-gate@2`，self-test 用三类
警告的样例输出钉住计数与类别集合。

- `moon test --target all` 1253/1253（新增 3 条）
- `moon coverage analyze`：`ir/op.mbt` 未覆盖行归零
- `quality_gate -QualityOnly` 29/29
- 事实纠正：`nn/` 覆盖率确为 100%，但**全库仍有 474 未覆盖行 / 43 文件**，大头是 `cmd/`
  与 `examples/` 的可执行入口；库包内只剩十余行

## [0.1.321] - 2026-12-26

收敛时才发现三份 `numel` 是三份**不同的规矩**，不是同一个算法的三个写法。

`@core.numel` 一直拒负轴（`negative dimension in shape`），而 `ops/util.mbt` 与 `tensor/view.mbt` 手写的版本不拒：`numel_of([-1, 4])` 一路算到 `-4` 并**原样返回**。调用方拿它去 `Array::make(-4)`，那是一个 `PanicError`——测试进程当场退出，调用方的 `try` 救不了，因为那不是 `TorchError`。

前两轮（0.1.316、0.1.320）我把它们当成同一算法的三个副本，只对齐了上限、0 轴和文案，恰好没碰到「负轴」这一格。三份代码的价值判断因此要改：**它们不是冗余，是分叉**。

现在两份手写实现都改成 `@core.numel` 的入口，判据只剩一处；将来改上限口径只改 `core/shape.mbt`。

- `moon test --target all` 1249/1249（新增 2 条）
- `ops/pkg.generated.mbti` 的 `numel_of` 签名不变（本来就带 `raise`），只有实现体变
- `check_errors --since=HEAD` rc=0

## [0.1.320] - 2026-12-26

三份「形状一共多少元素」现在只剩一份判据。

`tensor/view.mbt::numel_of` 是最后一份 `Int32` 累乘，私有，只服务两处：`reshape` 的长度校验、`cat` 的缓冲分配。它让 `zeros([0]).reshape([65536, 65536])` 的校验变成 `0 != 0` → **通过**：一个空张量被承认可以变成 2^32 个元素，直到下游 `@core.numel` 才发现不对。报错点在 `reshape` 之后，读栈的人先怀疑调用方。

`0.1.311` 的 `S155` 当时把这条链钉住了，但钉的是「下游会拒」——那是对现状的容忍，不是对判据的要求。这一版让 `reshape` 自己拒，`@core.numel` 不再是唯一那道闸。

顺带修了 `permute_data`：它交换两轴后用 `numel_of(shape)` 求元素数，而交换根本不改变元素个数。现在直接取 `data.length()`——少一次可能算错的乘法。要给它加 `raise` 会传染到 backward 闭包（`fn(g) { ... }` 不接受 raise），而正确答案本来就不需要算。

- `moon test --target all` 1247/1247（新增 3 条）
- `docs/errors.md` 那条消息的实现位置补 `tensor/view.mbt`
- `check_errors --since=HEAD` rc=0

## [0.1.319] - 2026-12-26

`null` 不能再长得像「没问题」。

`check_release_ready.mjs` 的 `mixingUndeclared` / `mixingDeclared` / `mixingRejected` 只有在带 `--verify-gates` 时才有值；不带时三个都是 `null`。JSON 里 `null` 跟「检查过、很干净」长得一样——0.1.316–0.1.317 十七次 `CI` 红在这三个字段上，而每次本地读到的都是那三个 `null`，我把它读成了通过。

字段名不动（`docs/ci.md` 与既有断言都指着它），另加两个显式字段：

- `mixingChecked: false` —— 这次没检查
- `mixingHint` —— 「三项为 null 表示**未检查**，不代表没有问题」

同一轮补上第二处判据不对称：`CI` 跑的是 `moon check --deny-warn --target <t>`（四目标），而我本地一直跑 `moon check --target native`，**不带 `--deny-warn`**。0.1.314 那次 `CI` 报的 `Failed with 0 warnings, 13 errors` 就是这么来的——13 条 `deprecated_syntax` 在 CI 是 13 个错误，在本地是 13 行被测完就滚过去的警告。`AGENTS.md` 把这两条差异和事故量词（18 次红、本地全绿）一起写了进去。

顺带纠正上一轮的表述：`AGENTS.md` 原文写「six consecutive CI runs」，实际从 `claim 0.1.313` 起到 `S161 台账` 共 18 次，红因有两个（`--deny-warn` 升错误、`mixingProbes` 缺声明），不是一条。

- `check_release_ready --self-test` rc=0、正式跑 rc=0（`mixingChecked: false` 如实出现）
- `quality_gate.ps1 -QualityOnly` 29/29
- `moon test --target all` 1244/1244

## [0.1.318] - 2026-12-26

修一个让 CI 连续红了六次的门禁契约缺口，并把「本地全绿」这件事本身修好。

`check_deprecated_syntax.mjs`（0.1.315 引入）的 `--self-test` 没有声明 `mixingProbes`。`check_release_ready` 的第七道证据要求每一道门都**显式**声明混用面：空数组表示「我没有混用面」，字段缺失不等于没有混用面。CI 因此从 `release: 0.1.316` 起一路红到 `S161 台账`，共六次。

**为什么本地一次都没看见。** `check_release_ready.mjs` 的 `mixingUndeclared` / `mixingDeclared` / `mixingRejected` 三项只在 `--verify-gates` 时才有值；不带参数时它们都是 `null`。三个 `null` 被我读成了「没问题」，实际是「没检查」。CI 的 `Quality gates` 步骤跑的是 `--verify-gates`，判据根本不是同一个。

仓库里本来就有 `scripts/quality_gate.ps1`，照着 CI 的清单跑，还由 `check_local_mirror` 的 R1/R6/R7 三条判据守着「不许悄悄变短 / 必须真调 / 带 `--verify-gates`」。八轮发版一次都没跑它，只用零散的单门自检拼了一条看起来够严的检查线——拼出来的那条线少了最关键的一步。

- `check_deprecated_syntax.mjs` 的 self-test 补 `mixingProbes: []`
- `check_release_ready --verify-gates` 本地复现：`mixingUndeclared: []`、`mixingDeclared: 18`、rc=0
- `scripts/quality_gate.ps1 -QualityOnly`：29/29 全绿
- `AGENTS.md` 写明发版前跑 `quality_gate.ps1`，并记下这次事故的量词
- CI 上 `main` 的 `Quality gates` / `Test` × 4 / `Coverage` / `Bench` / `Local mirror` 全部转绿

## [0.1.317] - 2026-12-26

`conv2d` 的负 `padding` 在参数这一行拒，不再让下游替它编一个错方向的说法。

`padding` 是 `Int32`，调用方可以写负数。负 padding 的语义是「裁掉边缘」而不是 pad，本实现不支持——但此前它也不是被「不支持」拒的：`padding = -10` 让 `padded_h` 变成负数，撞上的是 `kernel larger than padded input`。**用户读到的意思是他 kernel 写大了，真正的错在 padding 的符号上**，而 kernel 那一行他检查半天也是对的。

同族的 `stride` 早就在参数这一行报（`stride must be positive`），padding 缺了这一句。判据的价值不只在「挡住了」，还在指对了地方。

顺带核过 `avg_pool2d`：`kernel <= 0` 与 `stride` 为负都有判据，`stride == 0` 按 `kernel` 兜底，`conv2d` 的 `stride <= 0` 也在原位——这一族只剩 padding 这一个漏点。

- `moon test --target all` 1244/1244（新增 2 条）
- `docs/errors.md` 新增 `conv2d padding must not be negative`
- `check_errors --since=HEAD` rc=0

## [0.1.316] - 2026-12-26

库里的第三份「形状一共多少元素」实现跟上另外两份。

`ops/util.mbt::numel_of` 一直是 `n = n * d` 的 `Int32` 累乘，超限静默回绕；而 `core/shape.mbt::numel` 是 `Int64` 累乘、超限抛错。两份实现写着同一件事，判据却不一样，所以 `ops` 侧的每一次越限都得等 `tracked_output` 在下游替它拒。

静默回绕真正的伤害不在「算错了」——算错了下游会拒。伤害在**它算出来的那个小数字是一个看起来合法的缓冲长度**：`[65536, 65536]` 回绕成 0，`Array::make(0)` 顺利返回，而坐标按四亿个位置展开。等下游报错时，出错的 `raise` 和真正的加法隔了好几层，读栈的人先怀疑自己写的形状。

现在 `numel_of` 按 `Int64` 逐步累乘、超过 `numel_cap()` 当场抛，文案与 `core.numel` 逐字一致；`broadcast_index_map` 跟着带上 `raise`。判据顺序也修了一处：有 `0` 轴的形状一共 0 个元素，必须先短路——否则 `[2^30, 2, 0]` 会在 `2^30 * 2` 这步超限，把空张量判成越界，判据自己的顺序就成了缺陷。

- `moon test --target all` 1242/1242（wasm / wasm-gc / js / native，新增 3 条）
- `docs/errors.md` 那条消息的实现位置补上 `ops/util.mbt`
- `check_errors --since=HEAD` rc=0

## [0.1.315] - 2026-12-26

清掉 13 条 `deprecated_syntax` 警告，并把它变成第 16 道门。

警告原文是「This `fn` may raise error but is not annotated with `raise`, this kind of effect inference is deprecated」。含义是**现在能编，将来不能**：它不影响退出码、不影响测试、不影响格式化，所以三条判据全绿而它一条不少地留在输出里，等编译器收紧语法那天一次性变成编译错误。

13 条全部出在 S156 / S157 / S158 三轮新写的 `wbtest` 里——三轮都只有一句 `fn() { … }` 去调 raising 函数。修法是给匿名函数显式标 `raise`；`outcome` 的参数类型也跟着从 `() -> Tensor raise TorchError` 放宽到 `() -> Tensor raise`（`raise TorchError` 会被当成 error 值，编译不过；`raise` 单独的 effect 标注才对得上）。

这一版真正的产出是 `scripts/check_deprecated_syntax.mjs`：`moon check` 输出里不许出现 `deprecated_syntax`，`--self-test` 用纯函数 `countDeprecated` / `deprecatedSizes` 对样例断言计数与定位。同步进 `docs/ci.md`、`.github/workflows/ci.yml`、`scripts/quality_gate.ps1`（`check_local_mirror` 的 R1 要求镜像清单与磁盘上的 `check_*.mjs` 相等，少一处就红）。

- `moon check --target native` 0 警告、rc=0
- `moon test --target all` 1239/1239（wasm / wasm-gc / js / native）
- 门禁 16 道 `rc=0`

## [0.1.314] - 2026-12-26

契约轮：把「形状越限时 ops 一律给 `TorchError`、绝不 `PanicError`」做成回归矩阵。

前四轮（0.1.310–0.1.313）修的是同一件事的不同面孔——`Int32` 里算尺寸、算完直接进 `Array::make`，每次都先在某个入口撞上 `PanicError` 才知道，因为护栏本身没有测试走过。`ops/shape_limit_contract_sprint158_wbtest.mbt` 把一个越限输入依次喂给 broadcast / pad（单轴与多轴）/ cat / concat / conv2d（`padding=2^30-1` 与 `2^31-1`）/ stack 八个入口，要求每个落在「正常返回且形状自洽」或「`TorchError`」两种结局里；`PanicError` 会让进程退出，所以这个文件跑完本身就是断言。

实测八项全部 `error`，无新缺陷——说明前四轮的修法已经把这类入口守住了。这一版的产出是**把偶然的干净变成可回归的属性**。

- `moon test --target all` 1239/1239（wasm / wasm-gc / js / native）
- 无源码改动、无新增错误消息（`docs/errors.md` 不变）
## [0.1.313] - 2026-12-26

### 修复

- **`concat` 的拼接轴用 `Int32` 相加：两块空张量拼出一个「负维度」。**
  `a.shape[d] + b.shape[d]` 是 `Int32` 加法。两块各 `2^30` 行的空张量（`numel` 为 0，
  不占内存）拼起来是 `2^31`，回绕成 `-2^31`，下游 `@core.numel` 报
  `InvalidArgument: negative dimension in shape`。

  **报错没错，诊断错了**：用户看到「负维度」，会去查形状数组里哪一维写了负数——而那个
  负数不是他写的，是加法溢出来的。真相是「拼接后的轴装不下」，与 `cat` 在 0.1.311 修的
  是同一族缺陷；`cat` 落在 `tensor/view.mbt`，`concat` 落在 `ops/index.mbt`，是另一份实现，
  当时没跟着改。

  现在先用 `Int64` 求和、判 `numel_cap`，超限抛
  `concat result needs {N} elements on axis {d}, above the {cap} limit`。

  三条特征测试（`ops/concat_broadcast_limit_sprint157_wbtest.mbt`）：`concat` 越限的首轴
  （带出 `2147483648` 且不再出现「negative dimension」）、广播把两个空张量声明成
  `[65536, 65536]`（乘积 `2^32`，拒绝来自广播那一层的 `needs 4294967296 elements`）、
  以及合法拼接（含 0 行块、按列拼）与常规广播不变。

### 文档

- `docs/errors.md` 登记 `concat result needs`，并写明它与 `cat result needs` 是同族的两份实现。

## [0.1.312] - 2026-12-26

### 修复

- **`pad` / `conv2d` 的尺寸算术在 `Int32` 里溢出，参数写个大数就能让宿主进程退出。**
  这两个入口都能用「合法输入 + 离谱参数」把输出形状放大，而放大后的宽度、缓冲长度全在
  `Int32` 里算，算完直接进 `Array::make`。

  - `pad(zeros([1,1,1]), [2147483647, 0])`：单轴和是 `2^31`，回绕成 `-2^31`，
    `numel_of` 跟着得负数，`Array::make` 的负长度立刻 `PanicError`。
  - `conv2d(zeros([1,1,1,1]), zeros([1,1,1,1]), padding=1073741823)`：`out_h` 是
    `2^31 - 1`，`n * o * out_h * out_w` 回绕成 `1`——`Array::make` 拿到一个**合法的小长度**，
    后面的坐标计算却按四十亿个位置走，越界写同样 `PanicError`。

  `PanicError` 不是 `TorchError`：调用方写了 `try` 也接不住，库把宿主的进程带走了。
  形状参数是调用方随手填的数，不该有这种权力。

  两处都把算术抬到 `Int64`，在分配之前判 `numel_cap`：
  `pad result needs {N} elements on axis {k}, above the {cap} limit` /
  `conv2d output needs {N} elements, above the {cap} limit`。

  `conv2d` 还要防**判据自己**溢出：`out_h` 单独就能到 `2^33`（`padding` 是 `Int32`），
  四个因子连乘会溢出 `Int64` 回绕成负数，`> cap` 于是为假、判据漏掉。改成逐步乘、
  越限即停。

  四条特征测试（`ops/size_overflow_sprint156_wbtest.mbt`）：`pad` 单轴回绕、`conv2d` 输出
  回绕成小缓冲、`conv2d` 判据在 `padding = 2^31 - 1` 时不漏（带出 `4294967295`）、
  以及合法 `pad` / 卷积 / 非 1 stride 的结果不变。全测 1235/1235。

### 文档

- `docs/errors.md` 登记 `pad result needs` 与 `conv2d output needs`。

## [0.1.311] - 2026-12-26

### 修复

- **`cat` 的首轴用 `Int32` 累加，4 个空块就能拼出一个「首轴 0」的张量。**
  各块首轴之和决定 `out_shape[0]`，而那个和是 `Int32`。四个 `[2^30, 0]` 加起来是 `2^32`，
  回绕成 `0`；`numel_of([0, 0])` 也是 `0`，于是缓冲区大小与回绕后的形状互相印证，
  `cat` **静默返回一个 `[0, 0]` 空张量**——调用方要的是 40 亿行。

  `[2^30, 0]` 的 `numel` 是 0（0 轴优先），实际不分配内存，所以这个输入构造起来是免费的；
  「拼出来的首轴装不下」与「本来就没东西可拼」在结果上完全一样。

  现在累加走 `Int64`，写回形状之前判一次上限：
  `total > @core.numel_cap()` → `cat result needs {N} rows in the first axis, above the {cap} limit`。
  `@core.numel` 早就能拒这种形状，但它只看 `out_shape`——拿到的已经是回绕后的值。

  三条特征测试（`tensor/cat_reshape_numel_sprint155_wbtest.mbt`）：四个 `[2^30, 0]` 必须抛且
  带出 `4294967296`；`zeros([0]).reshape([65536, 65536])` 必须抛（这条钉住 `reshape` 的行为：
  `view.mbt` 的 `numel_of` 仍是不校验的 `Int32` 累乘，挡住回绕的是 `tracked_output` 那道
  `@core.numel`，两次判据在同一条路径上前后脚站着，去掉任何一处都会漏）；合法拼接
  （`[2,3]+[1,3]`、首块首轴为 0）行为不变。

### 文档

- `docs/errors.md` 登记 `cat result needs`；`docs/limits.md` 的 `cat` 口径补上首轴上限。

## [0.1.310] - 2026-12-26

### 修复

- **`arange` 的长度从来没被上界检查，量词写错会被读成「空张量」或「十几 GB 的大分配」。**
  0.1.309 拦住了非有限的 `start` / `end` / `step`，但一条有限参数、只是**量级离谱**的区间仍能通过：
  长度由 `ceil((end - start) / step).to_int()` 得到，`to_int()` 在 `Int32` 上回绕。

  `arange(0.0, 4.0e9)` 的 `4e9` 回绕成负数，被 `if n < 0 { 0 }` 那个「空区间」分支吞成 0，
  `numel([0])` 完全合法——**上限判据拿到的是回绕之后的形状，它永远不会有话说**。反方向的回绕更糟：
  `1.0e10` 回绕成 `1410065408`，`numel` 认为形状合法，于是真的去分配十几 GB。

  现在先按 `Float` 算长度、在转 `Int32` **之前**判上限：`count_d.is_nan() || count_d.is_inf() ||
  count_d > @core.numel_cap().to_double()` → `arange range needs {N} elements, above the {cap} limit`。
  `core/shape.mbt` 新增 `pub fn numel_cap() -> Int64`，作为「形状各维乘积的上限」的单一出处。

  两条特征测试（`tensor/arange_length_sprint154_wbtest.mbt`）：`4e9` 与 `1.0e10` 都必须抛，
  且文案里带得出来那个（`Float` 表示的）长度；`Int32` 上限内的区间行为一个字都没变。

- **`check_errors` 的反向判据会被「同款文案的另一条」顶替：把新消息的登记行整行删掉，门照样 rc=0。**
  判据原来是 `doc.includes(anchor)`——锚点（最长静态片段 ≥12 字符）在**整篇文档任意位置**出现过，
  就算这条消息登记过。而要求是「**这条**消息登记过」，两者在文案共享片段时不是一回事。

  实测：新加的 `arange range needs … elements, above the … limit` 与 `ir/graph.mbt` 的
  `needs … elements, above the … limit` 共用最长片段 `elements, above the`，
  于是删掉 `arange` 那条的登记行，`ir/graph.mbt` 那张旧表格替它答了到。

  现在锚点必须和**这条消息所在的源文件**出现在同一行（`anchorVerdict`；`scanAddedLines` 从
  `+++ b/<path>` 取文件）。正向判据（`checkRow`）不受影响——它照旧要求首列逐字出现在 `paths[0]` 里。
  自检新增三条断言：只登记同款另一条 → 拒；只写文件不写锚点 → 拒；两段齐全 → 过。

  负向验证：删掉 `arange` 的登记行后 `node scripts/check_errors.mjs --since=HEAD` 从 `rc=0` 变成
  `rc=1`，且点名 `「elements, above the」（登记行要同时含锚点和源文件「tensor/create.mbt」）`。

## [0.1.309] - 2026-12-26

### 修复

- **`arange` 的 `start` / `end` 从来没被要求有限，三者任取非有限值都静默返回空张量。**
  `step` 早在 0.1.233 就被要求为正（`!(step > 0.0)` 顺带拦掉了 `NaN`），但 `start` / `end`
  一直是裸的，而 `+inf` 的 `step` 能过「正数」这一关——`inf > 0` 为真。

  三个退化输入的结果完全一样：`(end - start) / step` 得 `NaN` 或 `0`，`ceil(...).to_int()` 得 `0`，
  `Array::make(0, 0.0)` 建出长度 0 的张量，`arange` **成功返回**。

  空区间是合法答案（`arange(0.0, 0.0)` 就是 `[0]`），所以调用方拿到空张量时无法区分
  「你要的范围本来就是空的」和「你的参数根本不是数」。**一个只能被读成「没有元素」的失败，
  比抛错更难查。**

  现在三条分别拒绝，文案带上是哪一个参数：`arange start must be finite` /
  `arange end must be finite` / `arange step must be finite`。判据沿用同文件 `uniform` 的写法——
  `is_nan` / `is_inf` 而不是 `is_finite`（后者接受 `Float`）。`±inf` 不是「很长」，是「长度无法表示」。

  四条特征测试（`tensor/arange_nonfinite_sprint153_wbtest.mbt`）：非有限 `start`（两种）、非有限
  `end`（两种）、无穷 `step`、以及一条「有限边界的行为一个字节都没变」——正常区间、空区间、
  负数起点、`end < start` 四种都照旧，说明新判据只拦非有限值。

- **`docs/errors.md` 登记三条新消息**，而 `check_errors` 当场抓到第一次登记写错了形状：
  三条消息挤在一行里，反向判据把整串当成一条去源码里找，报「`tensor/create.mbt` 里找不到消息」。
  拆成三行后转绿——**门既抓「新增消息没登记」，也抓「登记的消息在源码里不存在」**。

## [0.1.308] - 2026-12-26

### 新增

- **`scripts/claim_version.mjs`：占号工具入库。** 占号这件事一直靠一份**不在仓库里**的临时脚本
  （`%TEMP%\tags.py`）。它在本仓库第一次真实撞号时救过命——`claim 0.1.306` 因为先 `git fetch`
  读了 `origin/main` 那份而当场拒掉，避免覆盖另一条线的占号。但「救过命」不等于「有保障」：
  换台机器、换个人、清一次临时目录，这套校验就没了。**只在某个人的 `%TEMP%` 里存在的保护等于没有保护。**

  `claim` 的四道远端校验：远端 `claimed` 非空且不是本次版本 → 拒；等于本次版本但线名不是本线 → 拒
  （撞号）；远端 `next` 不是本次版本 → 拒（号已过期）；本次版本不高于远端已用表最大版本 → 拒。
  本地这份表只有一个 `claimed` 槽，两条线各自看到的都是 `—`，**结构上核不出撞号，能核的只有
  `origin/main` 那份**；拿不到远端必须显式 `--offline`，输出里写 `remoteChecked: false`，不静默降级。

  `release` 按版本号降序插入已用行。旧版拿 `| 0.1.298 |` 当锚点，每个新版本都落在表中间，
  RT-1（已用表严格降序）每轮都要人再跑一把脚本重排——工具自己该做的事不该交给下一道门去发现。

  自检 15 条纯函数断言（七种 claim 判据、三种插入位置、重复登记拒、四键写入），
  声明 `mixingProbes: [['claim','0.1.999']]`；`import` 安全（`isMain` 守卫，不像旧
  `check_release_ready` 那样 import 即跑一次发布检查）。

### 修复（工具侧）

- **`check_release_ready` 的自检把「工具数量」写死成 1。** 加第二个带自检的工具（本轮的
  `claim_version.mjs`），自检立刻 `inventoryOk=false`、整门 rc=1——**清单的长度被写死在自检里**，
  于是「加一个工具」这件正常的事必须先改自检才不会误报。改为对 `TOOL_SELF_TESTS.length` 取长度；
  少一个工具仍由 `toolDropCaught` / `toolNoSelfTestCaught` 钉住。
- 三处 `inspectToolCoverage` 的注入样本显式传 `tools: ['bump_version.mjs']`，不再依赖「工具表只有一个」。

## [0.1.307] - 2026-12-26

### 新增

- **`ops/batch_norm_empty_batch_sprint151_wbtest.mbt`：空批的语义被钉成回归。** `batch_norm` 的
  `per_channel = N*H*W` 为 0 时 `sum / per_channel` 是 `0/0`，`mean_v` / `var_v` 都变成 NaN。
  这个 NaN **不会外泄**——输出缓冲本身为空，第二个循环 `while ni < n` 一次都不执行。
  行为是对的，但它是靠「缓冲为空」兜住的，不是显式的空批语义。

  三条测试：`N = 0` / `H = 0` / `W = 0` 三种退化形状都返回同形状空张量；空批 backward 后
  `gamma` / `beta` 梯度为 0、`input` 梯度为空；非空批完全不受影响（单样本单像素输出全 0）。
  四个目标（wasm / wasm-gc / js / native）各 `1222 / 1222` 通过；这三条走的是已被覆盖的空批路径，
  不改变覆盖行数。

- **`ops/norm.mbt` 就地注明这条依赖**：谁要在这里接 running stats，必须先把 `per_channel == 0`
  分出来，而不是让 NaN 在局部数组里过一趟。**没有改逻辑**——改逻辑在当前行为下不可观测，
  改了就只是把无可测差异的代码写进历史。

### 台账

- 处置 7 条存量 open（均为「已修未关」或「已确认行为正确」）：`docs/errors.md` 混合换行、
  `.csiv` 文本 LF 化后 diff 全翻转、复盘报告 CRLF、`tags.py` 锚点硬编码、`load_table` 只比形状、
  同形状写入点绕过 `cast_value`、`batch_norm` 空批 NaN。未关的仍按 minor / nit 记在台账里。

### 修复（工具侧）

- **`tags.py`（发版号申报工具，不入库）claim 前核远端。** 本轮实测第一次真撞号：本地
  `next = 0.1.306`，写入并提交，push 时远端已被另一条线占着，`docs/release-tags.md` 冲突。
  现在 claim 先 `git fetch` 读 `origin/main` 那份：远端 `claimed` 非空且不等于本次版本 → 拒；
  等于本次版本但 `line` 不是本线 → 拒；远端 `next` 不等于本次版本 → 拒；本次版本不高于
  已用表最大版本 → 拒。`release` 的插入也改为按版本号排序，不再依赖硬编码锚点。

## [0.1.306] - 2026-12-26

### 新增

- **`ops/empty_norm_wbtest.mbt` 增 1 条：空维 `log_softmax` 的反向。** `log_softmax` 的零宽维度早退分支与
  `softmax` 是同一份守卫，但此前只有前向（形状 / numel）与 `softmax` 的反向被测过，早退里那段
  `tracked_output` 的梯度闭包（`ops/activation.mbt:203`）从未执行。新用例对 `[3, 0]` 张量做
  `sum(log_softmax(t)).backward()`：损失为 0，梯度缓冲长度为 0，与 `softmax` 的既有断言对称。
- **`train/evaluate_guards_sprint69_wbtest.mbt` 增 2 条：`evaluate` 的零批拒绝。** `evaluate` 收尾用
  `total_loss / visited`、`correct / visited` 做平均，`visited == 0` 的守卫（`train/evaluate.mbt:91`）此前
  没有任何测试走到。两条路径都会到那里而不触发更早的入参校验：空数据集（一个批也没有）与
  `drop_last=true` 且批大于数据集（唯一的批被丢掉）。两条分别断言
  `InvalidArgument: evaluate visited no samples`，并对比同一批数据在 `drop_last=false` 下 `samples()=4`、
  `batches()=1`——证明拒绝来自被丢掉的批，而不是数据本身。

### 变更

- **覆盖率口径重算（含 S68q 的三条）**：测试 `1216` → **`1222`**；全仓 `7190/8698 = 82.66%` → **`7194/8698 = 82.71%`**，
  仅库包 `7137/7257 = 98.35%` → **`7141/7257 = 98.40%`**（`cmd/` 四个可执行程序不参与）。S68q 的三条是行为回归
  测试，不改变覆盖行数；覆盖增量全部来自 `log_softmax` 空维反向闭包与 `evaluate` 的 `visited == 0` 守卫。
- **`ops/` 与 `train/` 的未覆盖行只剩已登记行与非 native 配置行**：`ops/` 剩 `conv.mbt:29/39/205`、`pool.mbt:33`、
  `util.mbt:29`、`einsum.mbt:55`、`elementwise.mbt:218` 与三条 `#cfg(not(target="native"))`；`train/` 剩
  `accum.mbt:188/465`、`epoch_run.mbt:124`、`regress.mbt:274`、`confusion.mbt:195` 五条已登记行。

## [0.1.305] - 2026-12-26

### 新增

- **`check_local_mirror` 增 R10：`$skip` 表里每道门都必须在某个工作流里真跑过。** `$skip` 的理由栏
  写的是「CI 里跑」，这句话此前没有任何判据守着。R1 只保证「每个门要么在镜像清单里、要么在 `$skip` 表里」，
  所以把一门从镜像挪进 `$skip` 就合法了；若 CI 里那一步后来被删掉（或从来没加），这道门就从**所有**
  执行路径上消失，而 R1 绿、R6 绿、`check_release_ready` 的六道证据也全绿——它们核的是「门存在」
  「镜像调了 `quality_gate.ps1`」「门带了 `--self-test`」，没有一条核「正式跑在哪」。

  判据：`$skip` 的每道门，必须在某个工作流（剥 YAML 注释后）里有一行包含 `scripts/<门>.mjs`
  且**不含** `--self-test`。只有自检不算——自检证明「门自己能红」，不证明「有人拿真实产物跑过它」。
  违者进 `skippedNeverRuns`，并报出它「只在哪个工作流里跑过自检」或「任何工作流里都没有调用」。

  现状四道被豁免的门都在别处真跑：`check_bench` / `check_convbench` / `check_perf_commit` 在
  `ci.yml`，`check_release_evidence` 在 `release.yml`。**缺席和失败是两件事，前者更安静**。

### 自检

- 从 26 条增到 **30 条**：`skippedRunsOk`（合规样本不报）、`skippedSelfTestOnlyCaught`（只有自检要点名）、
  `skippedNeverRunsCaught`（哪儿都没有要点名）、`skippedCommentOnlyCaught`（注释里的调用不算真跑）。

## [0.1.304] - 2026-12-26

### 新增

- **`scripts/check_release_tags.mjs`：发版号申报表门（`release-tags@1`），第十五道门。** `docs/release-tags.md`
  是两条执行线之间**唯一**的版本号契约——谁占号、`next` 是多少、上一版发了什么，全靠它。但直到 0.1.303 为止，
  没有任何一道门读过它（`grep -l release-tags scripts/*.mjs` 只命中 `check_eol.mjs` 的一条注释）：
  表里写错、顺序乱、`next` 忘了推进、`moon.mod` 与表不一致，全都不会让任何东西变红。

### 六条判据

| 判据 | 内容 |
|---|---|
| RT-0 | `## 当前` 四键齐全、`## 已用` 至少一行 |
| RT-1 | 已用表按版本**严格降序**且无重复 |
| RT-2 | `next` == 已用最大版本 patch+1 |
| RT-3 | 占号三字段成套：`claimed` 空时 `line`/`at` 也必须空；非空时等于 `next` |
| RT-4 | 每行「线」「内容」非空，内容 ≥ 8 字 |
| RT-5 | 已用最大版本 == `moon.mod` 的 version |

RT-1 不是排版洁癖：读表的人从上往下读，第一个数据行就是「上一版」，中间插一行会让人读错上一版是什么——
S148 实际发生过（`tags.py release` 的锚点硬编码 `0.1.298`，0.1.303 那行被插到表中间、表头仍是 0.1.302），
靠人工肉眼发现、人工修。

RT-5 关的是**中间那一格**：`check_release_ready --tag` 核 tag 与 `moon.mod`，这一条核表与 `moon.mod`。
两侧各有一个门，「发了版忘了登记」才关得上——那个忘记不会让任何门变红，只会让另一条线照着旧的 `next`
再发一次同一个号。

### 接入

- `quality_gate.ps1` 门清单（25 步 → **27 步**）、`ci.yml` 的 `Release tag ledger` 步骤、`docs/ci.md` 表格行。
- 自检 16 条断言，含三条负向（顺序/`next`/`moon.mod`）在临时副本上真跑，还原后复验绿。

## [0.1.303] - 2026-12-26

### 新增

- **`scripts/check_eol.mjs` 增三条判据（EC-3/EC-4/EC-6）与一条自保判据（EC-5）。** 换行门从「判索引」
  扩到「索引 + 工作区 + 口径本身」：**EC-3** `w/mixed` 即红（索引干净但工作区是混合＝改完还没 `git add`，
  脚本此刻读的就是坏内容）；**EC-4** `.gitattributes` 必须存在且钉死 `eol=lf`；**EC-6** `.ps1` 必须带
  UTF-8 BOM。**EC-5** 是判据自己的体检：`git ls-files` 给的记录数 ≠ 解析出的条数即红——那意味着
  「0 问题」只是没看见。
- **`.gitattributes`：`* text=auto eol=lf`。** 一条规则、没有例外。它决定的是「检出语义」，不是某个文件的
  字节：没有它，一台 `core.autocrlf=true` 的机器（Windows 默认）会把全仓检出成 CRLF。

### 修复

- **换行口径完全依赖每台机器的 `core.autocrlf`。** 本机 `autocrlf=true`，于是检出全 CRLF；仓库里所有按
  `"\n"` 拼旧串的脚本（发布脚本、台账脚本、`check_eol --fix` 自己）在一份全 CRLF 的文件上一行也匹配不到，
  而且匹配不到时不报错。S142 的「tag 已打、台账没改」就是这条链的下游。
- **`.gitignore` / `docs/ci.md` / `docs/perf-commitment.md` 三个文件工作区是混合换行，而上一轮的门判绿。**
  原因很直接：门只读 `git ls-files --eol` 的 `i/`（索引），工作区那份没人看——而脚本读的恰恰是工作区。
  EC-3 补上这一格。修法是 `--fix` 后 `git add`，工作区与索引归一为 LF。
- **`parseEolListing` 认不出带属性的记录。** 正则写的是 `attr\/(\S*)[ ]*\t`，只能匹配空属性或无空格属性；
  一等仓库有了 `.gitattributes`，`attr/` 变成 `text eol=lf`（含空格），**每一条记录都匹配失败**、被
  `filter(Boolean)` 静默丢掉。实测输出：`checked: 0, problems: [], ok: true`——一整个仓库被当成没有文件，
  门报绿。改成正则吃到 tab 为止，并把「解析不许丢行」写成 EC-5 与自检断言（`parseNoDropOk`）。
- **`scripts/quality_gate.ps1` 与 `scripts/sync_s61.ps1` 缺 UTF-8 BOM。** Windows PowerShell 5.1 对无 BOM
  文件按本地代码页（简中机器是 GBK）解码，中文注释的 3 字节序列会和紧随的 `"` 拼成双字节汉字，引号消失、
  脚本直接 parse error：`Unexpected token '}'` / `The assignment expression is not valid`。**pwsh 7 下
  一样的内容完全正常**，所以只有 5.1 用户会撞上。两个文件补 BOM 后 5.1 下 `quality_gate -QualityOnly`
  25/25 通过（此前是解析期就挂）。

### 变更

- **`.csiv/` 的 CRLF 豁免取消。** 4 份历史复盘存档（S92/S93/S95/S107）在 `git add --renormalize` 时
  转为索引 LF；`git diff --ignore-cr-at-eol` 为空，正文一个字节没动。豁免原本的理由是「不该为门禁改写
  历史字节」，但那个理由保护的是「口径可以随机器变」——`eol=lf` 落地后，这条债该还而不是继续挂着。

## [0.1.302] - 2026-12-26

### 新增

- **`scripts/check_eol.mjs`：换行口径门（`eol-gate@1`）。** 同一个文件在索引里不许混合 CRLF 与裸 LF（EC-1），
  `.csiv/` 之外的文本文件在索引里必须是 LF（EC-2，`.csiv/` 历史复盘存档豁免）。`--fix` 把工作区改写为 LF，
  `git add` 由人做。

### 修复

- **`docs/errors.md` 在索引里就是混合换行**（CRLF 71 行 + 裸 LF 21 行）。后果不是排版：按行替换的脚本必须先
  选一个换行串拼旧串，混合文件里总有一半行匹配不到——2026-12-26（S142）实际踩过同类（`release-tags.md` 用
  LF 旧串替换失败，而失败发生在 `git tag` 之后）。`.csiv/iterations.jsonl` 同样混合，一并改写。
- **`rejectSelfTestMixing` 缺前置判断。** 它只看「extra 有没有出现」，不看这次到底跑不跑自检。六个旧门全都在
  `if (selfTest)` 分支里调用它，所以「调用点保证有 `--self-test`」这个隐含前提从没被验证过。新门 `check_eol`
  第一次在自检分支之外调用，`--fix` 当场被误判成「`--self-test` 不接受 `--fix`」。现在函数先问
  `args.flags.has('self-test')`，没有就直接返回——判据自足，不依赖调用点的位置。

### 说明

- 门禁判的是 `git ls-files --eol` 的 `i/`（索引）状态，**不是工作区**。本仓 `core.autocrlf=true`，工作区大量
  文件被检出成 CRLF 是 git 的正常行为——第一版读工作区，当场把 40 多个正常文件判成 EC-2。
- `--fix` 复查用字节判据、不用索引判据：索引要 `git add` 才会变，用索引复查等于永远红。
- 接入 `quality_gate.ps1`（25 步）、`ci.yml`、`docs/ci.md`；第七道证据自动纳入新门（把它的 `mixingProbes`
  删掉 → `mixingUndeclared: ["check_eol.mjs"]`、rc=1）。这是第七道发布后第一个新增的门，也是它第一次真的
  拦住「新门忘了声明」。
## [0.1.301] - 2026-12-26

### 修复

- **上一轮加的声明没人读。** 0.1.300 让每道门在自检里声明 `mixingProbes`，但第七道只扫
  `scripts/check_*.mjs`——`bump_version.mjs` 声明的 `[['--dry-run']]` 没有任何代码去执行，
  而 `mixingDeclared` 会把它漏掉、看上去一切正常。**声明了却没人执行，与没有声明等价。**
- 第七道改为「凡进 `TOOL_SELF_TESTS` 的工具与门一样报、一样试」：工具自检 stdout 收进同一张表，
  逐个 probe 真跑。两条工具侧通路实测过红（声明改成一个自己并不拒的参数 → `mixingRejected`；删掉声明 → `mixingUndeclared`）。
- 干净树 `mixingDeclared` 从 13 变 14（13 门 + `bump_version`），`mixingUndeclared` 与 `mixingRejected` 仍为空。
## [0.1.300] - 2026-12-26

### 修复

- **前六道证据都管不到「这道门到底接没接混用拒绝」。** `check_release_ready.mjs` 的清单自证
  已经核了「门在磁盘上 / 接了 argv / 带 `--self-test` / 写进文档 / CI 里真跑 / 自检自报姓名」，
  但没有一道核「`--self-test` 与其它参数混用时会不会拒」。S141 靠人工扫出两门漏网、S144 又扫出三门——
  **每加三道门就要再扫一遍人工，那不是判据，是巡查**。
- 第七道证据：每个门的 `--self-test` 输出必须带 `mixingProbes`（该门要求被拒的参数组合；空数组表示
  明确「没有混用面」），`--verify-gates` 把它们接在 `--self-test` 后面真跑一次，要求 rc≠0 **且** 文案含
  `--self-test 不接受`。字段缺失记进 `gates.mixingUndeclared`，跑不拒记进 `gates.mixingRejected`，两者都判红。
- 判据只看行为、不看代码形状：不去 grep 门里有没有写 `rejectSelfTestMixing`（那会把实现钉死成模板），
  而是让门自报、清单照它试一次。
- 13 门全部声明（含 3 门空数组），工具侧 `bump_version.mjs` 同口径声明 `--dry-run`。两条通路都实测过红：
  删掉 `check_limits` 的声明 → `mixingUndeclared` 命中；把 `judgeMixingProbe` 改成恒 false → 九门全进
  `mixingRejected`。判据本身也在自检里被测（`gateMixing.readOk` / `gateMixing.judgeOk`）。
- 顺带修掉 `check_convbench` 的一个自检脆弱点：它的 `ok` 是 `Object.entries(base).every(v === true)`，
  新增的声明数组会把整个自检判红；过滤名单补上 `mixingProbes`。**往自检输出里加字段前，先看它的 `ok` 怎么算。**
## [0.1.299] - 2026-12-26

### 修复

- **又三门在 `--self-test` 旁边还有能力参数，混用时那个参数被静默吃掉。** S141 修的是
  「与 `--self-test` 同时给出的位置参数与取值参数」，S143 修的是工具侧，但每道门**自己的旗标**
  一直没逐个核过——而旗标恰恰是「做一件事」的开关：
  - `check_formal --build --self-test` → rc=0，「顺带编译一次 Lean」没发生；
  - `check_scope --online --self-test` → rc=0，「联网核对 mooncakes 上那份公开 API」没发生
    （离线核本地 `.mbti`，在线核别人能装到的那份，两者不是一件事）；
  - `check_perf_commit --record --self-test` → rc=0，`--record` 是本门唯一会**重写基线文件**
    的动作，用户以为基线重录完了，磁盘上一个字节没动。
- 三门各接上 `rejectSelfTestMixing`，并各加一条带护栏的子进程断言
  （`FORMAL_SELFTEST_CHILD` / `SCOPE_SELFTEST_CHILD` / perf 既有的 `PERF_SELFTEST_CHILD`）：
  `--build --self-test`、`--online --self-test`、`--record --self-test` 都必须 rc≠0，
  纯 `--self-test` 必须仍绿。
- `resolveOptions` 现在把 `parseArgs` 的产物一并交出去（`args`）：混用审计要看 flags / values /
  positional 三处，只传三个布尔字段就查不全。
- 覆盖边界：只认 `--self-test` 一项的门（`check_limits` / `check_quickstart` /
  `check_local_mirror`）没有混用面；`check_release_ready` 早在 S105 起就自拒
  `--tag` / `--version` / `--verify-gates`。至此**凡有 `--self-test` 又有其它能力参数的门全部接入**。

## [0.1.298] - 2026-12-26

### 修复

- **`bump_version.mjs` 只看第一个位置参数，其余一概不看——所以 `--dryrun`（少一个连字符）
  不是试跑，是真的写盘。** 这是本仓唯一会批量改写四个文件版本号的工具，而它的参数校验只有
  一句「第一个不以 `--` 开头的参数就是版本号」：
  - `node scripts/bump_version.mjs 0.1.300 --dryrun` → 旧实现按 **dry-run 未开启**执行，
    `moon.mod` / `README.mbt.md` / `torch.mbt` / `docs/usage.md` 四处被改，rc=0；
  - `node scripts/bump_version.mjs 0.1.999 --self-test` → 自检跑完 rc=0，那个版本号一个字节
    都没被核过，而退出码 0 读起来像「这个号没问题」。
- 改为走 `scripts/lib/argv.mjs`：位置参数恰好一个，旗标只认 `--dry-run` / `--self-test`，
  未知参数一律 `argv-error@1` 退出 1；`--self-test` 与版本号或 `--dry-run` 混用由
  `rejectSelfTestMixing` 拒绝。
- 自检新增两个子进程探针（`argvOk`，`BUMP_SELFTEST_CHILD` 护栏）：`1.0.2 --dryrun` 必须被拒、
  `1.0.2 --self-test` 必须被拒。这样「拼写错误不再触发写盘」本身也是被断言钉住的行为，
  而不只是这一次改对了。

## [0.1.297] - 2026-12-26

### 修复

- **基线里多出来的后端键，本门一条判据都读不到，报告却照样 `ok: true`。** 性能门能判的后端
  写死在四处循环里（`wasm` / `native`）：PC-1 绑两份 ratio、PC-3 逐项对照 `reference[target]`、
  漂移按后端分组。名单之外的键因此不会进任何一条判据，而 `ok` 是「所有 check 都过」——
  没人读到的键不会让任何一条变红。
  基线是提交进 git 的 JSON：手改、合并冲突、或将来 `--record` 扩成三后端，都会让
  `reference` / `noise` / `reference_drift_max_ratio` 里多出一个键。这时报告照样全绿，
  读的人会以为「三个后端都核过了」，实际只核了两个，第三个后端的回归被整体静默。
- 新增 PC-0 在其余判据之前审计这三处键：名单内与 `default`（门槛对象的兜底档）之外一律判红
  并点名（`reference.cuda`、`noise.cuda`、`reference_drift_max_ratio.cuda`），文案写明
  「要么删掉它们，要么先让本门支持该后端再重新录制」。
- 后端名单收敛为一处常量 `KNOWN_TARGETS`，PC-3 的逐项循环、漂移门槛、按后端分组三处都由它
  驱动——将来真加后端时，改一处而不是改四处。
- 这条只判「多」不判「少」：缺键由 PC-2 的 `missing`（清单内哪一项没测到）与 PC-3 的逐项缺口
  各自点名，两件事不合并。
- 断言 `backendKeysAudited` 钉住四组：干净基线绿 / `reference` 加键红 / `noise` 加键红 /
  门槛对象加键红且 `default` 不误判。

## [0.1.296] - 2026-12-26

### 修复

- **`--self-test` 与其它参数混用时，参数一个都不生效，退出码却是 0。** 自检跑的是合成样本：
  不读输入、不写文件、不比基线。于是带着输入参数一起跑 `--self-test`，等于「要求被吃掉、
  自检替它通过了」：
  - `check_readme_sync --fix --self-test` → 使用者以为「已修」，磁盘上一个字节没动；
  - `check_convbench a.txt b.txt --self-test` → 以为两份都核过，一份都没读；
  - `check_coverage --self-test summary.txt` → 报的是默认门槛，那份 summary 没被读；
  - `check_errors --no-reverse --self-test` → 「关掉反向」被自检吃掉；
  - `check_bench <file> --self-test` / `check_release_evidence a.txt --self-test` 同样 rc=0。
- 新增 `lib/argv.mjs` 的 `rejectSelfTestMixing(tool, args, extra)`：把旗标、取值、位置参数
  一并查，命中即按参数错误退出，文案写明「自检只跑合成样本，不读输入也不写文件，这些参数
  一个都不会生效；请分两次运行」。`check_release_ready` 早在 S105 就按这条口径拒绝
  `--tag v0.1.999 --self-test`，本轮把同一口径铺到其余各门。
- 十三个门逐门接上并各带一条子进程断言（原先四个门静默接受混用、两门在扫全门时发现漏网）：
  `check_convbench`、`check_readme_sync`、`check_coverage`、`check_errors`、`check_bench`、
  `check_release_evidence` 新增探针，`check_release_ready` 沿用。
- 探针一律带递归护栏环境变量（`*_SELFTEST_CHILD`）：混用若没被拒，子进程会进同一个
  self-test 块再 spawn 一次。

## [0.1.295] - 2026-12-26

### 修复

- **errors 门的反向半程从「二元」变成「三档」，短消息不再只能人工核对。** 以前只有一条路：
  消息里若有一段 12 字符以上的静态文字，就用它逐字检索文档；否则计入 `reverse.hidden`，
  只印一个总数。中间那一档被漏掉了——**有两段够长、但各自都不到 12 字符**的消息
  （`op \{a} expects \{b} inputs, got \{c}` 的最长片段 `inputs, got` 只有 11）。
  - 现在按「最长两段（各 ≥4 字符）都必须出现在 `docs/errors.md`」判定：全场 629 条消息里
    有 10 条落进这一档，它们此前一条都没被核对过。
  - 剩下那档（`reverse.hiddenItems`）逐条写出「最长片段几个字符、差几个字符」，不再只报个数。
  - 顺手补掉一个更糟的口子：**没有插值的短消息**（`raise InvalidArgument("plain short")`）
    以前既没有 12 字符锚点、又因为没有 `\{` 而不算 hidden，两条路都不进——它比「报了但没核对」
    更不可见。现在它进 `hiddenItems`。
  - 自检新增 `jointOk` / `jointVerdictOk` / `hiddenCoversOk`，`midScan` 那三条样本的期望
    也随之更新（其中一条从 hidden 移到 joint）。

## [0.1.294] - 2026-12-25

### 修复

- **`docs/errors.md` 的表格行不再被静默丢弃：59 行里此前只有 52 行真正进校验。**
  `errors-gate@2` 的正向半程要求「文档里的消息能在源码里逐字找到」，但解析表格的那个函数
  只认最简单的一行写法，两种常见形态整行落空：
  - 条件列里写转义的 `\|`（`t < 0 \|\| t > 1`）——按裸 `|` 切列会把整行切错，第 4 列变成
    半个反斜杠，4 行因此从未被校验。
  - 「实现位置」写多个文件（`` `optim/plateau.mbt`、`optim/scheduler.mbt` ``）——旧正则只认
    单个路径，3 行因此从未被校验。
  这 7 行既不进正向校验、也不进计数，读起来像「文档里没有这条」。
- **修好解析后立刻抓出两条被掩盖的真错**，已改：`needs \{N} elements, above the` 的
  `N` 在源码里是小写 `\{n}`；`bce_loss targets must be in [0, 1], got …` 用省略号代替了
  插值，源码是 `got \{t}`。读者是照消息原文搜索的，`\{N}` 与 `got …` 都搜不到。
- **口径写清**：「实现位置」可以有多个文件，**首项是消息原文所在文件，必须逐字包含**；
  其余位置只要求文件存在，列进 `sameJudge` 而不判红——同判据不同文案是常态
  （`CosineAnnealingLR min_lr must be in [0, base]` 与 `plateau min_lr must be in [0, base)`）。
  另外，解析不出消息或实现位置的行现在**判红**，丢弃从静默变成可见。
- 自检新增四条断言：`escapedPipeOk` / `multiPathOk` / `checkRowOk`（四种行形态）/
  `unparsedOk`。

## [0.1.293] - 2026-12-25

### 修复

- **漂移门槛对象里，「键不在」与「键在、值写错」不再说成同一句话。**
  `reference_drift_max_ratio` 可以写成 `{"wasm": 1.12, "native": 1.10}`（可带
  `"default"`），但旧实现只要 `value[target]` 不是有限数字就一律报「对象里既没有 wasm，
  也没有 default」——于是 `{"wasm": "1.20"}`（多了一对引号）被说成缺键，读的人会去加键，
  而真问题是引号。
  - 最坏的一种是 `{"wasm": "1.20", "default": 1.10}`：字符串不进 `Number.isFinite`，旧实现
    静默退到 `default`，wasm 门槛变成 1.10。配置看着已经改了，报告里一个字都没有，而
    1.10 与 1.20 差的那一档正是「该不该剥离漂移」的边界。
  - 现在对象内部按三档说：键在且是有限数字 → 用它；键在但值不是数字 → 判红并印出那个值
    （`wasm 的值 字符串 "1.20" 不是有限数字…`），**不退回 default**；键不在 → 才退到
    `default`，`default` 自己也写错时单独说 `default`。
  - 自检新增 `driftCapShapesOk`，钉住四种形态：键在值错无 default、键在值错有 default、
    default 值错、键不在但 default 可用。`docs/perf-commitment.md` §4.10 记下这条判据。

## [0.1.292] - 2026-12-25

### 变更

- **两条执行线的写域与号归属写进仓库。** 同一夜里有两条线在这个仓库各自读
  `docs/roadmap.md` 选题，写了等价的两套 `tensor/` 测试（其中一套作废），版本号也被抢了三次。
  两次都不是能力问题：同一份仓库没有写谁写什么，也没有比「谁先上传」更早的号归属。
  - `AGENTS.md` 新增「Concurrent agent lines」：perf/gate 线拿 `scripts/**`、`.csiv/**`、
    `docs/perf-commitment.md`、`docs/perf-baseline.json`、`docs/ci.md`、`docs/release-tags.md`；
    src 线拿 `core/ tensor/ ops/ nn/ optim/ train/` 的源码与测试。`CHANGELOG.md` 与
    `docs/roadmap.md` 两边都写，各写各的节；`README.md` 只由 `bump_version.mjs` 写。
  - `docs/release-tags.md` 是号的单一事实源：**占号提交只改这一个文件、不动 `moon.mod`**，
    所以已发布版本号不变、窗口里没有门会红；跑完门禁再 bump 并 `--atomic` 推 main + tag。
    号不该被「谁先跑完门禁」丢掉，而占号只在上传那一秒做等于没占。

## [0.1.291] - 2026-12-25

### 修复

- **PC-3 不再把「本轮没测到」算进「N 项超常」**。这处修复做于 CSIV 第 75 轮
  （0.1.286），当轮门禁全绿，但发布时三次被同仓库另一条执行线抢走版本号，于是只把
  台账推上 main、代码留在分支上；本条是它终于落地。
  - 判红时原先把 `outliers`（有数据且超预算）与 `missing`（本轮无数据）相加成
    「N 项超常」，真实触发输出是 `1 项超常： wasm/matmul 128x784 @ 784x128 缺测`——
    冒号两边互相否定，而两类问题的处置方向相反：超预算要查内核回归，没测到要查这次
    为什么没产出。
  - 现在拆成两条，可判的在前、不可判的在后；`missing` 只存 `后端/项名`，定性交给
    句子统一说；顺手去掉 `join(' ')` 叠出来的双空格。
- **超预算那条的括号不再回声**。没有整机漂移时括号里印的 `rel` 就是 `it.r`，于是
  `1.50x（1.50x）` 两个数一模一样；括号是为了补一个外部参照，同值只会让人以为括号里
  是另一个量。现在印预算：`1.50x（预算 1.35x）`；有漂移时是
  「`native` 中位 1.20x 之外另有 1.50x，预算 1.35x」。
- `docs/perf-commitment.md` 新增 4.8（两类问题为何必须分开）与 4.9（括号印什么），
  `docs/ci.md` 同步。

### 变更

- `node scripts/check_perf_commit.mjs --self-test` 断言 73 → 74 条全真，新增
  `pc3MissingNotOver` / `pc3OverWording` / `pc3NoEcho` / `pc3BothSplit`；十三门与
  `quality_gate -QualityOnly` 23/23 通过。代码与测试计数不变（1216）。
- 本线曾独立完成一套等价的 `tensor/` 五行收口（`from_owned` / `from_buffer` 拒绝、
  `zero_grad_values` 的 `None` 臂、无限校验和），与 0.1.290 的
  `tensor/edges_sprint68_wbtest.mbt` 撞在同一批行上；重复的那份已放弃，只留本地分支
  `local-s68b-dup`，不入库。两条执行线读同一份 roadmap 是撞车的直接原因。

## [0.1.290] - 2026-12-25

### 新增

- **`tensor/edges_sprint68_wbtest.mbt`：张量包最后的未覆盖行（S68，3 条）**。
  - `Tensor::from_owned` 与 `Tensor::from_buffer` 对「缓冲区长度不等于形状乘积」的拒绝：
    分别报 `ShapeMismatch: data length 3 does not match shape [2, 2] (= 4)` 与
    `ShapeMismatch: buffer length 3 != numel 4`；长度正确的同一数据从两扇门都进得去。
    长度是调用方数组与按 `numel` 读它的内核之间唯一的防线，此前两处拒绝都没被走过。
  - `zero_grad_values` 在从没拿到过梯度的张量上是空操作（`grad` 仍为 `None`、不 panic）；
    有梯度的张量则保留缓冲并清零（`Some` 分支）。
  - `checksum_matches` 的无限校验和分支：`[inf, inf]` 与 `[-inf, -inf]` 各自往返成功
    （`[inf, -inf]` 的和是 `NaN`，属已覆盖的 `NaN` 分支）；把有限张量的校验和改成
    `"Infinity"` 仍报 `IoError: checksum mismatch on load: tensor is corrupted`。

### 变更

- 覆盖率：`tensor/` 只剩已登记的 `create.mbt:107`（`seed_bytes` 的补零分支，`docs/limits.md`
  早有条目，证据路径维持 100）。全仓 `7180/8695 = 82.58%` → **`7190/8698 = 82.66%`**，
  仅库包 `7127/7254 = 98.25%` → **`7137/7257 = 98.35%`**，测试 `1210` → **`1216`**（含 0.1.289 的 3 条，四目标全绿）。
- 0.1.289 的版本号已被同日另一条线（S67b：续训文档直嵌 history/plateau）占用，本轮
  S68 重放到 `origin/main` 之上并改记 0.1.290。

## [0.1.289] - 2026-12-25

### 修复

- **续训文档不该把曲线和调度器写出去再读回来**。`save` 原先用
  `@json.parse(curve.to_json_string())` 与 `@json.parse(schedule.state_json())` 把两段
  可选内容拼进同一个文档：一次没人读的序列化，加一次对本程序刚产出的字符串的解析。
  两处各带一个 `cannot embed history` / `cannot embed plateau state` 的 `catch`，而它只在
  写入端与解析端互相不认识时才可能触发——没有任何用例能到达，此前一直登记在
  `docs/limits.md` 里当作「不可达」。现在改为直接嵌入值：`History::to_json()` 与
  `ReduceLROnPlateau::state_json_value()` 返回 `Json`，`to_json_string()` / `state_json()`
  变成它们加一次 `stringify()`。往返与两条分支一起消失。
- **`_checkpoint_of` 的「缺 tensor 列表」分支与 `peek` 重复**。`load` 先调 `peek`，而 `peek`
  已经拒绝缺列表的文档，于是 `_checkpoint_of` 里那一句永远排不到。取列表的动作收进唯一的
  `document_tensors`，`peek` 与 `load` 共用；`load` 也不再为拿两半内容把同一个字符串解析
  两遍（`document_object` → `peek_in` → `_checkpoint_of(tensors)`）。
- `train/training_state.mbt` 因此**满覆盖**，`train` 包未覆盖行 9 → 6；`docs/limits.md` 两条
  与 `docs/acceptance.md` 两处「不可达」记录改为「已消除」——死代码消掉了就不必再登记它。

### 测试

- `train/training_state_sections_sprint67_wbtest.mbt`（3 条）：带曲线保存后 `history` 段与
  `to_json_string()` 的文本逐字相同、末行无 metric 时不得补 `"metric":null`；带调度器保存后
  `plateau` 段与 `state_json()` 相同、读回后 `reductions` 与 `current` 一致；两段同时在时往返
  仍成立，且 `to_json` / `state_json_value` 与旧的字符串入口逐字相等。
- `train` 包 237 → 240，全仓 1210 → 1213，四目标 × debug/release 各 1213/1213；库包覆盖率
  98.25%（7123/7250）→ 98.39%（7133/7250），全仓 82.58% → 83.58%（7186/8598），
  `check_coverage --min=60 --min-lib=97` rc=0。

## [0.1.288] - 2026-12-25

### 新增

- **`optim/guard_edges_sprint67_wbtest.mbt`：优化器构造函数与访问器的边角（S67，5 条）**。
  `optim/` 里九行未覆盖各有各的原因，本轮走了八行：
  - 余弦调度族：`CosineAnnealingLR::new(0.0)` 与 `new(NaN)` 都报
    `InvalidArgument: CosineAnnealingLR base learning rate must be positive`（正向写法
    `!(base > 0.0)`，`NaN` 也拦得住）；`WarmupCosineLR::new(0.0, …)` 报
    `WarmupCosineLR base learning rate must be positive`；`warmup=0` 报
    `WarmupCosineLR warmup must be at least 1`；`warmup=1` 的合法构造 `lr(0) == 0.1`。
  - `ReduceLROnPlateau::new`：`patience=-1` 与 `cooldown=-1` 各自点名拒绝；
    `base_lr()` 在回落之后仍是起始速率（`lr()` 变小、`base_lr()` 不变）。
  - `RMSprop::params()` 返回构造时的那两个张量本身而不是副本（通过列表写 `data[0]`
    原张量可见）。
  - `WarmupCosineLR` 经 `&LrSchedule` 的 `rate_at` 与自带 `lr` 在 `step = -1, 0, 1, 2,
    3, 5, 9` 上逐点相等（此前只有它没被 trait 分发调过）。
  - `load_state_json` 对「有 `format` 标签但缺 `base`」的文档报
    `IoError: plateau state has no numeric field base`。

### 变更

- `docs/limits.md` 新增一条结构不可达记录：`clip_grad_norm_per_param` 的
  `None => ()` 分支不可达（`grad_norms` 对无梯度参数记 `0.0`，进不了 `norm > max_norm`）。
  证据路径 100 → 101。
- 覆盖率：`optim/` 只剩上述已登记的 `sgd.mbt:223`。全仓 `7170/8695 = 82.46%` →
  **`7180/8695 = 82.58%`**，仅库包 `7117/7254 = 98.11%` → **`7127/7254 = 98.25%`**，
  测试 `1205` → **`1210`**（四个目标全绿）。

## [0.1.287] - 2026-12-25

### 新增

- **`train/epoch_nonfinite_sprint66_wbtest.mbt`：逐批交叉熵驱动的最后两臂（S66）**。
  `on_nonfinite` 共有四份驱动 × 三种策略十二个格子，到 0.1.286 已覆盖十个，剩下的是
  `train_epoch` 的默认 `Step` 与 `ZeroGrads` 两臂（0.1.222 只测了它的 `SkipBatch`）。
  构造同 S64：`1e39` → logits `inf` → `softmax` `NaN` → 梯度 `NaN`，`1 → 2` 线性层两权重
  均为 `1.0`，`batch_size=2`：
  - 默认 `Step`：`batches() == 1`、`samples() == 2`、`skipped() == 0`，权重变成 `NaN`。
  - `ZeroGrads`：`batches() == 1`、`samples() == 2`、`skipped() == 0`，权重仍为 `1.0`。
  - 有限数据上 `ZeroGrads` 是空操作：同种子（`68`）、同数据，`Step` 与 `ZeroGrads`
    两次 `train_epoch` 报告字段相等、参数逐位相同（参数差 `0.0`）。
  - 至此「同一策略在四份驱动上表现一致」这句话有了全表。

### 变更

- 覆盖率：`train/epoch_run.mbt` 只剩已登记的空批分支（`124`）。全仓
  `7168/8695 = 82.44%` → **`7170/8695 = 82.46%`**，仅库包 `7115/7254 = 98.08%` →
  **`7117/7254 = 98.11%`**，测试 `1202` → **`1205`**（四个目标全绿）。

## [0.1.286] - 2026-12-25

### 新增

- **`train/mse_accum_policy_sprint65_wbtest.mbt`：MSE 累积驱动剩下的两臂（S65）**。
  `train_epoch_mse_accum` 的 `on_nonfinite` 在 0.1.222 只固定了 `SkipBatch` 臂，默认的
  `Step` 与 `ZeroGrads` 两臂没有任何测试进入过（其余 MSE 累积测试都在有限数据上跑）。
  用 `1e39` 溢出（f32 存储饱和为 `inf`，预测、损失、梯度、梯度范数全为 `inf`），
  `batch_size=4`、`micro_batch=2`：
  - 默认 `Step`：步照走、批照算（`batches() == 1`、`samples() == 4`、`slices() == 2`、
    `skipped() == 0`），`1 - 0.5 * inf` 让权重变成 `-inf`（旧行为保留）。
  - `ZeroGrads`：同样 `batches() == 1`、`samples() == 4`、`skipped() == 0`，但零梯度乘任何
    学习率都不动权重（仍为 `1.0`）。
  - 有限数据上 `ZeroGrads` 是空操作：同种子、同数据、同批大小，`Step` 与 `ZeroGrads`
    两次运行报告字段相等、参数逐位相同（参数差 `0.0`）。

### 变更

- 覆盖率：`train/accum.mbt` 只剩已登记的 `count == 0` 空批分支（`188`、`465`）。
  全仓 `7166/8695 = 82.42%` → **`7168/8695 = 82.44%`**，仅库包 `7113/7254 = 98.06%` →
  **`7115/7254 = 98.08%`**，测试 `1199` → **`1202`**（四个目标全绿）。

## [0.1.285] - 2026-12-25

### 新增

- **`train/accum_nonfinite_sprint64_wbtest.mbt`：交叉熵累积驱动的 `on_nonfinite` 三臂（S64）**。
  `train_epoch` 与 `train_epoch_mse_accum` 的三种策略在 0.1.222 已被固定，唯独交叉熵累积驱动
  `train_epoch_accum` 只有默认的 `Step` 臂有测试经过：`SkipBatch` 与 `ZeroGrads` 两臂无人覆盖。
  输入取 `1e39`（f32 存储饱和为 `inf` → logits 为 `inf` → `softmax` 得 `NaN` → 梯度为 `NaN`），
  `batch_size=2`、`micro_batch=1`：
  - `SkipBatch`：整个逻辑批被丢——`skipped() == 1`、`batches() == 0`、`samples() == 0`、
    `loss() == 0.0`，但两个切片都已经前向过，`slices() == 2`；权重逐位保持 `1.0`；
    `to_epoch_report().skipped()` 同样为 `1`。
  - `ZeroGrads`：步照走、批照算——`batches() == 1`、`samples() == 2`、`skipped() == 0`，
    权重仍是 `1.0`（零梯度乘任何学习率都不动）。
  - 默认 `Step`：`batches() == 1`、`skipped() == 0`，权重变为 `NaN`（旧行为保留）。
  - 干净的累积 epoch（`accum_dataset` / `accum_model`）报 `skipped() == 0`、`batches() == 2`。

### 变更

- 覆盖率：`train/accum.mbt` 的 `AccumEpochReport::skipped()` 访问器与交叉熵累积驱动的
  `SkipBatch` / `ZeroGrads` 两臂收口（空批 `count == 0` 分支早已登记在 `docs/limits.md`）。
  全仓 `7160/8695 = 82.35%` → **`7166/8695 = 82.42%`**，仅库包 `7107/7254 = 97.97%` →
  **`7113/7254 = 98.06%`**，测试 `1195` → **`1199`**（四个目标全绿）。

## [0.1.284] - 2026-12-25

### 新增

- **`train/edge_sprint63_wbtest.mbt`：训练驱动的四处边角（S63）**。
  - `batches_per_epoch(n=-1)` 报 `InvalidArgument: batches_per_epoch: n must be non-negative`；
    零行仍是零个批次（`drop_last` 两种取值都比）；并对 `n = 0/1/2/3/5/9` 逐一律验
    「`batches_per_epoch` 给出的数 = `epoch_batches` 实际返回的批数」。
  - `accuracy` 对积分为整数但超过 `Int32` 的标签（`3e9`）在转换前拒绝，报
    `IndexOutOfBounds: accuracy target class … is above the Int32 range`；
    `Int32` 上限 `2147483647` 仍正常匹配，`2147483648` 被拒。标签张量要用 `I64`
    构造——`DType` 没有 `F64`，默认的 `F32` 连 `Int32` 上限本身都会舍入成 `2^31`。
  - `sweep_rate_accum` **不传 `seed`** 的分支：两次调用给出逐字段相同的表（批序回落到
    默认种子），且每次结束都把锚点参数原样交回（参数差 `0.0`）。
  - `BestWeights::restore` 对「同元素数、不同秩」的参数（`[2, 2]` 快照写入 `[4]`）
    拒绝，报 `InvalidArgument: best snapshot tensor 0 is [2, 2] but the parameter is [4]`，
    且拒绝发生在写回之前（`[4]` 仍全为 0）。

### 变更

- 覆盖率：`train/batching.mbt`、`train/metrics.mbt`、`train/sweep_accum.mbt`、
  `train/best_weights.mbt` 四个文件全部收口。全仓 `7156/8695 = 82.30%` →
  **`7160/8695 = 82.35%`**，仅库包 `7103/7254 = 97.92%` → **`7107/7254 = 97.97%`**，
  测试 `1191` → **`1195`**（四个目标全绿）。

## [0.1.283] - 2026-12-25

### 新增

- **`nn/recurrent_trait_sprint62_wbtest.mbt`：`GRUCell` 与 `LSTMCell` 经 `&Module` 的 `set_training`**。
  两个循环单元都没有 dropout、没有 running statistics，所以 `set_training` 只能是空操作——
  而空操作最容易不写测试、也最容易悄悄坏掉：每次把模型切到推理态都会调到它，一旦那里
  panic 或顺手改了点东西，只会在推理侧暴露。两条用例验证切换前后同一输入的前向逐位相同，
  `LSTMCell` 的隐藏态与细胞态两路都比（只验一个输出会漏掉另一半），切回训练态后仍不累积
  任何变化；`name()` 分别为 `GRUCell(in=3, hidden=2)` 与 `LSTMCell(in=2, hidden=3)`。

### 修复

- **文档里的测试数与覆盖率是过期的**。README 与 `docs/ci.md` 写着 `1188/1188`、
  `6999/8526 = 82.09%`（库包 `6954/7099 = 97.96%`），而 `0.1.282` 的树上实测是 `1189`
  条、`7152/8695 = 82.25%`（库包 `7099/7254 = 97.86%`）。现已改为本轮实测值
  `1191/1191`、`7156/8695 = 82.30%`（库包 `7103/7254 = 97.92%`）；`docs/acceptance.md`
  第 7 节的 `cmd/` 口径也补上第四个可执行程序 `cmd/convbench`（合计 1441 行）。
  `docs/roadmap.md` 的版本行从 `0.1.241` 改到当前版本。
- **`.mbti` 的生成头措辞随工具链版本变，用旧工具链跑 `moon info` 会把 14 个快照的首行全改掉**。
  CI 装 `latest`（`moon 0.1.20261218`），它写的首行是 `// Generated file, DON'T EDIT IT`；
  本机是 `moon 0.1.20261126`，写的是 ``// Generated using `moon info`, DON'T EDIT IT``。
  于是 `moon info` 之后 CI 的「Public interface drift」对 14 个 `pkg.generated.mbti` 全判红
  （0.1.283 第一次发版就栽在这一行，Release 与 CI 各红一次）。首行已改回 CI 的措辞，
  内容只差 0.1.283 的 `VERSION`；`docs/ci.md` 的「公开 API」一行写明了这处版本差异。

### 变更

- 覆盖率：`nn/rnn.mbt`、`nn/lstm.mbt` 收口，`nn/` 仅剩 `nn/init.mbt` 的 `None` 分支
  （已登记进 `docs/limits.md`，证据 98 → 99 条）。全仓 `7152/8695 = 82.25%` →
  **`7156/8695 = 82.30%`**，仅库包 `7099/7254 = 97.86%` → **`7103/7254 = 97.92%`**，
  测试 `1189` → **`1191`**（四个目标全绿）。

## [0.1.282] - 2026-12-25

### 修复

- **PC-5 的必检指标靠子串匹配，`log_softmax` 能冒充 `softmax`**。五个必检项
  （`matmul` / `MLP 784-128-10 train step` / `conv2d` / `softmax` / `IR execute`）一直用
  `keys.some(k => k.includes(key))` 判存在，而 metrics 里同时有 `softmax [256, 1024] dim=1`
  与 `log_softmax [256, 1024] dim=1`——后者含子串 "softmax"。把 wasm 五份输出里的 softmax
  整行删掉后，同一份输入给出两个相反判断：PC-5 `ok=true`「30 wasm / 31 native 条度量」，
  PC-2 `ok=false`「清单内 1 项本轮没测到：softmax」。而 PC-2 的兜底依赖
  `cross_backend_items`（`--record` 写的），某次重录若换掉 softmax，两个检查项会同时失守。
  现在必检指标按「行首锚 + 空格」的精确名认（`/^softmax /`），精确名不在但存在近似项时点名：
  `wasm 缺指标: softmax（只有近似项 log_softmax [256, 1024] dim=1，不是同一项）`。
- **PC-5 对「两侧不是同一批项」不置可否**：30 wasm / 31 native 只写进句子、仍判绿。现在
  条数不等也判红（`两侧条数不等：30 wasm / 31 native`），与 PC-2 的 missing 互为印证——
  PC-2 说「清单内哪一项没测到」，这里说「两侧不对称」。self-test 新增
  `requiredExactNotSubstring` / `pc5Symmetry` / `pc5CleanOk` 三条断言。

## [0.1.281] - 2026-12-25

### 修复

- **PC-2 把「域外」压成一个数字，并混掉两种相反的事实**。真实 perf 的说明是
  `清单 15 项，判定 14 项，1 项分辨率不足（…）；最差 randn 1.89x；16 项未入清单，不参与`
  ——域外 16 项比域内 15 项还多，而这一个数字同时代表两种情况：本轮 native 低于 0.5 ms
  门限、**本来就不该进域**（实测这 16 项全部如此，最慢的也只有 0.104 ms），以及够长却没
  被清单覆盖、**承诺说覆盖而实际不管它**（域缺口）。前者无害，后者是判据的漏洞，而报告
  让两者长得一模一样。

  同一文件写入侧的 `resolveItems` 早就把这件事分成三类、逐项报名字并各说原因，判定侧却
  退化成一个计数——同一份口径两个入口两套严谨度。现在域外分两类写：
  `16 项本轮 < 0.5 ms，不进判定域` 与 `N 项本轮 ≥ 0.5 ms 但不在清单内：A; B; C
  （够长却没覆盖，属域缺口，请 --record 重建或手工加入）`。self-test 新增
  `unlistedFastSplit` / `unlistedWideNamed` 两条断言。

## [0.1.280] - 2026-12-25

### 修复

- **PC-2 的「分辨率不足」项只报个数、不报名字**，把判据的盲区伪装成一个数字。清单固定
  15 项、判定 14 项时，报告只说 `1 项分辨率不足`，读者无从知道掉出判定域的是哪一项、
  值不值得管；同一行的 `missing`（本轮没测到）与 `over`（越线）却都逐项报名字。源码注释
  写的是「记为分辨率不足不判违约，但**逐项列出**」——承诺在注释里，实现只给个数。真实
  环境掉出域的那一项是 `conv2d 3x32x32 -> 8x32x32 k3`（native 中位 0.489 ms，低于
  0.5 ms 门限）。现在正常通过时写
  `1 项分辨率不足（conv2d 3x32x32 -> 8x32x32 k3）`，超过上限判红时也写出前 3 项，
  截断口径与 `missing` 一致。self-test 新增 `lowResNamed` / `lowResCapNamed` 两条断言。

## [0.1.279] - 2026-12-25

### 修复

- **PC-3 的漂移门槛写成按后端的对象时会静默失效**，把「整机慢」翻转成 30 项假红。
  0.1.278 把漂移改成按后端分别量之后，「每后端一个门槛」是最自然的下一步配置写法，
  而实现是 `d >= (baseline.reference_drift_max_ratio ?? 1.15)`——`??` 只挡
  `null`/`undefined`，挡不住类型不对：写成 `{"wasm": 1.12, "native": 1.10}` 时
  `1.40 >= {…}` 是 NaN 比较、恒 false，两个后端都不达门槛，漂移剥离整段被跳过。实测
  同一份测量：门槛写数字时报「整机慢 1.40x、不可判定」，写成对象时报「30 项超常」并
  `rc=1`，而没有任何一个字提示配置写错。现在门槛接受数字或 `{wasm, native, default}`
  对象，纯函数 `driftCapOf` 把「没给」（默认 1.15）与「给错」（返回 problem，PC-3 判红
  并说出类型）分开，不再静默换成一个更严的判据。self-test 新增 `driftCapPerBackend` /
  `driftCapUnreadable` / `driftCapOfOk` 三条断言。
- PC-3 的不判定/判红说明里逐组报出门槛值（`wasm 中位 1.40x（31 项，门槛 1.12x）`），
  原来只在整句末尾报一个全局门槛。

## [0.1.278] - 2026-12-25

### 修复

- **PC-3 的中位漂移把 wasm 与 native 混算**，把单后端退化报成「整机慢」。承诺写的是
  「同机**同目标**不出现性能回归」，而实现把 62 项塞进一个数组取中位数：wasm 31 项全
  `1.40×`、native 31 项全 `1.00×` 时，混合中位数是 `1.20×`，报告写「整机慢 20%」——
  这个数不存在于任何一个后端，真相是「wasm 后端整体退化 40%、native 没动」。它把处置
  方向也指反了：整机慢该降负载重跑，后端慢该去查那个后端。现在按后端分组算中位漂移，
  每项只跟**自己所在后端**的中位数比，报告按组写「只有 wasm 后端比录基线时慢
  （wasm 中位 `1.40×`（31 项）/ native 中位 `1.00×`（31 项，未达门槛改逐项判））」；
  两个后端都达门槛时才说「整机」。self-test 新增 `backendSplitReported` / `backendBothHigh`
  两条成对断言。

## [0.1.277] - 2026-12-25

### 修复

- **PC-3 漂移分支丢掉了逐项噪声补偿。** `0.1.276` 把「整机慢」的判据从中位漂移算起，但
  剥离漂移后的单项判据写成了固定的 `rel > 1.35`，把「阈值 = `max(1.35, 本项实测重复性)`」
  这条老口径留在了另一个分支。一台对某项抖 `1.68×` 的机器，整机慢 `20%` 时该项跑到
  `1.68×`，`rel = 1.40 > 1.35` 被判成回归——而 `1.40×` 只是它自己的抖动。现在单项预算
  同样取 `max(1.35, 该项噪声)`，越过噪声带的才判红，并写明「已按本机重复性放宽到 `1.68×`」。
  self-test 新增 `driftNoiseRelaxed` / `driftNoiseStillCaught` 两条断言成对钉住。
- `notJudged('machine-slow')` 的说明文字修正：被噪声放宽过的项相对量会大于 `1.35`，
  原句「最大单项 `1.40× ≤ 1.35×`」自相矛盾，改为「`1.40×`，其中 1 项越过理想阈值
  `1.35×`，但都落在本机实测重复性带内（最宽 `1.68×`）」。

## [0.1.276] - 2026-12-25

### 修复 — 整机慢不会只挑几个内核

PC-3 是「同机同目标不出现性能回归」。它原来靠一条拍的阈值区分「整机慢」与「单项回归」：

```
const systemic = over > 0 && checked >= 8 && over >= Math.ceil(checked * 0.5);
```

`over >= 一半`才叫整机慢。于是 62 项里 2 项超预算、其余 59 项都比基线慢 30% 时，它报
「这 2 个内核回归了」——而事实是整机慢了 30%，那 2 项只是恰好越过了 1.35 线。反过来，
整机慢 20% 只让 6 项越线时，它一个整机信号都不给，照样逐个内核报红。

这台机器上真的发生过：0.1.228 在负载 39% 时红 2 项、0.1.237 在负载 48% 时红 1 项，
两次都是降负载重采就全绿。台账里那条「PC-3 同机负载波动假红」挂了很久。

### 修法：先量整机漂移，再判单项

| 步骤 | 说明 |
| --- | --- |
| 算 `drift` | 所有可判项 `r = 本次 / 基线` 的**中位数** |
| 门槛 | `drift ≥ reference_drift_max_ratio`（默认 1.15）**且**可判项 ≥ 8 |
| 剥离 | 只看 `r / drift > 1.35` 的项 |
| 一项都没有 | `notJudged('machine-slow')` —— 不判绿，不判红 |
| 有 | 照常判红，并写「整机漂移 X 之外另有 Y」 |

**整机慢不会只挑几个内核**，这个信号在「几乎所有项一起变慢」里，也就是中位数里，
不在「越过某条线的项占了多大比例」里。

为什么不判绿：整机慢也可能掩盖**全线退化**（所有内核都慢 20%），那与整机慢在数学上
不可分。结论只能是「不判定」，`reason: 'machine-slow'`，指向 §4 的 A/B。

为什么要有 8 项下限：2~3 项时中位数没有意义——「1 项慢 50%、1 项没变」的中位数是 1.25，
会被读成「整机慢 25%」，于是把那一项真回归判成不可判定。这是自检第一次跑就踩到的：
把新判据加上去，四条老断言（`regressionCaught`、`allSlowCaught`、`noiseCapCaught`、
`systemicReported`）同时变红，因为它们用的 fixture 只有 1~2 项。

### 验证

三条场景，同一批 bench 文件、改前改后各跑一次真命令：

| 场景 | 改前 | 改后 |
| --- | --- | --- |
| 整机慢 30%，2 项 1.45× | `rc=1`，报 2 项「超预算」← 假红 | `rc=0`，`notJudged('machine-slow')`，最大相对 **1.12×** |
| 整机慢 30%，1 项真 2.60× | `rc=1`，报 1 项 | `rc=1`，同一项，并注明「整机漂移 1.30× 之外另有 **2.00×**」 |
| 负载正常，2 项 1.45× | `rc=1`，报 2 项 | `rc=1`，报 2 项 —— **逐字一致，未误伤** |

当日真实 62 项：中位 0.83×（wasm）/ 0.86×（native），远低于 1.15×，走原逻辑，
PC-3 照旧全绿——新判据只在整机真的变慢时接管。

自检新增 5 条断言，全 `true`：

| 断言 | 钉住什么 |
| --- | --- |
| `driftNotJudged` | 28 项全 1.30× → `skipped` 且 `reason='machine-slow'` |
| `driftOutlierCaught` | 整机 1.30× + 1 项 2.60× → 仍判红，且 detail 含「之外另有」 |
| `driftQuietOk` | 全 1.0× → 照常判绿，新规则不误伤日常 |
| `driftNeedsSamples` | 2 项、其中 1 项 1.5× → 必须判红（样本不足不许下漂移结论） |
| `medianValueOk` | 奇数/偶数/空数组/含 null 四种输入的纯函数行为 |

`systemic` 那条旧分支随之删除：`items >= 8` 且过半项超预算时，中位漂移必然 ≥ 1.35 >
门槛，走的一定是漂移分支——留着它只会让「整机慢」出现两种相反的结论（一个判红、
一个不判定）。

## [0.1.275] - 2026-12-25

### 修复 — 归档报的是字节数，不是姓名

每轮收尾会把这轮的复盘报告从 `.csiv/复盘报告.md` 复制成 `.csiv/复盘报告-SXX.md` 留档。
本轮发现 2026-12-25 这一天的归档**放错了一格**：

```
$ head -1 .csiv/复盘报告-S124.md
# 事后复盘报告 · S126          ← 文件名说 S124，内容说 S126

$ ls .csiv/复盘报告-S126.md
ls: cannot access ...: No such file or directory   ← S126 自己的归档从未生成
```

而那一轮结束时终端上打的是 `archived 104541 bytes`，看着完全成功。

### 根因：脚本是 sed 派生的，文件名常量大写

归档脚本每轮由上一轮的脚本派生：

```
$ sed "s/s124/s126/g" s124_append.py > s126_append.py
```

但路径常量写的是 `"复盘报告-S124.md"`（大写 S）。`s124` 这个 pattern 只命中了临时
文件名 `s124_treat.md`，**大写 `S124` 一个字符都没替到**。于是 S126 的复盘继续写进
S124 的格子，覆盖掉 S124 的归档，同时 S126 的格子永远空着。

`archived <bytes>` 这句"证据"没错——它确实写了 104541 字节；错的是它只说写成功，
不说写给了谁。

### 修法：文件名是索引，首行是内容自述，两者必须互相承认

| 改动 | 说明 |
| --- | --- |
| 新增纯函数 `ledgerArchiveProblems(entries)` | 文件名里的 `S\d+` 必须出现在首行；首行没有任务号也报 |
| `checkReleaseReady` 接入 | 读 `.csiv/复盘报告-S*.md` 首行，落 `problems` 与 `facts.ledgerArchives` |
| 没有 `.csiv` 目录时跳过 | 发布包与 shallow clone 里没有台账，不把「没目录」判成「归档错了」 |

判据不靠时间戳（rebase 会打乱提交时间）、不靠文件大小（同一天两轮复盘只差 1 KB），
只靠内容自己说它是谁——这样即使归档脚本再被写错一次，格子错位也会在发布门前红。

### 数据修复

| 文件 | 修复前 | 修复后 |
| --- | --- | --- |
| `.csiv/复盘报告-S124.md` | 104541 B，首行 `· S126` | 103518 B，首行 `· S124`（取自 `35c4210`，即 S124 台账提交） |
| `.csiv/复盘报告-S126.md` | 不存在 | 104541 B，首行 `· S126`（复制自本轮 `复盘报告.md`） |
| `.csiv/复盘报告-S120.md` | 首行 `· torch.mbt`（无任务号） | 首行 `· S120`，101203 → 101198 B（仅首行，`git diff` 1 行） |

### 验证

`check_release_ready.mjs` 自检新增 4 条断言，全 `true`：

| 断言 | 钉住什么 |
| --- | --- |
| `mismatchCaught` | 喂 `S124.md` + 首行 `· S126` → 1 条，且点名两个任务号 |
| `untitledCaught` | 首行 `· torch.mbt` → 报「没有任务号」，不静默放过 |
| `matchQuiet` | 四对正确配对（含不带任务号的 `复盘报告.md`）→ 0 条，防「全报红」也能让上面变绿 |
| `live` | 真读磁盘 34 个归档 → 0 条不一致（行为证据，不只是喂对了纯函数） |

端到端（真命令行，同一份磁盘数据）：

| 场景 | 结果 |
| --- | --- |
| 人为把 S126 内容塞回 S124 格子 | `rc=1`，`复盘报告-S124.md：文件名是 S124，内容自称 S126——归档把别人的内容放进了这个格子` |
| 恢复后 | `rc=0`，`ledgerArchives {count: 34, mismatched: 0}` |

十三门 `--self-test` 全 rc=0；库代码零改动，测试规模与性能数值不变。

## [0.1.274] - 2026-12-25

### 修复 — 空取值不是「没传」，是没法核的值

共享解析器 `scripts/lib/argv.mjs` 只拒「缺值」（`--tag` 后面跟 `--xxx` 或结束），
不拒「空值」。`--k=` 传进来的是空串而不是 `undefined`，于是每个门都当成
「调用方明确给了取值」放行：

```
$ node scripts/check_release_ready.mjs --version=
rc=0
ok true   expectedVersion ""            ← 核了一个不存在的版本，门照绿

$ node scripts/check_release_ready.mjs --tag=
rc=0
ok true   tag ""                        ← 核了一个不存在的 tag，门照绿

$ node scripts/check_coverage.mjs --min=
rc=0
"min": 0                                ← 覆盖率门槛归零

$ node scripts/check_errors.mjs --since=
rc=0
reverse: {base: "", checked: 0, ok: true }   ← 反向错误门一条不查
```

四道门、四种后果，同一个根因：**空串在下游被读成「那个值就是空」，而空值和
「没传」在判定逻辑里走了同一条短路。** 后果最轻的也是把一次检查变成一次空转，
最重的（`--min=0`、`--since=`）是把门禁本身关掉还报绿。

### 修法

一处修、九门受益：

| 改动 | 说明 |
| --- | --- |
| `parseArgs` 新增空值拒绝 | `--k=` 与 `--k ""` 都报 `--k 的取值为空`，`argv-error@1` 退出 1 |
| `value.trim() === ''` | 纯空白串同样算空：`--tag "   "` 不是「一个叫空格的 tag」 |
| `checkReleaseReady` 判定层 | `version !== null` 代替真值判断，直接调库传空串也不再被当成「没要求核」 |

判定层那一条是纵深防御：命令行已经挡了，但函数是导出的，别人直接调时不该再犯同一个错。

### 验证

`check_release_ready.mjs` 自检新增 2 条断言（含一组反向对照），全 `true`：

| 断言 | 钉住什么 |
| --- | --- |
| `emptyValueRejected` | `--tag=` / `--version=` / `--tag "   "` 三条都 rc=1 且 detail 点名参数与「取值为空」 |
| `nonEmptyStillPasses` | `--tag=v0.0.1` 仍然走「版本不一致」而不是被新规则误伤——否则「全拒了」也能让上一条变绿 |

端到端（真命令行）：

| 命令 | 改前 | 改后 |
| --- | --- | --- |
| `check_release_ready --tag=` | rc=0，`tag ""` | rc=1，`--tag 的取值为空` |
| `check_release_ready --version=` | rc=0，`expectedVersion ""` | rc=1，`--version 的取值为空` |
| `check_coverage --min=` | rc=0，`"min": 0` | rc=1，`--min 的取值为空` |
| `check_errors --since=` | rc=0，`checked 0` 报 ok | rc=1，`--since 的取值为空` |

十三门 `--self-test` 全 rc=0；正常路径（`--tag v0.1.273 --version 0.1.273`、
`--min=60 --min-lib=97`）不受影响。

## [0.1.273] - 2026-12-25

### 修复 — 判定域变了，只在终端说是不够的

`--record` 重录基线时，清单的增减只写到 stderr：

```
$ node scripts/check_perf_commit.mjs --record --items=auto --wasm …(5 份) --native …(5 份) \
    --mem … --baseline /tmp/prev.json > /tmp/stdout.json 2> /tmp/stderr.txt
rec_rc=0
stderr: 基线清单 14 项（较上次 +0 新增 / -1 移除）：- conv2d 3x32x32 -> 8x32x32 k3。
        判定域已变，承诺覆盖的项数随之变化，请同步 docs/perf-commitment.md

$ 把 stdout 单独归档 —— 它就是被写进 docs/perf-baseline.json 的那份
keys: [schema, generated, sampling, samples, env, …, cross_backend_items, …]
items: 14
域变更字段: 无
```

stderr 只有当场的人看得见。而基线是被提交进 git、被归档、被下一个人（或下一轮的
自己）读的那份东西——**域变了却只在终端留痕，等于让「承诺覆盖哪些项」变成一次
不可追的决定**。基线文件里只剩一个 14 项的数组，没人说得清 `conv2d` 是何时、
因为什么离开判定域的。

### 修法

差异先成为结构，再渲染成一句话给终端：

| 改动 | 说明 |
| --- | --- |
| `itemsDiff(prevItems, nextItems, extra)` | 纯函数，返回 `{first, prev_count, count, added, removed, …}` |
| `describeItemsDiff` | 改为基于 `itemsDiff` 渲染，字符串口径不变 |
| `resolveItems` 三个返回点 | 都带 `diff`；沿用档另带 `unlisted` / `below` / `missing` |
| 基线新增 `cross_backend_items_diff` | `--record` 写进基线本身，随 git 一起留痕 |

沿用清单时域的名义没变，但三类偏差（够慢却不在内 / 在内却够快 / 在内却没测到）
正是「下一次该不该动清单」的唯一证据，所以一并写进 `diff`。

`perf-baseline@1` 的 schema 没升：这个字段对判定完全无影响（判定只读
`cross_backend_items`），而 schema 版本表达的是「读方必须理解的结构」，不是变更戳。

### 验证

自检新增 6 条断言，全 `true`：`diffRecordsRemoval`、`autoDiffWired`、`carryDiff`、
`firstTimeFlags`、`diffQuietWhenSame`、`noteMatchesDiff`。

端到端（真命令行，临时基线）：

| 场景 | 基线里的 `cross_backend_items_diff` |
| --- | --- |
| `--items=auto`（清单 15 → 14） | `{first:false, prev_count:15, count:14, added:[], removed:["conv2d …"], mode:"auto"}` |
| 默认沿用（carry） | `{mode:"carry", unlisted:[], below:["conv2d …"], missing:[]}`，清单仍 15 项 |
| 判定路径（`--profile=reference`） | 改前改后逐项一致，`ok` 全等——判定逻辑一个字没动 |

## [0.1.272] - 2026-12-25

### 修复 — 「不判定」要说不判定的理由，不能只报个编号

`check_perf_commit.mjs` 报告顶层的 `notJudged` 原来只有一个 id 数组：

```
$ node scripts/check_perf_commit.mjs --profile=reference … --host-cpu "AMD Ryzen 9 7950X 16-Core Processor" --host-cores 32
ok true   notJudged ["PC-3"]
   PC-3 detail: skipped：非参考机：cpu 基线 12th Gen Intel(R) Core(TM) i5-12600KF / 本机 AMD Ryzen 9 7950X …

$ node scripts/check_perf_commit.mjs --profile=ci …
ok true   notJudged ["PC-3"]
   PC-3 detail: skipped：ci 档不与参考机基线比绝对值（只在参考机跑 --profile=reference）
```

两种完全不同的情况，顶层长得一模一样。原因只在下层的 `detail` 中文句子里，
而 `perf-commit.json` 经常被单独归档（发布证据、issue 附件）——那时读的人看到
`["PC-3"]`，分不清「ci 档本来就不判绝对值」（无事）和「这台机器不是参考机」
（要换机重跑）。**结论有了，理由留在下一层。**

### 修法

`notJudged` 变成 `[{id, reason, detail}]`，`reason` 是机器可读的枚举而不是从中文里猜：

| 改动 | 说明 |
| --- | --- |
| `add(id, name, ok, detail, reason)` | 跳过项自带 `reason` 并返回句柄 |
| `NOT_JUDGED_REASONS = ['host-mismatch', 'ci-profile']` | 白名单，`unspecified` 不在其中 |
| `collectNotJudged(checks)` | 缺 `reason` 的落成 `'unspecified'`，不静默省略字段 |
| `schema: perf-commit@1 → @2` | 结构变了，schema 跟着变 |

`unspecified` 不是兜底而是**报警**：新增一条跳过分支却忘了写 `reason`，报告里会出现
`unspecified`，自检断言把它当缺陷报出来。少了这一步，以后的跳过分支会继续悄悄混进
`notJudged`，规则只在文档里，不在门里。

### 验证

自检新增 4 条断言，全部 `true`：`ciProfileNotJudged`、`reasonsDistinguishable`、
`unspecifiedSurfaced`、`reasonWhitelistHonest`、`notJudgedCarriesDetail`。

端到端三档（真命令行）：

| 场景 | `notJudged` |
| --- | --- |
| 冒充他机 + `reference` | `[{"id":"PC-3","reason":"host-mismatch"}]`，detail 写明两边指纹 |
| `--profile=ci` | `[{"id":"PC-3","reason":"ci-profile"}]` |
| 真参考机 + 单份样本 | `[]`，红 1 项「采样数不一致」（与改动前的脚本逐项一致） |

## [0.1.271] - 2026-12-25

### 修复 — tag 在 HEAD 的历史上，不等于 tag 就是 HEAD

`release.yml` 的四个 job 全都 `ref: <tag>`：CI 构建的是 **tag 那份代码**。
本地 `moon publish` 发的是 **磁盘上的代码**。而发布门只查 `tagIsAncestor`（tag 在 HEAD 历史上）：

```
$ git log --oneline v0.1.270..HEAD
acc0cab docs: vcs 判据要写清 tag 之后不许有源码提交     ← 源码（文档）提交
3d53c20 ledger: S122 / 0.1.270 复盘与处置              ← 台账提交

$ node scripts/check_release_ready.mjs --tag v0.1.270 --version 0.1.270
rr_rc=0
ok True   problems []
vcs: { dirty: [], dirtyProcess: [], tagExists: true, tagIsAncestor: true }
```

门全绿。可 tag 之后明明有一个改了 `docs/ci.md` 的提交——**本地发出去的会是这份新文档，
CI 从 tag 构建的是旧文档**，两条路发出两份不同的东西。

这条判据的形状是「tag 是不是祖先」。它回答不了「要发的和要构建的是不是同一份」——
tag 可以既是祖先，又落后三个提交。

### 修法

同一条口径（S121 已为「工作区干净」建立），现在也用到「tag 之后还有没有提交」上：
**只数非 `.csiv` 的提交**。过程台账不在 `moon publish` 的包里，不该替发布门做决定。

| 改动 | 说明 |
| --- | --- |
| `readVcs` 新增 `commitsAfter` / `commitsAfterAny` | `git rev-list --count <tag>..HEAD -- ':(exclude).csiv'` 与不排除的两个数 |
| `inspectVcs` 接受 `commitsAfter` | `> 0` 即报：两条路会发出两份不同的东西 |
| 报告新增 `commitsAfterProcessOnly` | tag 之后只有台账提交时放行，但必须写出来 |

### 证据

| 场景 | 结果 |
| --- | --- |
| tag 之后有 1 个源码提交（修复前） | `ok=true`、`problems []` |
| 同上（修复后） | `ok=false`，点名「tag 之后还有 1 个源码提交」 |
| tag 之后只有台账提交 | 放行，`commitsAfterProcessOnly=true` |
| `--self-test` | 新增 `behindCaught` / `behindQuiet` / `wiredBehindCaught` / `wiredBehindProcessOnly` 全 true |

## [0.1.270] - 2026-12-25

### 修复 — 打印也算一步的话，步数就是假的

```
$ pwsh -NoProfile -File ./scripts/quality_gate.ps1 -QualityOnly
...
PASS moon version --all
passed steps: 24
failed steps: 0
```

`moon version --all` 的退出码恒为 0，块体里没有任何断言——它只是把工具链版本印出来给人看。
但它被包在 `Invoke-Step` 里，于是进了 `$script:Passes`：**一步什么都没验，分子分母同时多了一**。

判据的问题在于「什么算一步」被实现成了「有没有被 `Invoke-Step` 包起来」，
而不是「这一步有没有可能失败」。汇总行是个数字，数字的含义由这个定义决定；
定义错了，`24` 就不再是证据。

### 修法

| 改动 | 说明 |
| --- | --- |
| `moon version --all` 移出 `Invoke-Step` | 改为 `==> toolchain (info only, not a step)` 后直接打印 |
| 汇总行改为 `passed steps: N / N` | 分母 = 通过 + 失败，不再是凭空数出来的单个数 |
| 新增镜像规则 **R9** `nonAssertingSteps()` | 抽出所有 `Invoke-Step` 块，块体里必须至少有一个会红的命令（`--check` / `--exit-code` / `--deny-warn` / `node "scripts/` / `--verify-gates` / `--self-test` / `moon test` / `coverage` / `git diff`） |
| `local-mirror-selftest` 升 **@6** | 新增 `nonAssertingCaught`、`liveNonAsserting`、`liveStepCount ≥ 8` 三条断言 |

### 证据

| 场景 | 结果 |
| --- | --- |
| 修复前 | `PASS moon version --all`、`passed steps: 24` |
| 修复后 | `==> toolchain (info only, not a step)`、`passed steps: 23 / 23`、`failed steps: 0`、rc=0 |
| 把旧写法临时放回 | `patched_rc=1`，stderr 点名「moon version --all」 |
| 恢复后 | `restored_rc=0` |

## [0.1.269] - 2026-12-25

### 修复 — 「工作区干净」管到了不该管的文件

SKILL 的硬规则要求：每发现一个问题，立刻向 `.csiv/issues.jsonl` 追加一行，禁止只在对话里说。
发布门的要求是：`--tag` 时工作区必须干净。两条都对，**但它们每次发布前必然对撞**：

```
$ git status --porcelain -uno
 M .csiv/issues.jsonl

$ node scripts/check_release_ready.mjs --tag v0.1.268 --version 0.1.268
rr_rc=1
problems: 工作区有未提交改动（ M .csiv/issues.jsonl）：moon publish 发的是磁盘上的代码，tag 指的是 commit，两者不是同一份
```

于是每轮固定两步：先提一次台账让门变绿 → 发布 → RETRO 再提第二次。S117 首次撞上，S120 同样命中
（源码 `e559b18` 之后必须先做 `5a2abda` 这次纯台账提交，`--tag` 才转绿）。

问题在口径：`inspectVcs` 只看 `dirty.length > 0`，不区分「要发的代码改了」与「过程台账写了」。
`moon publish` 的包只含 `moon.mod` / `*.mbt` / `*.mbti` 等源码，`.csiv/` 一份都没有。

更坏的是它反过来改写工作流：**为了让门变绿而提交**。而下一次真有人把代码改动和台账混在一次提交里，
这道门也看不出来——它只数行数，不看是什么文件。

### 修法

| 改动 | 说明 |
| --- | --- |
| 新增 `PROCESS_PREFIXES = ['.csiv/']` + `splitProcessDirty` | 把 porcelain 行分成 `code`（要发的）与 `process`（过程台账） |
| `porcelainPath` | 改名行取箭头右边、去引号、统一斜杠 |
| `inspectVcs` 接受 `dirtyProcess` | 只对 `dirty` 报问题；`readVcs` 的 `dirty` 只剩代码部分 |
| 报告新增 `vcsProcessOnly` | 只脏台账时为 true——**放行但必须看得见**，不把 `.csiv` 的改动藏进一个「绿」里 |

### 证据

| 场景 | 结果 |
| --- | --- |
| 只脏 `.csiv/issues.jsonl`（修复前） | `rr_rc=1`，红项就是它 |
| 只脏 `.csiv/issues.jsonl`（修复后） | 通过，`vcsProcessOnly=true`，`vcs.dirtyProcess` 带出该行 |
| 代码脏 + 台账脏 | 仍 `ok=false`，problems 只点名代码，不点名 `.csiv` |
| `--self-test` | 新增 `processOnlyOk` / `bothCaught` / `splitCorrect` / `splitPath` / `wiredProcessOnlyReleased` / `wiredProcessNoSlip` 六条全 true |

## [0.1.268] - 2026-12-25

### 修复 — 机器名就在手边，代码写的是 `?? 'unknown'`

PC-3 比的是「某台机器上的绝对耗时」，基线的 `env` 就是那把尺子的刻度。录一份不传参的：

```
$ node scripts/check_perf_commit.mjs --record --wasm=… --native=… --mem=memcheck.txt
record_nocpu_rc=0
env_cpu 'unknown'   cores 0   os 'win32'
```

同一台机器上，型号与核数一直问得到：

```
$ node -e "console.log(require('os').cpus()[0].model)"
12th Gen Intel(R) Core(TM) i5-12600KF
$ node -e "console.log(require('os').cpus().length)"
16
```

最锋利的一点：**同一个文件里，判定侧的 `hostFingerprint` 早就真去问 `os.cpus()`，
录制侧写的是 `cpu: opt('cpu') ?? 'unknown'` / `cores: opt_.cores`。不是不会问，是只在一边问了。**

而 `unknown` 与 `0` 在 `describeHostMismatch` 里的处置是「比不出来，照判」——
基线不记「跟谁比」，判定就按默认判；换台机器跑 reference 档，CPU 差异会被算成代码回归。

### 修法

| 改动 | 说明 |
| --- | --- |
| `hostFingerprint` 支持注入 `cpus` | 好让自检造出「这台机器报不出型号」的情形 |
| override 只在真的给了值时才生效 | 空白串与 `0` 都算没给，否则 `--cpu=" "` / `--cores=0` 会把探测值顶掉，指纹又变回「不知道」 |
| `--record` 的 `env` 改用同一套 `hostFingerprint` | 录制侧与判定侧从此用同一个提问方式 |
| 新增 `recordNeedsCpu(host)` | `--record` 时若 cpu 仍是 `unknown` → 退出 2、`error: record-needs-cpu` |

### 证据

| 场景 | 结果 |
| --- | --- |
| 修复前（不传参） | `env_cpu 'unknown'`、`cores 0` |
| 修复后（不传参） | `12th Gen Intel(R) Core(TM) i5-12600KF`、`cores 16`、rc=0 |
| `--cpu=9900K --cores=4` | `9900K` / `4`（显式仍生效） |
| `--cpu="   "` | 落到探测值（空白被忽略） |
| `--profile=ci` 判定 | rc=0（不假红） |
| 自检 | 新增 `recordCpuProbed` / `recordCoresProbed` / `blankCpuIgnored` / `blankCoresIgnored` / `overrideRespected` / `noCpuBoundary` / `cpuBoundaryPassed` 七条全 true |

## [0.1.267] - 2026-12-25

### 修复 — `--record` 不看你站在哪一档

性能承诺门有两档：`--profile=reference`（在参考机上比绝对耗时）与 `--profile=ci`
（**不与参考机基线比绝对值**，PC-3 直接 skip）。可 `--record` 分支从不看 profile：

```
$ node scripts/check_perf_commit.mjs --record --profile=ci \
    --wasm=bench-wasm.txt,w2.txt,w3.txt \
    --native=bench-native.txt,n2.txt,n3.txt \
    --mem=memcheck.txt --baseline=/tmp/ci_base.json
record_ci_rc=0
stderr: 基线清单首次固化 14 项：…

产物：schema perf-baseline@1、env.cpu 'unknown'、samples 3、items 14
```

参考机基线是 `cpu '12th Gen Intel(R) Core(TM) i5-12600KF'`、`samples 5`、`items 15`。

**一份语义上「不该比绝对值」的测量，被原样写成了「要跟谁比」的那把尺子。**
配合 `> docs/perf-baseline.json` 重定向，整条命令合法、rc=0、零警告。

后果链尤其阴：`env.cpu` 默认落成 `'unknown'` → `describeHostMismatch` 比不出来返回 null
→ PC-3 在参考机上**不再 skip，而是照判**（`hostUnknownJudged` 就是这条用例）——
拿 CI runner 的绝对耗时去比参考机的绝对耗时。判据一个字都没改，尺子被换了。

### 修法

`--record` 与 `--profile=ci` 同时出现 → 退出 2、`error: record-not-in-ci`，理由写进 stderr。
检查放在读任何文件之前，因此在 CI 的 quality 作业里也能验证。

自检新增探针 `recordInCi`（子进程跑 `--record --profile=ci`，必须 rc=2 且带
`record-not-in-ci`），输出新增 `recordInCiRejected`。

### 证据

| 方向 | 结果 |
| --- | --- |
| 修复前 | `--record --profile=ci` rc=**0**，产出 `env.cpu 'unknown'`、`items 14` 的基线 |
| 修复后 | 同一命令 rc=**2**，stderr 点名「一份不该比绝对值的测量，会被写成要跟谁比的那把尺子」 |
| 不假红 | `--record`（reference 档）rc=0、`samples 3`、`items 15`（沿用旧清单）；`--profile=ci` 判定 rc=0 |
| 自检 | `perf-commit-selftest@1` 全 true，`recordInCiRejected:true`、`argv.recordInCi:2` |

## [0.1.266] - 2026-12-25

### 修复 — 证据不是空的，不等于证据是证据

上一轮把 `|| true` 从发布证据上摘掉了，并加了一步 `Assert evidence is real`。这一步只做两件事：

```
test -s bench-wasm.txt
test "$(wc -l < "$f")" -ge 5
```

实测这两条挡不住任何东西：

```
$ printf "line1\nline2\nline3\nline4\nline5\n" > fake_evidence.txt
$ test -s fake_evidence.txt && test "$(wc -l < fake_evidence.txt)" -ge 5
→ rc=0（通过）
$ grep -l "MTorch benchmark" fake_evidence.txt
→ rc=1（它根本不是基准输出）
```

五行的报错堆栈、五行的 `Aborted`、五行被 `head -5` 截断的日志，全部合格。
**「文件不是空的」不是「文件是证据」**——判据必须说出它期待的形貌。

### 修法：第十三道门 `check_release_evidence.mjs`

| 判据 | 内容 |
| --- | --- |
| E1 | 文件名必须对上已登记的形貌（`bench*` / `memcheck*`）；没登记的类型直接红——新证据要先写清「它该长什么样」 |
| E2 | 标题行必须是该证据自己的标题（`MTorch benchmark` / `MTorch memory probe`） |
| E3 | 必须出现计量单位：bench ≥ 8 行 `ms/iter` + ≥ 1 个 `ratio: N.NNx`；memcheck ≥ 6 个 `MiB` |
| E4 | 不许出现失败标记（`panicked` / `Traceback` / `error[E…]` / 行首 `Error:` / `unreachable executed`） |

`release.yml` 的 `Assert evidence is real` 改为调这道门；`quality_gate.ps1` 的 `$skip`
加一条（本地没有 bench/memcheck 产物）；`ci.yml` 加 `Release evidence shape` 跑自检。
零个证据文件不算通过——零个文件报绿，就是把「什么都没查」写成「全部成立」。

### 证据

真实产物：`ok:true`、3 份全过（bench 51 行非空 ×2、memcheck 19）、rc=0。

RED（真 bench 与五行垃圾混跑）：rc=1，垃圾被四条判据同时点名（行数、标题、`ms/iter`、`ratio`）。

自检 `release-evidence-selftest@1` 八条断言全 true。接入时**清单自己先红了**——
`check_release_ready` 当场指出新门既没进 `docs/ci.md` 脚本表、也没在 `ci.yml` 跑自检（`count:13`）；
补齐后 `ok:true`。镜像门 `gates {disk:13, mirror:9, skipped:4}`、`ok:true`。

## [0.1.265] - 2026-12-25

### 修复 — 证据不许失败，就等于没有证据

`release` job 要把三份文件挂到 GitHub Release 上，作为「这一版真的跑过基准」的证据：

```
$ grep -n "|| true" .github/workflows/release.yml
83:  moon run --release cmd/bench > bench-wasm.txt 2>&1 || true
84:  moon run --target native --release cmd/bench > bench-native.txt 2>&1 || true
87:  run: moon run --target native cmd/memcheck > memcheck.txt 2>&1 || true
```

三条命令全被 `|| true` 兜住。于是 bench 编译失败时，`bench-wasm.txt` 里躺着的是一段报错
文本，这一步**照样是绿的**，紧接着 `gh release create` 就把这份「证据」原样传上去了。
而且全程没有任何一步去看文件里是什么——文件在，就算证据在。

这与前几轮是同一族缺陷，只是这次被兜住的不是门，是**门赖以判定的那份输入**：
0.1.261 镜子里漏了 5 道门、0.1.262 CI 里只有一行注释、0.1.264 发布链路少跑 11 道自检，
**0.1.265 是「门跑了，但它的输入可以不成立」。**

### 修法

| 改动 | 说明 |
| --- | --- |
| 新增 R8 `evidenceNeverFails()` | 被 `gh release create` 归档的文件，其 `> file` 生产行不许带 `|| true`；且必须被 `test -s` 断言过 |
| 证据文件表就地取 | 从 `gh release create` 的参数窗口里读，不另立一份清单——清单与命令会各自漂移，这正是 R1 的老毛病 |
| 只对归档证据的工作流生效 | `ci.yml` 里的重定向不是证据，不参与判定 |
| `release.yml` 去掉三处 `|| true` | 本地实测三条命令 rc 全 0（bench 57 行 ×2、memcheck 22 行），`|| true` 纯属多余防御 |
| `release.yml` 新增 `Assert evidence is real` | `test -s` ×3 + 每个文件至少 5 行 |

`unassertedEvidence` 这条反向判据同样重要：光去掉 `|| true` 还不够——`moon run` 成功但输出被
截断、或重定向写错文件名，文件依旧可能存在且非空。`test -s` + 行数下限才让「证据成立」有判据。

### 证据

RED（R8 接上后跑真实仓库）：

```
ok False
swallowedEvidence  [{release.yml, bench-wasm.txt}, {release.yml, bench-native.txt}, {release.yml, memcheck.txt}]
unassertedEvidence [{release.yml, bench-native.txt}, {release.yml, bench-wasm.txt}, {release.yml, memcheck.txt}]
publishLackVerifyGates []   ciRunsMirror True   gates {disk:12, mirror:9, skipped:3}
rc=1
```

GREEN：`ok:true`、两项均为空、rc=0。自检升 `local-mirror-selftest@4`（16 条断言，
新增 `evidenceSwallowCaught` / `evidenceClean` / `evidenceUnassertedCaught` / `nonEvidenceIgnored`）。

## [0.1.264] - 2026-12-25

### 修复 — 发布链路是一张更短的清单

`ci.yml` 根本不发布。真正把包推上注册表的是 `release.yml`，而它只跑**一道**门：

```
$ grep -n "scripts/check_\|verify-gates" .github/workflows/release.yml
54:        run: node scripts/check_release_ready.mjs --tag "$TAG"
```

十二道门里另外十一道的 `--self-test`，在发布链路上**一次都没跑过**。

清单有两只眼睛：一只盯着 `scripts/quality_gate.ps1`（R1–R5，S113）、一只盯着 `ci.yml`
里那句是不是真调用（R6，S114）——**没有一只盯着唯一会发布的那个文件**。
这和 0.1.261 里 `quality_gate.ps1` 只跑 6/11 门是同一个形状，只是换了个位置：
那一次是「本地镜像比 CI 短」，这一次是「发布链路比 CI 短」。

### 修法

| 改动 | 说明 |
| --- | --- |
| 新增 R7 `publishersWithoutVerifyGates()` | 扫 `.github/workflows/*.yml`，**剥注释后**含 `moon publish` 的，必须含 `--verify-gates` |
| 判据不认文件名 | 按「谁发布谁跑全套自检」写：新增一个会发布的工作流同样被抓住 |
| `release.yml` 的 Release metadata 步骤 | 加 `--verify-gates`（一条顶「十二道门各 spawn 一次 `--self-test`」） |
| `release.yml` 新增 Public interface drift | `moon info` + `git diff --exit-code --ignore-cr-at-eol -- '*.mbti'`：发出去的包若 `.mbti` 与源码不一致，消费者看到的就是一份不存在的 API |
| self-test | `local-mirror-selftest@2` → `@3`，新增 `publishCaught` / `publishClean` / `nonPublisherIgnored` |

### 证据

- **RED**：新判据接上后跑真实仓库 → `ok:false`，**唯一红项是 `publishLackVerifyGates:["release.yml"]`**
  （`missing:[]`、`extra:[]`、`skipNoReason:[]`、`thresholdDrift:[]`、`documented:true`、
  `ciRunsMirror:true` 全绿），stderr 点名「这些工作流会 moon publish、却不跑 --verify-gates」。
- **GREEN**：改 `release.yml` 后 → `ok:true`、`publishLackVerifyGates:[]`、rc=0。
- 自检 `local-mirror-selftest@3` 十二条断言全 `true`（含 `nonPublisherIgnored`：
  `moon publish` 只出现在注释里不算「会发布」——这条同时守住剥注释那一步）。

## [0.1.263] - 2026-12-25

### 修复 — 发布门不认工作区

发布门核的一直是**三个字符串**：版本号、tag 名、文档里写的版本。它从不核**代码**。

而发布链上恰好有两个对象不是字符串：

| 对象 | 是什么 |
| --- | --- |
| `moon publish` 打包的东西 | **磁盘上的文件** |
| `git tag` 指着的东西 | **一个 commit** |

两者不是同一份时，注册表里的代码与 tag 里的代码就分叉了——用户按 tag 安装，拿到的却是另一份。

### 证据

造脏（往 `docs/ci.md` 追加一行）后跑发布门：

```
$ git status --porcelain -uno
 M docs/ci.md
$ node scripts/check_release_ready.mjs --tag v0.1.262 --version 0.1.262
"ok": true, "tagChecked": true, "problems": []
rc=0
```

**脏工作区 + 带 tag = 全绿。** 这不是假设：`0.1.257` 的 `--amend` 重打 tag 事故（旧 tag 指着漏改
`docs/usage.md` 的提交）走的正是这条路，当时 `--tag v0.1.257` 也一路绿灯。

### 修法

| 改动 | 说明 |
| --- | --- |
| `inspectVcs()` | 纯函数，三类 problem：工作区有未提交改动 / tag 在本地不存在 / tag 不在 HEAD 的历史上 |
| `readVcs(tag)` | `git status --porcelain -uno`（只看已跟踪）+ `rev-parse --verify refs/tags/<tag>` + `merge-base --is-ancestor` |
| 接线 | 只在带 `--tag` 时判：CI 与本地镜像的 `--verify-gates` 不带 tag，工作区里有构建产物是正常的 |
| `.gitignore` + `git rm --cached` | `bisect.coverage`（`moon coverage report` 的默认输出，68 KiB 本机数据）此前**被 git 跟踪**：跑一次覆盖率工作区就脏，而当时没有任何判据在乎工作区 |
| self-test | `release-ready-selftest@1` → `@2`，新增 `vcs` 六条断言（cleanOk / dirtyCaught / noTagCaught / otherCommitCaught / wiredDirtyCaught / wiredCleanQuiet） |

### 结果

```
$ node scripts/check_release_ready.mjs --tag v0.1.262 --version 0.1.262
"ok": false
"vcs": {"dirty": [" M docs/ci.md", " M scripts/check_release_ready.mjs"], "tagExists": true, "tagIsAncestor": true}
"problems": ["工作区有未提交改动（ M docs/ci.md, M scripts/check_release_ready.mjs）：
             moon publish 发的是磁盘上的代码，tag 指的是 commit，两者不是同一份"]
rc=1
```

`-uno` 是有意的：`bench-*.txt`、`pcfull.json` 这类构建产物按 `.gitignore` 本就该被忽略，
不该让它们替发布门做决定；但**被跟踪**的文件改了一行，就是「磁盘与 commit 不一致」。

## [0.1.262] - 2026-12-25

### 修复 — 注释伪装成调用

上一轮新增的第十二道门守住了「镜像的门清单有没有变短」，但它守的是**文件之间**的关系。
这一刀问的是另一件事：**这面镜子到底有没有被用过？**

| 事实 | 结果 |
| --- | --- |
| `grep -c quality_gate .github/workflows/ci.yml` | **1** —— 看起来「CI 里有」 |
| 那一行是什么 | 上一轮我自己写的注释：`# 本地镜像门禁也是一张清单：\`scripts/quality_gate.ps1\` 自称…` |
| 剥掉注释后再数 | **0** |
| 对照：`node scripts/` 的真调用 | 27 处 |

**纸面上的引用比没有引用更危险**：它让 `grep` 有结果，人一看就以为 CI 里真的在跑。
而事实是——这面自称「CI 的本地镜像」的镜子，CI 从来没照过它。

### 修法

| 改动 | 说明 |
| --- | --- |
| `check_local_mirror.mjs` R6 | `ci.yml` **剥掉 YAML 注释后**必须含 `quality_gate.ps1`；新增导出 `stripYamlComments()` |
| `ci.yml` 新增 `local-mirror` job | `windows-latest` 上 `pwsh -File scripts/quality_gate.ps1 -QualityOnly`，`needs: quality` |
| `quality_gate.ps1` 的 mbti 判据 | `git diff --exit-code` → `--ignore-cr-at-eol`：CI checkout 是 LF、本机 `moon info` 可能写 CRLF，不忽略行尾会让「内容一致、换行不同」被判成 drift——那是在测平台，不是在测接口 |
| self-test schema | `local-mirror-selftest@1` → `@2`，新增 `ciCallOk` / `commentOnlyCaught` |

### 证据

- RED：新判据接上后跑真实仓库 → `ok:false`，**唯一红项是 `ciRunsMirror:false`**（其余 6 项全绿），rc=1。
- GREEN：`ci.yml` 加 job 后 → `ok:true`、`ciRunsMirror:true`、`gates {disk:12, mirror:9, skipped:3}`、rc=0；
  剥注释后再数 `quality_gate.ps1` = **1**（这次是真调用）。
- 自检：`local-mirror-selftest@2` 九条断言 `cleanOk` / `dropCaught` / `ghostCaught` / `verifyCaught` /
  `reasonCaught` / `looserCaught` / `docsCaught` / `ciCallOk` / `commentOnlyCaught` + argv 探针，`ok:true`、rc=0。
- **第一次真的把镜子跑起来**（`-QualityOnly`，本机 pwsh 7.6.4）：24 步全过、`failed steps: 0`、
  `ALL GATES PASSED`、rc=0。上一轮我说「它大概率跑不通」，这个判断被证伪——
  **它一直能跑，只是没人跑。**

## [0.1.261] - 2026-12-25

### 修复 — 本地镜像门禁是一张更短的清单

`scripts/quality_gate.ps1` 的第一行写着：

```powershell
# quality_gate.ps1 -- local Windows mirror of the CI quality gates.
```

`scripts/sync_s61.ps1` 甚至拿它当「推送前一票否决」的关卡。但它镜像的是**几轮之前的 CI**：

| 事实 | 结果 |
| --- | --- |
| `scripts/check_*.mjs` 实际有 11 个 | `$gate` 循环只列了 **6** 个 |
| 它漏掉 | `check_bench`、`check_convbench`、`check_coverage`、`check_perf_commit`、`check_readme_sync` |
| `grep -rn quality_gate` 全仓（除 `.ps1` 自身） | **0 处** |
| 它跑 `--verify-gates` | 从不 |

没有人引用它，所以没有人发现它停在那里。**镜子照的是旧的我，而我说「本地全绿」。**

### 修法 — 第十二道门 `check_local_mirror.mjs`

判据不是「跑得对不对」，而是「清单还在不在」：

| 判据 | 内容 |
| --- | --- |
| R1 | 镜像里的门 ∪ 显式 `$skip` 表 == 磁盘上的 `scripts/check_*.mjs`（多一个少一个都红） |
| R2 | `$skip` 每一项必须带**非空理由**——跑不了的门必须写出来，不能靠沉默 |
| R3 | 镜像必须跑 `--verify-gates`（第五、六道证据在本地也要有） |
| R4 | 镜像出现 `--min` / `--min-lib` 时必须与 CI 同值（本地不许比 CI 松） |
| R5 | `docs/ci.md` 必须提到这个脚本（没人知道它存在 = 等于不存在） |

同时修 `quality_gate.ps1`：门循环补 `check_readme_sync` + `check_local_mirror`（6 → 8），
加 `--verify-gates`，跑不了的三道写进 `$skip` 表并逐条打印理由。
`check_release_ready.mjs` 的清单长度断言由 `>= 11` 改为 `>= 12`——**这个数字故意写死**：
它挡的是「门被删掉」这种静默退化，用动态值等于每次跟自己比。

### 证据

- RED：新门第一次跑真实仓库 → `ok:false`、`missing:['check_bench','check_convbench',
  'check_local_mirror','check_perf_commit','check_readme_sync']`、`skipTableMissing:true`、
  `hasVerifyGates:false`、`documented:false`、rc=1。
- GREEN：补齐镜像与文档后 → `ok:true`、`gates:{disk:12, mirror:9, skipped:3}`、rc=0。
- 五个变异各自被抓住（还原后回绿）：

| 变异 | 结果 |
| --- | --- |
| 镜像删掉 `"check_readme_sync",` | `missing:['check_readme_sync']`、rc=1 |
| `$skip` 删掉 `check_bench` 一行 | `missing:['check_bench']`、rc=1 |
| `--min-lib=80` 改 `50` | `thresholdDrift:[{key:'min-lib',mirror:50,ci:80}]`、rc=1 |
| 去掉全部 `--self-test` | `hasSelfTest:false`、rc=1 |
| 去掉全部 `--verify-gates` | `hasVerifyGates:false`、rc=1 |

- 自检：`local-mirror-selftest@1`，七条断言 `cleanOk` / `dropCaught` / `ghostCaught` /
  `verifyCaught` / `reasonCaught` / `looserCaught` / `docsCaught` + argv 探针，`ok:true`、rc=0。
- 十二门 `--self-test` 12/12 rc=0（每门都自报 schema）；
  `release_ready --version 0.1.261 --verify-gates`：`count:12`、`selfChecked:true`、九项全空、rc=0。

### 第一版写错（本轮自纠）

1. 镜像把门名列在 `foreach ($gate in @("a","b"))` 里、运行时用 `"scripts/$gate.mjs"` 变量路径。
   第一版只按字面 `scripts/check_x.mjs` 提取，**认不出循环里的任何一门**，干净样本被判红。
   补了循环清单解析。
2. 判据曾写「`--self-test` 出现次数 ≥ 门数」。循环体里它只出现一次却覆盖所有门，
   正确写法反被判红。改为「至少出现过一次」——真正的强度由 R3（`--verify-gates` 逐门真跑）提供。
3. 模块缺 `isMain()` 守卫，被 `import` 时直接跑主流程；补上之后 self-test 才能在进程内调用纯函数。

## [0.1.260] - 2026-12-25

### 修复 — 递归豁免变成盲区：清单自己也被检查

`--verify-gates` 逐门真跑 `--self-test` 时有一句豁免：

```js
if (gate === 'check_release_ready.mjs') continue;   // 「跑自己就是递归」
```

这个理由在本文件上不成立：`--self-test` 全程用注入 runner，**一个子进程都不 spawn**（实测 1.2s）。
而豁免的代价是——把 `SELF_TEST()` 的返回值改成 `ok:false`：

| 命令 | 结果 |
| --- | --- |
| `node scripts/check_release_ready.mjs --self-test` | `ok:false`（自己知道自己坏了） |
| `node scripts/check_release_ready.mjs --verify-gates` | `ok:true`、`failingSelfTest:[]`、`exitOnlySelfTest:[]`、`problems:[]`、rc=**0** |

**唯一没人检查的对象，是检查者本人。**

- 去掉豁免：清单自己也进 `runOne()`，结果写进 `gates.selfChecked`（`true` = 这一轮真的检查了自己）。
- 递归护栏改成「显式红」：spawn 时带 `env.CSIV_GATE_CHILD = '1'`；若子进程内再跑 `--verify-gates`，
  遇到自己时记进 `gates.selfSkippedRecursion` **并 push 一条 problem**（「本次运行不能作为发布依据」），
  所以它不是后门——`CSIV_GATE_CHILD=1 node scripts/check_release_ready.mjs --verify-gates` 实测 rc=1。
- 护栏只在默认 runner（真 spawn）时生效。**注入 runner 时不跳过**，否则 self-test 里
  「自己必须被检查」的断言会永远为假——这在本轮改第一个版本时实测踩到（`selfNowChecked:false`）。
- self-test 断言调整：`selfExcluded`（「自身不在结果里」）删除，换成 `selfNowChecked`（自身在检查之列）
  与 `selfBeatOk`（注入「自身返 1」，判据必须点名 `check_release_ready.mjs`）。
- `ci.yml` 的 `--verify-gates` 步骤补一句注释；`docs/ci.md` 增「清单自身也在被检查之列」一段。

### 证据

- RED：`SELF_TEST` 返回 `ok:false` → `--verify-gates` 仍 `ok:true`、两项全空、rc=0。
- GREEN（自身坏掉）：同一状态下 → `ok:false`、`failingSelfTest:['check_release_ready.mjs']`、
  `problems:['这些门的 --self-test 真的跑不通（rc≠0）：check_release_ready.mjs']`、rc=1。
- GREEN（后门）：`CSIV_GATE_CHILD=1 … --verify-gates` → `ok:false`、
  `selfSkippedRecursion:'check_release_ready.mjs'`、problems 点名、rc=1。
- GREEN（正常）：顶层 `--verify-gates` → `ok:true`、`selfChecked:true`、`failingSelfTest:[]`、
  `exitOnlySelfTest:[]`、`tools` 五项全空、rc=0。
- `--self-test`：`ok:true`、`gateSelfTest:{beaten:['check_scope.mjs'], beatOk:true,
  selfNowChecked:true, selfBeatOk:true}`。

## [0.1.259] - 2026-12-25

### 修复 — 清单的边界是文件名：工具自检纳入同一套判据

前六道证据都只扫 `scripts/check_*.mjs`。`scripts/bump_version.mjs` 不以 `check_` 开头，
于是**它的自检是否被 CI 执行，从来没有门在管**。实测把 `ci.yml` 里那行
`node scripts/bump_version.mjs --self-test` 整段删掉：

| 事实 | 结果 |
| --- | --- |
| `grep -c bump_version .github/workflows/ci.yml` | `0` |
| `node scripts/check_release_ready.mjs` | `ok:true`、六个 `gates` 字段全空、`problems:[]`、rc=0 |

不是漏扫了一个文件，而是**治理资格由命名决定**：改名成 `check_bump_version.mjs` 就会被管，
不改名就永远在清单之外。

- `check_release_ready.mjs` 增 `TOOL_SELF_TESTS = ['bump_version.mjs']` 与导出纯函数
  `inspectToolCoverage({ sources, ciDoc, ciYml, tools })`，对工具用与门**完全相同**的三条静态判据
  （源码带 `--self-test` / 写进 `docs/ci.md` / `ci.yml` 里真跑），结果放进 `gates.tools`。
- `--verify-gates` 时工具与门一样真跑一遍 `--self-test`，一样用 `selfProves()` 要求「自报姓名」
  （无 JSON / `schema` 即进 `gates.tools.exitOnlySelfTest`）。
- 三条 problem 文案新增：工具的 `missingSelfTest` / `missingDoc` / `missingCiSelfTest` / `failingSelfTest` /
  `exitOnlySelfTest` 任一非空即退出 1。
- **顺带修掉一处判据错位**：`missingSelfTest` 原来查字符串 `'self-test'`（带引号、不带 `--`），
  十一门因为 `SPEC.flags = ['self-test']` 恰好命中而过关，而 `bump_version.mjs` 只写 `'--self-test'`，
  被判成「没有自检」。改为查参数 `--self-test`，门与工具同一判据。
- self-test 增三条断言：`toolDropCaught`（CI 里那行被删必须点名）、`toolCleanOk`（三处都写对不许报）、
  `toolNoSelfTestCaught`（源码没有 `--self-test` 必须点名）。
- `docs/ci.md` 增「清单的边界是文件名（工具侧同一套判据）」一段，写明 `gates.tools` 的字段与那次实测。

### 证据

- RED（边界）：删掉 `ci.yml` 的 `bump_version.mjs --self-test` 行 → `grep -c` = 0，而
  `release_ready` `ok:true`、`problems:[]`、rc=0。
- GREEN（边界）：同一状态下 → `ok:false`、
  `problems:['这些工具在 .github/workflows/ci.yml 里从不跑 --self-test：bump_version.mjs']`、
  `gates.tools.missingCiSelfTest:['bump_version.mjs']`、rc=1。
- GREEN（空转）：让 `bump_version.mjs --self-test` 直接 `process.exit(0)` → `ok:false`、
  `gates.tools.exitOnlySelfTest:['bump_version.mjs']`、problems 点名「只交了个退出码」、rc=1。
- `--self-test`：`ok:true`、`inventory.tools` 三项全空、
  `toolCoverage:{drop:['bump_version.mjs'], toolDropCaught:true, toolCleanOk:true, toolNoSelfTestCaught:true}`。

## [0.1.258] - 2026-12-25

### 修复 — 升版工具「搬一半就报成功」：版本引用从两处到四处

`bump_version.mjs` 原来只改 `moon.mod` 与 `README.mbt.md`，然后 `changed: [moon.mod, README.mbt.md]`、
rc=0。实测 `node scripts/bump_version.mjs 0.1.258` 之后：

| 位置 | 值 |
| --- | --- |
| `moon.mod` | `0.1.258` ✓ |
| `README.mbt.md` | `0.1.258` ✓ |
| `torch.mbt` 的 `pub const VERSION` | `0.1.257` ✗ |
| `docs/usage.md` 的版本标注与安装命令 | `0.1.257` ✗ |

工具宣布成功，实际只搬了一半；剩下两处要么靠人手补，要么等 `release_ready` 事后报错才发现。
**「工具说成功」和「改完了」是两个词。**

- 版本引用的四个目标统一进 `TARGETS`：`moon.mod`（`version = "x"`）、`README.mbt.md`（`版本：\`x\`` /
  `@x`）、`torch.mbt`（`pub const VERSION : String = "x"`）、`docs/usage.md`（同 README 的两种写法）。
- 每个目标带 `current(text)` 提取器，先判「这一处现在是哪个版本」，再做三分：等于目标 → `aligned`（不用改）；
  等于当前版本 → 改；两者都不是或取不到 → `unmoved`（想改但改不了）。**`aligned` 与 `unmoved` 必须分开**——
  混成一个列表会把「README 已经是新版本」误报成「锚点缺失」，这条假失败在本轮实测踩到过。
- `unmoved` 非空即**退出 1** 并打印哪几个文件找不到锚点，不再静默成功。
- `pkg.generated.mbti` 由 `moon info` 生成，本脚本不代跑，只把「还需 `moon info`」写进 `pending`。
- 新增 `--self-test`（纯函数 `planBump()`，不碰磁盘）：四处全改、`VERSION` 常量、usage 两处写法、
  历史版本句子不被碰、锚点缺失进 `unmoved`、已对齐进 `aligned` 且不报错。
- 输出 schema 升到 `bump-version@2`（多出 `unmoved` / `aligned` / `pending` 三个字段）。

### 证据

- RED：旧版 `bump_version.mjs 0.1.257 → 0.1.258` → `changed: ["moon.mod","README.mbt.md"]`、rc=0，
  而 `torch.mbt:14` 与 `docs/usage.md:7`、`:12` 仍是 `0.1.257`。
- GREEN：新版同一命令 → `changed: ["moon.mod","torch.mbt","docs/usage.md"]`、
  `pending: ["moon info（刷新 pkg.generated.mbti 的 VERSION）"]`，`unmoved: []`；四处读回都是 `0.1.258`。
- 假失败复现：把 README 提前改成目标版本再跑 → 旧判据报 `unmoved: ["README.mbt.md"]`；
  新判据报 `aligned: ["README.mbt.md"]`、`unmoved: []`。
- `--self-test`：`allFour / modOk / verOk / usageOk / readmeOk / historyKept / unmovedCaught / alignedKept`
  八项全 true、`ok: true`、rc=0。
- `release_ready` 侧无需改动：它本来就核 `CHANGELOG.md`、`torch.mbt`、`pkg.generated.mbti` 三处
  （实测把 `torch.mbt` 留在 `0.1.257` 时，它报 `torch.mbt VERSION=0.1.257 与 moon.mod 0.1.258 不一致`）——
  也就是说**门禁一直抓得到，只是工具没搬全**。

## [0.1.257] - 2026-12-25

### 修复 — 门禁清单的第六道证据：从「自检是绿的」到「自检说得清测了什么」

上一版把清单自证推到「真的跑一次」，判据是 `spawnSync(...).status !== 0`。**退出码 0 有两种含义**：
「断言全过了」和「一行都没跑」。在一道门的实际文件顶部插一句
`if (process.argv.includes('--self-test')) process.exit(0);`，它立刻退化成一个什么都不做的空壳——
实测 `--verify-gates` 仍 `ok: true`、`failingSelfTest: []`、`problems: []`、rc=0。

- `inspectGates()`：runner 由「回 status」改为「回 `{status, stdout}`」（仍接受裸数字，兼容 S108 的注入式用例）；
  新增 `exitOnlySelfTest`——rc=0 但 `selfProves(stdout)` 为假的那些门。
- `selfProves(stdout)`（新导出）：只认三件事——stdout 是 JSON 对象、带非空 `schema` 字符串、`ok` 不为 `false`。
  不要求 `schema` 含 `selftest` 字样，因为 `check_errors`/`check_limits`/`check_quickstart` 的自检复用的是门本体
  schema（`errors-gate@2` 等），强求字样会误判三门。
- `spawnSync` 补 `maxBuffer: 8 MiB`（默认 1 MiB 下，一门输出超限会被 kill 成假红）；`timeout: 180s` 沿用。
- self-test 增两条断言：`beatMute`（注入「scope 回 `{status:0, stdout:''}`」的执行器，判据必须点名它且
  `failingSelfTest` 为空）、`noFalseAlarm`（全部回合法自检 JSON 时不得误报）。
- `ci.yml` 的 `--verify-gates` 步骤补第六道注释；`docs/ci.md` 改为「六道证据」，写明三种坏法各有字段：
  `missingSelfTest`（没写）/ `failingSelfTest`（跑了但红）/ `exitOnlySelfTest`（跑了但空转）。

### 证据

- 变异（空转）：`check_scope.mjs` 顶部插入 `--self-test` → `exit(0)`，`--verify-gates` 得
  `ok:false`、`failingSelfTest:[]`、`exitOnlySelfTest:['check_scope.mjs']`、
  `problems:['这些门的 --self-test 只交了个退出码、没自证测了什么（无 JSON/schema/ok）：check_scope.mjs']`、rc=1。
- 变异（判据失效）：把 `if (!selfProves(stdout))` 改成 `if (false)` 并保留同一个空壳门 → 立刻回到
  `ok:true`、`exitOnlySelfTest:[]`、rc=0，证明该判据是唯一抓手。
- 还原后 `--verify-gates`：11 门真跑、六项全空、`tagChecked:true`、`ok:true`、rc=0。
- `--self-test`：`gateProof:{muted:['check_scope.mjs'], beatMute:true, noFalseAlarm:true}`、`ok:true`。

## [0.1.256] - 2026-12-25

### 修复 — 门禁清单的第五道证据：从「写了自检」到「自检是绿的」

`check_release_ready.mjs` 的清单自证此前核四道证据（磁盘文件 / 接 argv / 写进 `docs/ci.md` /
`ci.yml` 里跑了 `--self-test`），四道全是**字符串匹配**。把 `check_scope.mjs` 的 `--self-test`
改成 `process.exit(1)` 实测：`release_ready` 仍 `ok: true`、`gates` 四项全空、`problems: []`——
一道门自检彻底坏掉，清单照样宣布全绿。

- `inspectGates({ runSelfTests, runner })`：新增第五项 `failingSelfTest`，`--verify-gates` 时逐门
  `spawnSync(node scripts/<门> --self-test)`（自身除外；否则递归），rc≠0 点名并退出 1；
  不开开关时该字段为 `null`，表示「没跑」而非「跑了没问题」。
- `checkReleaseReady({ tag, version, verifyGates })` 透传；`SPEC.flags` 增 `verify-gates`；
  `--self-test` 与 `--verify-gates` 混用明确拒绝。
- self-test 增两道断言：注入 runner 让 `check_scope` 返回 1 时判据必须点名它（`beatOk`），
  且 `check_release_ready.mjs` 自身必须被排除（`selfExcluded`）。
- `ci.yml` 的 Release metadata 步骤加一行 `--verify-gates`；`docs/ci.md` 改为「五道证据」并写明
  `null` 与「全空」的区别。

### 证据

- 变异：坏掉 `check_scope.mjs --self-test` → `ok:false`、`failingSelfTest: ['check_scope.mjs']`、
  `problems: ['这些门的 --self-test 真的跑不通（rc≠0）：check_scope.mjs']`、rc=1；还原 → `[]`、rc=0。
- `--self-test`：`ok:true`、`inventory.ok:true`、`failingSelfTest:null`、
  `gateSelfTest:{beaten:['check_scope.mjs'], beatOk:true, selfExcluded:true}`。
- `--verify-gates`：11 门真跑，`failingSelfTest:[]`、`ok:true`、rc=0。

## [0.1.255] - 2026-12-25

### 修复

- **三道门在 CI 里从不跑 `--self-test`**：`check_readme_sync` / `check_coverage` / `check_convbench`
  在 `.github/workflows/ci.yml` 里只有一次真检查调用（`grep -c '<门> --self-test'` 为 0）。
  其余八道门都是「先自检、再判定」两步，这三道只判定——**没人验证过它们「输入坏掉时会不会红」**。
- **门清单自证只核了四道证据里的三道**：S105 加的自证只检查磁盘、argv、docs/ci.md，
  对「CI 里跑没跑自检」完全无感——上面三道门因此一直是绿的。判定域少一道，就等于少一道门。

### 门禁

- `check_release_ready.mjs` 把清单逻辑提成导出 `inspectGates()`，新增第四项
  `missingCiSelfTest`：读 `.github/workflows/ci.yml`，要求出现 `<门> --self-test`。
- `.github/workflows/ci.yml` 三处补上自检：
  - `README mirror` 改为两步（`--self-test` + 真检查）；
  - `Enforce threshold` 改为两步（`--self-test` + `coverage-summary.txt --min=60 --min-lib=80`）；
  - `Bundle inference bench` 在判定前加 `check_convbench.mjs --self-test`。
- `--self-test` 增 `inventory` 断言：`count >= 11` 且四项 `missing*` 全空。
- 变异验证：把 `ci.yml` 里 `check_convbench.mjs --self-test` 那行去掉 →
  `missingCiSelfTest: ['check_convbench.mjs']`、`inventory.ok:false`、rc=1；还原复绿。
  主流程侧同样复红（`ok:false`、rc=1），确认「自检」和「判定」两条路径都看得见这件事。

## [0.1.254] - 2026-12-25

### 修复

- **十一道门里只有这一道自己抄了一份命令行解析**：`check_release_ready.mjs` 自写 `parseArgs`，
  与 `scripts/lib/argv.mjs` 并行演化。共享库修的 bug 它不跟——`--tag=v0.1.999` 这种写法
  别的门都认，它报 `unexpected`/`unknown`。
- **它的错误文本自己打自己**：detail 写「只认 `--tag <值>` / `--version <值>` / `--self-test`」，
  而 `parseArgs(['--self-test'])` 实际返回 `unknown argument --self-test（只认 … --self-test）`
  ——一句话同时说「不认识你」和「我只认你」。
- **`--tag v0.1.999 --self-test` 把 tag 静默丢掉**：`--self-test` 的判断写在 `parseArgs` 之前，
  于是混用时走自检分支，那个 tag **一个字都没被检查过**，rc=0，输出里 `v0.1.999` 出现 0 次。
  人以为「自检通过且 tag 合规」，实际只跑了自检。
- **唯一不可 import 的门**：顶层 `await main()` + 函数内 `process.exit(1)`，
  `import('./check_release_ready.mjs')` 会跑一次完整发布检查、甚至把导入方杀掉。
  想单测 `parseArgs` 只能起子进程——本轮就是这么发现上述三条的。

### 门禁

- 接入 `scripts/lib/argv.mjs`（`SPEC = { flags: ['self-test'], values: ['tag','version'], positional: 0 }`）；
  `--self-test` 与 `--tag` / `--version` 混用时**明确拒绝**，不再静默丢弃。
- 判定逻辑提成导出 `checkReleaseReady({ tag, version })`，返回报告对象、不 exit；
  `main()` 只负责参数、打印、退出码；顶层加 direct-run 守卫（`isMain()`），
  `import` 本模块不再产生任何副作用。
- 路径解析改 `fileURLToPath`，去掉手写的 `/^\/[A-Za-z]:/` 修正。
- **新增「门禁清单自证」**：扫描 `scripts/check_*.mjs`，逐个校验三件事——
  接了 `lib/argv.mjs`、含 `--self-test`、写进了 `docs/ci.md` 的脚本表。
  缺任何一项即 `problems` 命中、rc=1。至此「共几道门」从人记的数字变成算出来的数字。
- `--self-test` 增三条子进程断言：`--tag v0.0.1 --self-test` 必须 rc≠0 且提到 `--self-test`；
  `--tag=v0.0.1` 必须走到 tag 校验（文本含 `!=`、不是 `unknown argument`）；
  `import` 本模块必须**不**打印 `release-ready@1`。
- 变异验证：混用拒绝改 `false &&` → `tagWithSelfTest.rc` 从 1 变 0、`ok:false`、rc=1；还原复绿。
- 临时造一个 `scripts/check_zzz_probe.mjs`（不接 argv、无 self-test、未写文档）→
  `count: 12`、三项各命中、三条 problem、rc=1；探针已删。

### 文档

- `docs/ci.md` 的脚本表此前只列了 4 道门（coverage / bench / errors / release_ready），
  漏了 scope / limits / quickstart / formal / perf_commit / readme_sync / convbench 七道。
  补全为 11 道，并写明各自的参数与「会红在哪」。

## [0.1.253] - 2026-12-25

### 修复

- **门崩溃了，报告却不存在**：`check_convbench.mjs` 直接 `await readFile(...)`，文件缺失时
  进程甩出一段 Node 堆栈就退出 1——`convbench-gate@1` 报告**一次都没打印**。CI 里拿
  `jq .ok` 的一方读到空输出，既不知道「哪一份报告坏了」，也拿不到「结论是失败」这个结论本身。
  实测：传两份合格报告 + 第三个不存在的路径，前两份明明都过，判词整体消失。
- **一切未知开关被 `filter` 静默丢弃**：`filter((a) => !a.startsWith('--'))` 让
  `--tgas convbench-wasm.txt convbench-native.txt` 返回 **rc=0**；`--help` 更糟，被当成
  「没给文件」而报「需要 wasm 与 native 两份输出」——用户想知道怎么用，得到的是一条误诊。
  同一条 `filter` 还让以 `--` 开头的文件名永远传不进来。
- **判词形状随参数个数变化**：只给一份时仍然解析并输出半份 `summary`，同时压入一条
  「需要两份」；给三份则三份全收下。

### 门禁

- 判定逻辑提成导出函数 `checkConvbench({ wasmPath, nativePath })`：固定两份，不再 `for` 任意长度；
  每份文件的读取各包一层 `try/catch`，失败记 `读不到（ENOENT）` 并继续——**无论输入多坏，
  输出都是一个能被 `jq .ok` 读的 `convbench-gate@1`**。
- 接入 `scripts/lib/argv.mjs`（`flags:['self-test']`、`positional:2`），位置参数**必须恰好两个**。
- 新增 `--self-test`：临时目录造五份输入（合格 / 缺 `bundle/plain ratio` / 含 `benchmark failed` /
  ratio 为 0 / 两份都不存在），断言五个 `Caught` + `absentNoThrow`；另加四条子进程断言
  （`--tgas` / 一个位置 / 三个位置 / `--help`），子进程带 `CONVBENCH_SELFTEST_CHILD=1` 防递归。
- 变异验证：`catch` 改 `throw err` → `absentCaught:false`、`absentNoThrow:false`、
  `absentOkField:null`（报告真的不存在）、rc=1；还原复绿。
- 至此八道文档门全部接入统一 argv，并各自带 `--self-test`。

## [0.1.252] - 2026-12-25

### 修复

- **不传文件时门会拿上一次的输出判绿**：`check_bench.mjs` 用
  `args.find((a) => !a.startsWith('--')) ?? 'bench-wasm.txt'` 取输入，缺省落到固定文件名。
  工作区里只要残留一份旧的 `bench-wasm.txt`，「这一次没跑」就被读成「这一次通过了」。
  实测：多传五个文件时只取第一个（`file: "bench-wasm-1.txt"`，其余四个静默忽略）。
- **`--min-metric=20`（少一个 s）静默退回 15**，`--min-metrics 20`（空格）同样不认；
  门槛从 20 降到 15，少 5 条度量也绿。
- **`--summary` 路径里出现 `=` 会被截断**：`--summary=out/a=b.md` 实际写到 `out/a`，
  报告仍 `ok: true`，而人去 `a=b.md` 找不到表。

### 门禁

- 判定逻辑提成导出函数 `checkBench({ file, minMetrics, summaryPath })`，主流程只管参数、
  打印与退出码；接入 `scripts/lib/argv.mjs`（`flags:['self-test']`、`values:['min-metrics','summary']`、
  `positional:1`）。
- 位置参数**必须恰好一个**，缺省时报「需要一份 bench 输出路径（不提供默认值：默认值会让
  残留的旧输出冒充本次结果）」；`--min-metrics` 须为 ≥1 整数；`--summary` 取完整字符串。
- 新增 `--self-test`：临时目录造四份输入（合格 / 度量不足 / 含 failed / 路径含 `=`），
  其中路径含 `=` 的场景断言表**确实写在 `a=b.md` 而不是 `a`**；另加四条子进程断言
  （`--tgas` / `--min-metric=20` / 两个位置参数 / 零位置参数），子进程带
  `BENCH_SELFTEST_CHILD=1` 短路探针，避免 `--self-test` 递归 spawn。
- 断言不只比退出码，还比**错误归因**：把「恰好一个位置参数」的检查改 `false &&` 后，
  `twoFiles` / `noFile` 仍为 1，但 `argvOk` 复红——它们红在了「文件读不到」而不是
  「参数不对」。

## [0.1.251] - 2026-12-25

### 修复

- **`--fix` 拼错一个字母，「修」就变成了「查」，而「查」也会返回 `ok: true`**：
  `check_readme_sync.mjs` 用 `process.argv.includes('--fix')` 判断，`--fixx` / `--tgas`
  都落进校验分支；镜像本来就一致时输出 `{"ok": true}` 且**没有 `fixed` 字段**，
  调用方拿到 `undefined`，无法区分「我修好了」与「我只查了一下」。
- **`--fix` 在无需修复时也声称修过**：旧实现无条件走到 `--fix` 分支写文件并报
  `fixed: true`；而若走「已一致」分支则连 `fixed` 都没有。两个分支对「做了什么」
  的表述不一致，报告因此不可作为「是否需要提交」的依据。
- 这个门此前是九个门里**唯一没有 `--self-test`** 的：别的门都能自证「我会红」，
  它不能。

### 门禁

- 逻辑提成导出纯函数 `syncReadme({ root, fix })`，主流程只负责参数、打印与退出码；
  接入 `scripts/lib/argv.mjs`（`flags:['fix','self-test']`、`positional:0`），
  `--fixx` / `--tgas` 一律 `argv-error@1` + 退出 1。
- 语义收紧：已逐字一致 → `fixed: false`（不写文件）；需要修复才写，**写完重新读回比对**，
  真的收敛才 `fixed: true`，否则 `ok: false` + 退出 1。
- 新增 `--self-test`：用 `mkdtempSync` 在临时目录造四组场景（已一致 / 漂移 / 修复后复检 /
  缺 dst / 缺 src），都不碰真实仓库；另加两条子进程断言（`--fixx` / `--tgas` 必须非 0），
  子进程带 `README_SYNC_SELFTEST_CHILD=1` 短路探针，避免 `--self-test` 递归 spawn。

## [0.1.250] - 2026-12-25

### 修复

- **`--record=x` 把「重录基线」静默变成了一次「判定并绿」**：`check_perf_commit.mjs` 用
  `args.includes('--record')` 判断是否录制，写 `--record=x` 时该判断为假，于是走判定路径，
  基线一个字节没变、报告 `"ok": true`——一次发布前的重录变成了什么都没发生。
- 同一函数里的 `opt(k)` 只认 `--k=v` 一种写法，且从不问「这些参数我认识几个」，
  于是同一个洞有五种长相：`--tgas` 被无视；`--items=aut` 静默沿用旧清单而不是按本次测量
  重算；`--min-samples=abc` 让 `samples < NaN` 为假，「每目标 ≥3 份样本」的保护消失；
  `--mem memcheck.txt`（空格）不认，PC-4 报「未提供 memcheck 输出」——其实提供了。

### 门禁

- 接入 `scripts/lib/argv.mjs`：`flags:['self-test','record']`、13 个取值参数、`positional:0`。
  未知参数、多余的 `--record=x`、缺值一律 `argv-error@1` + 退出 1。
- 取值增加类型与枚举校验：`--min-samples` ≥1 整数、`--cores` / `--host-cores` 非负整数、
  `--items` 仅 `auto`、`--profile` 仅 `reference` / `ci`。
- `--self-test` 增加四条子进程断言（`--tgas` / `--record=x` / `--min-samples=abc` /
  `--items=aut`），全部不读文件，因此能在 CI 的 quality 作业里跑；子进程带
  `PERF_SELFTEST_CHILD=1` 直接跳过探针，避免 `--self-test` 无限递归 spawn
  （这一版之前的一次中间实现确实递归过，把本机拖到离线，护栏是补上的）。

## [0.1.249] - 2026-12-24

### 修复

- **覆盖率门的三条命令行都被吞掉了**：`scripts/check_coverage.mjs` 用
  `args.find((a) => a.startsWith('--min-lib='))` 取门槛，于是
  `--minlib=99`（拼错一个字母）、`--min-lib 99`（空格写法）、多余第二个位置参数
  都静默退回默认 80；报告的 `minLib` 字段老老实实写着 80，可没有人会去核对
  「我传的 99 去哪了」。实测真实 summary（库包 97.86%）：`--min-lib=99` 正确
  退出 1，而 `--minlib=99` 与 `--min-lib 99` 都是 rc=0，门从 99 降到 80。
- **`ok: false` 配 0 退出码**：`--min-lib=abc` 时 `Number('abc')` 是 NaN，
  `percent >= NaN` 为假 → `ok: false`；但 `percent < NaN` 同样为假 → 不 `exit(1)`。
  报告说失败、进程说成功，CI 看退出码 → 绿。任何一个看 JSON 的人与任何一个看
  流水线的人，得到相反的结论。

### 门禁

- 参数解析提成导出纯函数 `resolveOptions(argv)`，复用 `scripts/lib/argv.mjs`：
  `flags: ['self-test']`、`values: ['min', 'min-lib']`、`positional: 1`。
  门槛值必须 `Number.isFinite(n) && 0 <= n <= 100`，否则
  `--min-lib 必须是 0..100 之间的数字（收到 abc）` + `argv-error@1` + 退出 1。
- 退出条件改为按 `ok` 判定，并在 `ok: false` 时把「全仓 / 库包」哪一项不达标
  分别写进 stderr；末尾留一条兜底分支，保证 `ok: false` 在任何数字巧合下都不会
  以 0 退出。
- `--self-test` 增加子进程断言三条（`--min-lib=abc` / `--minlib=100` /
  多余位置参数 `another.txt`），用 `mkdtempSync` 自造一份「全仓 90%、库包 90%」
  的临时 summary——不依赖 CI 里此刻尚未生成的 `coverage-summary.txt`。改前三条
  全 rc=0（`argvOk: false`），改后全 rc=1（`argvOk: true`）；把数值校验改成
  `false &&` 复红，`badNumber` 断言随之失败。

## [0.1.248] - 2026-12-24

### 修复

- **六个文档门对拼错的参数一句不吭**：上一轮只收了 `check_release_ready.mjs`，其余五门仍是
  各写一遍 `argv.includes('--self-test')` / `ARGV.includes('--build')`。实测
  `check_errors` / `check_scope` / `check_limits` / `check_formal` / `check_quickstart`
  收到 `--tgas` 时**全部 rc=0**——拼错一个字母，那道门就照常跑、照常绿，调用方以为自己做了一项
  额外的检查。
- 新增 `scripts/lib/argv.mjs`：`parseArgs(argv, { flags, values, positional })` 只认声明的键，
  未知参数报 `unknown argument --tgas（认：--since=<值> / --self-test / --no-reverse）`，缺值报
  `--since 缺少取值`，位置参数超量报 `unexpected positional argument`；错误统一走
  `argv-error@1` 并以 1 退出，与「检查不通过」的 `ok: false` 在日志里分得开。
- 六个门接入：`check_errors`（新增支持 `--since <ref>` 空格写法）、`check_scope`（`--online`）、
  `check_limits`、`check_quickstart`、`check_formal`（`--build`）、`check_release_ready`。
- `check_errors` 的 `--self-test` 新增一条子进程断言：`--tgas` 必须退出非 0 且消息含
  `unknown argument --tgas`。改前 `argvOk: false`（rc=1），改后 `ok: true`（rc=0）。

### 门禁

- 六门 × 三种调用的实测矩阵：正常 rc=0、`--self-test` rc=0、`--tgas` rc=1（全部打印
  `unknown argument --tgas`）。
- 变异验证：把 `argv.mjs` 的未知参数分支改成 `continue`（静默忽略）后五门 `--tgas` 全部回到
  rc=0、`check_errors --self-test` 复红（rc=1）；还原后全部复绿。

## [0.1.247] - 2026-12-24

### 修复

- **发布门不认识的参数，被它当成没写过**：`scripts/check_release_ready.mjs` 只从 argv 里找
  `--tag`，其余一律不看。于是 `--tga v0.1.2`（拼错）、`--tags`、`--version 0.1.1` 三种写法
  都会**整段跳过** tag 校验，退出码仍是 0、报告仍是 `"ok": true`——唯一的线索是 `"tag": null`，
  没有人会去读那个 null。G4 里唯一核对 git tag 与 `moon.mod` 的一步，可以因为一个字母而消失。
- 命令行改成严格模式：只认 `--tag <值>` 与 `--version <值>`，未知参数与缺值都打印
  `unknown argument …` / `… 缺少取值` 并退出 1（`parseArgs` 是纯函数，自检里可直接调）。
- 顺带补上 `--version <值>`：它此前不存在，而发布记录里五次写着
  `check_release_ready.mjs --version 0.1.245 → ok: true`——那些命令的版本参数从未被比对过。
  现在它会真的断言 `moon.mod` 的版本等于给定值，不符即 `--version 0.1.1 与 moon.mod 0.1.247 不一致`。
- 报告新增 `tagChecked` / `expectedVersion` 两个字段，把「tag 这一步没做」「期望版本是哪个」
  写成显式记录，而不是靠 `null` 让人猜。

### 门禁

- `--self-test` 新增命令行契约三组断言（子进程实测退出码与消息）：`--tga v0.0.1` 必须
  `unknown argument --tga` 且非 0；`--tag`（缺值）必须非 0 并指名 `--tag`；`--version 0.0.1`
  必须非 0 并提到 `moon.mod`。改前三条全 rc=0、`argsOk: false`、`ok: false`（rc=1）；
  改后三条全 rc=1、`argsOk: true`（rc=0）。
- 变异验证：把未知参数分支改成 `continue`（静默忽略）后 `argsOk` 复红（rc=1），还原复绿。

## [0.1.246] - 2026-12-24

### 修复

- **门禁看不见的 193 条消息，被它自己算成了 0 条**：`scripts/check_errors.mjs` 的反向
  半程只取消息里**第一个** `\{` 之前的部分当检索锚点，短于 12 个字符就整条丢弃，且不留
  痕迹。于是 `einsum spec \{spec} has two arrows`（前缀 `einsum spec`，11 字符）、
  `graph node \{id} does not exist`（`graph node`，10）、`shape \{…} needs …` 这类最常见的
  消息**根本不在检查范围内**——`reverse.checked` 只会写得更小，报告看起来像"这轮没新增消息"。
  全仓 948 条 `raise` 消息里有 193 条落在视野外，占两成。
- 锚点改为**取最长的静态片段**：把消息按 `\{…}` 切开，丢掉插值表达式只留静态文字，取最长
  的一段。同一批消息的盲区从 193 条降到 29 条，剩下的是 `\{name}: \{format_ms(s)} ms/iter`
  这类纯排版串，本来就没有可检索内容。
- 那 29 条不再静默：反向半程新增 `reverse.hidden` 计数，并在 stderr 逐条列出，**只提示不阻断**
  ——「检索不到」和「没写就不用检查」是两件事，门禁必须把前者说出来。

### 门禁

- `--self-test` 新增三组断言：前缀不足 12 字符的消息（`einsum spec \{…} has two arrows`、
  `graph node \{…} does not exist`）必须产出 `has two arrows` / `does not exist` 锚点；
  纯短片段消息（`op \{…} expects \{…} inputs, got \{…}`）必须落进 `hidden`。改前 `mid` 为
  空数组、`ok: false`（rc=1），改后 `ok: true`。
- 同一条 `einsum label \{name} is unknown to both operands` 的锚点由 `einsum label`（12 字符）
  变成 `is unknown to both operands`——更长的片段区分度更高，漏检面反而变小。

## [0.1.245] - 2026-12-24

### 修复

- **图文档的整数有整性门，bundle 的槽号没有**：`ir/serialize.mbt::ints_of` 一直用
  `n != n.floor()` 判图文档里的整数字段（越界也拒），但 `model_from_json_string`
  读 weight entry 的 `slot` 是裸的 `n.to_int()`。`Double::to_int` 截断，于是
  `"slot":0.5` 与 `"slot":-0.5` 都变成槽 0。两个输入同形状时（`add` 一类），
  这份文档**装载完全成功**、没有任何形状告警，权重被绑到文件从未提过的输入上；
  而 `Model::new` 里那道「负槽号必须拒」的检查在 JSON 这条路径上从未被执行过。
  这正是它自己文档里写着要防的 "loads silently and produces plausible garbage"。
- 判据放在转换**之前**并与 `ints_of` 同句：`n != n.floor()` 或超出 `Int32` 范围 →
  `IoError: model weight entry slot <n> is not an integer`。只加范围判据不够——
  `-0.5` 截断后正落在合法区间里。

### 测试

- 新增 `ir/model_slot_integral_sprint96_wbtest.mbt`：用两个同形状输入的 bundle，
  把 `"slot":0` 改成 `0.5` 与 `-0.5`，两条都要求报 `is not an integer` 并带上原值。
  选同形状输入是刻意的——形状不同时截断会被 `ShapeMismatch` 撞见，缺陷就藏不住了。
- RED：改前 `"no error" != "model weight entry slot 0.5 is not an integer"`（176 例中 1 红）；
  GREEN 后 176/176。
- 变异验证：把整性判据短路成 `false && …`，同一断言复红；还原后复绿。

## [0.1.244] - 2026-12-24

### 修复

- **PC-3 的基线记了机器指纹，判定时却从不比对**：`docs/perf-baseline.json` 的 `env` 里有
  `cpu` / `cores` / `os`，文档也写着「基线里少了机器身份，跨机比较就没有意义」，但
  `check_perf_commit.mjs` 在 `--profile=reference` 下直接拿本次耗时除以基线并逐项判 1.35×。
  于是换一台机器跑，CPU 差异会被整片判成"回归"（慢机跑快机基线），或者反过来把真实回归
  盖成全绿（快机跑慢机基线）；报告里没有任何一行说"你不是在一号机上"。台账里那条
  「PC-3 的绝对值基线没有机器状态前置条件」正是这个缺口。
- 门禁现在自己判断在不在参考机上：`describeHostMismatch` 用 `os.cpus()[0].model` 与基线
  `env.cpu` 做包含匹配（基线记的是短型号 `i5-12600KF`，本机取的是完整型号），并要求逻辑
  核数相等。不符时 PC-3 标 `skipped`、进报告顶层 `notJudged`，明细写明两边指纹；PC-1/PC-2/
  PC-4/PC-5 照判（与机器无关的比值与结构检查）。容器 / CI runner 里 `os.cpus()` 常只看到
  限额后的核数，可显式 `--host-cpu= --host-cores=` 声明。基线没记 cpu 时仍按旧行为判。
- 报告新增顶层字段 `host`（本次判定的机器指纹）与 `notJudged`（本轮未判定的检查项），
  `perf-commit@1` 向后兼容。

### 测试

- `--self-test` 新增 4 项断言：指纹不符时 PC-3 不判红且带 `skipped`、指纹相符时慢项仍判红、
  基线无 `env` 时退化为照常判定、只有核数不同也算不符。
- 变异验证：把 `describeHostMismatch` 改回恒返 `null`，`hostMismatchNotJudged` 与
  `coresMismatchCaught` 同时变红（rc=1）；还原后复绿。
- 端到端：本机跑 `notJudged: []`、PC-3 62 项照判；`--host-cpu="AMD Ryzen 9 7950X" --host-cores=32`
  跑 `notJudged: ["PC-3"]`、明细 `skipped：非参考机：cpu 基线 … / 本机 …，核数 基线 16 / 本机 32`。

## [0.1.243] - 2026-12-24

### 修复

- **判定域搬进基线后，写它的那一步仍在重新投票**：0.1.242 让 PC-2 只认基线清单
  `cross_backend_items`，但 `--record` 重录时依旧按「本次 native ≥ 0.5 ms」重算清单，
  等于每次重录都重新投一次票。实测：拿 0.1.242 的基线（15 项）在本机重录一次，
  `conv2d`（记录 0.582 ms）当场掉到门限以下，清单静默变成 14 项——上一轮刚写进文档的
  「15 项」只活到下一次重录。读侧稳定、写侧漂移，等于没稳定。
- `--record` 默认**沿用旧清单**：清单是「承诺覆盖哪些项」，不由一次测量重新决定。
  重录只更新耗时与噪声，并把三类偏差逐项报到 stderr——本次测得 ≥ 0.5 ms 但不在清单里的
  项（候选新增）、清单内本次低于 0.5 ms 的项（仍留在域内，判定记「分辨率不足」）、
  清单内本次没测到的项（仍留在域内，判红）。要让清单按本次测量重算，必须显式
  `--items=auto`，并同步改 `docs/perf-commitment.md` 里的项数。
- **门限常量双写**：记录用的 `0.5` 原来在 `.filter(([, v]) => v >= 0.5)` 与基线字段
  `cross_backend_min_native_ms: 0.5` 各写一次，改一处就分裂成两套口径。改为单一常量
  `CROSS_BACKEND_MIN_NATIVE_MS`，同时写进基线供判定引用。

### 测试

- `--self-test` 新增 8 项断言：清单增减的报告文本（+1 / -1 / 无变化 / 首次固化）、
  门限常量被 `itemsFromNative` 真正使用、载重时**默认沿用旧清单**、`--items=auto` 才重算、
  清单内本次低于门限仍留在域内、清单内本次没测到仍留在域内。
- 变异验证：把默认分支改回「按本次重算」后 `carryOverKept` / `belowFloorKept` /
  `missingItemKept` 同时变红（`ok: false`，rc=1）；还原后三项复绿（rc=0），确认断言
  钉住的是行为而不是文本。

## [0.1.242] - 2026-12-24

### 修复

- **跨后端承诺的判定域由被测的量自己决定**：`check_perf_commit.mjs` 的 PC-2 原来在每次判定时
  用「本轮 native 中位数 ≥ 0.5 ms」筛参与项，等于让测量结果反向定义"承诺覆盖哪些项"。同一台
  机器复跑，贴边的 `conv2d`（基线 0.582 ms）只要抖到 0.5 ms 以下，参与项数就从 15 变 14，
  承诺表里写死的项数与实测必然对不上——评审复跑一次就能看到两个不同的数。
- 判定域改为基线里的显式清单 `cross_backend_items`（`--record` 时按参考耗时定一次并固化，
  当前 15 项）。清单内的项永远在域内；某一轮它快到接近计时器分辨率时记为「分辨率不足」，
  不判违约但逐项列入明细，且一轮超过 3 项即判红——不允许靠"分辨率不足"把判定面积悄悄缩掉。
  清单内的项本轮没测到，是证据缺口，判红而不是当成"不在域内"放行。
- 老基线没有清单时退回按**基线参考值**判定（仍不是按本次测量值），并在明细里提示 `--record` 重建。

### 测试

- `scripts/check_perf_commit.mjs --self-test` 新增 3 项断言：同一份基线下把 native 的
  `max_pool2d` 从 0.10 ms 抬到 0.55 ms，清单项数必须不变（改前 12→13 红，改后恒为 12）；
  清单内项缺数据必须判红；清单内四项同时掉到分辨率以下必须判红。
- 真实基线（15 项清单）跑 0.1.242 批次：`清单 15 项、判定 14 项（conv2d 分辨率不足），
  最差 randn 1.89×`，PC-1..PC-5 全绿。

## [0.1.241] - 2026-12-24

### 修复

- **两个 BCE 的 target 门放过 `NaN` 标签**：`bce_loss` 与 `bce_with_logits_loss` 都用越界式判据
  `t < 0.0 || t > 1.0`，而 `NaN` 与任何数的比较都是假，两扇门同时放过。探针：
  `bce_loss(pred=[0.5,0.5], target=[NaN,0])` 返回 `loss = NaN`、`grad = [NaN, 1]`；
  logits 形式返回 `loss = NaN`、`grad = [NaN, -0.25]`；同门下的 `1.5` / `-0.5` / `±inf` 都已被拒。
- 标签来自数据，一个缺失标注强转成浮点就是 `NaN`：整个 batch 的 loss 变 `NaN`，下一步所有参数都拿到
  `NaN` 更新，而梯度里只有那一项是 `NaN`，从输出看不出问题在标签。
- 两处改成闭区间的正向写法 `!(t >= 0.0 && t <= 1.0)`，区间与消息都不变。
- 同目录的 `cross_entropy` / `nll_loss` 早在 0.1.228 就拒了 `NaN` 类别下标，但靠的是
  `raw != raw.floor()` 而不是值域判据——一道门挡住不代表同族都挡住了。

### 测试

- 新增 `ops/bce_target_nan_sprint92_wbtest.mbt`：2 项（两扇门的 `NaN` 收集式、闭区间端点 `0.0`/`1.0`
  的 loss 与梯度数值对照 + `1.5`/`+inf` 仍拒）。改前 1 红（`["no error", "no error"]`），改后全量 1188/1188。

## [0.1.240] - 2026-12-24

### 修复

- **三个调度器的 `min_lr` 地板放过 `NaN`**：`CosineAnnealingLR`、`WarmupCosineLR`、`ReduceLROnPlateau`
  都用越界式判据（`min_lr < 0.0 || min_lr >= base`），而 `NaN` 与任何数的比较都是假，三处同时放过。
  地板不只是末尾语义：余弦族每个 epoch 的速率都是 `min_lr + (base - min_lr) * (…)`，
  一个 `NaN` 地板让 epoch 0 之后的每一步都用 `NaN` 学习率；plateau 在降到地板那一步把 `current` 变成 `NaN`。
- 三处改成正向写法 `!(min_lr >= 0.0 && min_lr <(=) base)`，区间与消息都不变。0.1.233 修的是
  `base` / `gamma` / `factor` 的 `NaN`，`min_lr` 因为比较形状不同被漏在那一轮之外。

### 测试

- 新增 `optim/min_lr_nan_sprint91_wbtest.mbt`：2 项（三处 `NaN` 的收集式、`min_lr == base` 的端点语义
  与合法值的数值对照）。改前 1 红（`["no error", "no error", "no error"]`），改后全量 1186/1186。

## [0.1.239] - 2026-12-24

### 修复

- **`train.save` 能写出自己读不回来的检查点**：`lr` 以 JSON 数字落盘，而 `NaN` / `+inf` 只能写成
  字符串哨兵 `"NaN"` / `"Infinity"`，读回用的 `document_number` 只收 `Json::Number`。原判据
  `lr <= 0.0` 对这两个值都为假（与 `NaN` 的比较恒假，`+inf` 也不小于 0），于是第 1000 步存下的
  文档在恢复时报 `IoError: training state has no numeric field lr`。
- 改成正向且带上界的判据 `!(lr > 0.0 && lr < 1.0 / 0.0)`，消息
  `training learning rate must be finite and positive`；`peek` 的同一个判据一并改成正向写法
  （消息不变，仍是 `training state records lr=…`）。

### 测试

- 新增 `train/checkpoint_lr_sprint90_wbtest.mbt`：2 项（`NaN` / `+inf` / `-inf` / `0.0` / `-1.0`
  五条收集式、三个有限值的往返与旧哨兵文档的 `IoError` 对照）。改前 1 红（`["no error", "no error",
  "…must be positive" ×3]`），改后全量 1184/1184。

## [0.1.238] - 2026-12-24

### 修复

- **`BatchNorm2d` 的两扇门都不查输入秩**：
  - `update_running` 是 `pub`，直接读 `shape[1]`..`shape[3]`。传 rank-1 会越界，在 wasm 上是
    `RuntimeError: unreachable`——**整个测试进程崩掉**。`apply` 里那句 `ops.batch_norm` 的秩检查护不住
    直接调用的路径。
  - `apply` 的 eval 分支把 running 统计 reshape 成 `[1,c,1,1]` 再广播：rank-2 `[2,2]` 输入被广播成
    `[1,2,2,2]` 的 **8 个元素**输出，元素数翻倍、无报错。
- 两处各加一句 4 秩检查：`BatchNorm2d expects a 4-D tensor`（`apply`）与
  `BatchNorm2d running statistics need a 4-D tensor`（`update_running`）。后者因此多了 `raise` 标注。
  `ops.batch_norm` 的 `batch_norm expects a 4-D tensor` 保持不变（两扇门各报自己的名字）；`BatchNorm1d`
  委托 `BatchNorm2d`，一并继承。

### 测试

- 新增 `nn/batchnorm_rank_sprint89_wbtest.mbt`：3 项（eval 两种 rank-2 形状的收集式、`update_running` 四种
  秩的收集式、rank-4 对照）。改前 eval 两例回 `["", ""]`、`update_running` 那条直接 `unreachable`；
  改后全量 1182/1182（改前 1179/1182，2 红）。

## [0.1.237] - 2026-12-24

### 修复

- **`Embedding::load_table` 只比形状、不比 dtype**：装载是逐元素拷贝，所以表里的值直接成为权重。传一张 `i32`
  表会得到 `[1, 2, 3, 4, 5, 6, 7, 8]` 这样的 f32 权重，`apply([0,2])` 回 `[1, 2, 5, 6]`——整数被当成向量，
  没有任何提示。
- 装载器现在要求浮点表：`i32` / `i64` / `bool` 报
  `InvalidArgument: Embedding table must hold floating-point values, got i32`（消息带实际 dtype）。
  `f32` / `f16` / `bf16` 表仍然合法——低精度浮点的值在 `f32` 权重里精确可表示，与检查点装载的口径一致。
  校验在拷贝之前，被拒的装载不写入任何元素。

### 测试

- 新增 `nn/embedding_table_dtype_sprint88_wbtest.mbt`：1 条三路收集式（`i32` / `i64` / `bool`，一次看到
  `["", "", ""]`）+ 1 条对照（`f32` 表逐位相等、`f16` 表装后 dtype 仍 `f32`、`apply` 回填正确）。
  全量 1179/1179（改前 1177/1179，1 红）。

## [0.1.236] - 2026-12-24

### 修复

- **`ops.layer_norm` / `ops.batch_norm` 的 `eps~` 完全不校验**：前四轮把 `eps` 的值域一层层收到 `nn` 层的
  三个构造器上，但这两个公开算子自己收 `eps`，一处都没查。直接调用时：`NaN` / `-1` → 整层 `NaN`，
  `+inf` → **整层全 0**（`sqrt(var + inf) = inf`），而 `batch_norm` 折出的统计值仍是正确的。
- 两个入口补上和 `nn` 层同一条判据 `!(eps >= 0.0 && eps < 1.0 / 0.0)`，消息
  `layer_norm eps must be finite and non-negative, got ...` / `batch_norm eps must be finite and non-negative, got ...`；
  `eps = 0.0` 与默认 `1e-5` 保持合法。

### 测试

- 新增 `ops/norm_eps_sprint87_wbtest.mbt`：1 条六路收集式用例（两个入口 × `NaN`/`-1`/`+inf`，一次看到
  `["", "", "", "", "", ""]`）+ 1 条对照（`eps = 0.0` 与默认值仍归一化）。全量 1177/1177（改前 1175/1177，1 红）。

## [0.1.235] - 2026-12-24

### 修复

- **`eps = +inf` 被放行，导致整层输出静默全 0**：0.1.231/0.1.234 的判据 `!(eps >= 0.0)` 只看下界，
  `+inf` 通过后 `sqrt(variance + inf) = inf`，`BatchNorm2d` 的 train 与 eval 两条路径都把整层除成 0。
  最阴的一点是 **running buffers 仍是正确的统计值**（实测 `running_mean = 0.15`、`running_var = 0.9333`），
  没有 `NaN`、没有异常，只有这一层不再传递信息。`LayerNorm` / `GroupNorm` 同。
- 判据收紧成「有限非负」：`!(eps >= 0.0 && eps < 1.0 / 0.0)`，`NaN`、负值、`+inf` 三档一起挡；
  `eps = 0.0` 与所有有限非负值仍合法。三个类的消息统一为 `... must be finite and non-negative, got ...`。

### 测试

- 新增 `nn/eps_inf_sprint86_wbtest.mbt`：1 条四类收集式用例（一次看到四处都放行 `+inf`）+ 1 条对照；
  两处既有测试（`batchnorm_params_sprint82` 三条、`norm_eps_sprint85` 四条）的文案断言随之更新，变严不变松。
  全量 1175/1175（改前 1173/1175，1 红）。

## [0.1.234] - 2026-12-24

### 修复

- **`LayerNorm` / `GroupNorm` 的 `eps` 没有值域**（承接 0.1.231 只修了 `BatchNorm2d`）：`eps` 进
  `sqrt(variance + eps)`，`NaN` 让整层输出全 `NaN`、`-1` 让所有方差小于 1 的行变 `NaN`、`+inf`
  **静默返回全 0**（输出有限、看着像正常）。两条都改成 `!(eps >= 0.0)`，`eps = 0.0` 仍合法。
- **`LayerNorm::new(0)` 能建出 `gamma.numel() = 0` 的层**，`apply` 要到很远的地方才报 `ShapeMismatch`；
  负数则借 `ones([-1])` 报「形状写错」的口径。改为构造时判 `normalized_shape < 1`，消息是
  `LayerNorm needs a positive normalized_shape`。

### 测试

- 新增 `nn/norm_eps_sprint85_wbtest.mbt`：3 条值域用例（收集式，一次看到两个值都未拒）+ 1 条对照
  （`eps = 0.0` 与默认 `1e-5` 的输出逐位不变）；全量 1173/1173（改前 1169/1173，3 红）。

## [0.1.233] - 2026-12-24

### 修复

- **区间判断改成「在内才放行」的剩余六处**（承接 0.1.232）：`NaN` 与任何数比较都为假，所以写成「越界才报错」的判断对它是放行的。
  - `Dropout::new(NaN)` 曾让遮罩比较 `rand >= NaN` 恒假，整层静默丢弃全部元素；
  - `StepLR` / `ExponentialLR` / `CosineAnnealingLR` / `LinearWarmup` / `WarmupCosineLR` 的 `base` 与 `gamma`、`ReduceLROnPlateau` 的 `base` / `factor` 曾接受 `NaN`，之后每次调度把学习率乘成 `NaN`；
  - `uniform_lr_scale` / `grouped_lr_scale` / `lr_scale_or_ones` 的缩放松开 `NaN`，整组参数一步污染；
  - `EarlyStopping::new(min_delta = NaN)` 曾让 `loss < best - NaN` 恒假，停止器永不触发也永不报错；
  - `arange(step = NaN)` 曾让 `ceil((end - start) / step)` 得 `NaN`、`NaN.to_int()` 得 0，**静默返回空张量**——与「区间本来就空」无法区分。
- 端点语义一处没动：`Dropout` 的 `p ∈ [0, 1)`、`gamma ∈ (0, 1]`、`factor ∈ (0, 1)`、`min_delta >= 0`、`step > 0` 与既有全部合法值行为不变。

### 测试

- 新增 4 个文件、11 项（7 条构造即拒 + 4 条对照）：`nn/dropout_nan_sprint84_wbtest.mbt`、`optim/schedulers_nan_sprint84_wbtest.mbt`、`train/early_stop_nan_sprint84_wbtest.mbt`、`tensor/arange_nan_sprint84_wbtest.mbt`；全量 1169/1169（改前 1162/1169）。

## [0.1.232] - 2026-12-24

### Fixed

- 优化器包的所有值域判断都写成「越界才报错」，而 `NaN` 与任何数的比较都是 `false`——它永远"不在界外"。
  于是 `SGD::new(ps, 0.1, momentum = 0.0 / 0.0)` 构造成功，`step()` 的第一步把速度缓冲写成 `NaN`，
  再一步 `p = p - lr * v` 就让每个参数都是 `NaN`，此后不会再恢复。这正是 0.1.231 在 `BatchNorm2d` 上
  挡掉的那条单向污染，区别在于它这次穿过的是一段已经写了校验的代码。
- 同一形态共 12 处：`SGD::new` 的 `lr`/`momentum`、`SGD::set_learning_rate`、`clip_grad_norm` /
  `clip_grad_norm_per_param` / `clip_grad_value` 的上限、`RMSprop::new` 的五条边界与它的 `set_learning_rate`、
  `Adam::new` 的 `lr`/`betas`、`adamw` 的 `lr`、`Adam::set_learning_rate`。改法只是形态：
  `!(x > 0.0)`、`!(m >= 0.0 && m < 1.0)`——**区间端点一个没动**（`momentum = 1.0` 仍在外、`eps = 0` 仍被
  RMSprop 拒），所以既有用例全部照旧。
- `Adam::new` 另有两条**根本没查**：`eps`（`step` 里 `lr * m_hat / (sqrt(v_hat) + eps)`，负值让分母变 0
  或变号）与 `weight_decay`（L2 一支里负值等于把权重推向增长）。`adamw` 此前只查学习率，现在补齐
  `betas`/`eps`/`weight_decay`。

### Docs

- `docs/acceptance.md` 第 84 节记下 `NaN` 穿过区间判断的机制、12 处清单、六条见证与 RED 记录；
  `docs/errors.md` 补 10 条消息（此前只登记过 `SGD learning rate`）；`docs/limits.md` 训练语义表新增
  「区间要写成『在内才放行』」；`docs/architecture.md` 的 `optim` 测试行补 6 项（39 → 45）。
  `nn/dropout`、调度器、`tensor/create` 的 `step`、`early_stop` 的 `min_delta` 是同一形态的未修处，已记台账。

## [0.1.231] - 2026-12-24

### Fixed

- `BatchNorm2d::new` 的两个超参没有值域，`BatchNorm1d::new` 跟着一起没有。`momentum` 是
  `(1 - m) * old + m * new` 的系数，出了 `[0, 1]` 就从滑动平均变成滑动外推：`2.0` 是 `-old + 2 * new`，
  `[1,3]` 折出 4.0、再折 `[5,5]` 得 6.0、再折 `[1,1]` 得 -4.0（超调、变号、持续发散）；`-0.5` 折出 -1.0，
  一个批次里从未出现过的均值（方向反了）；`NaN` 一步就把 `running_mean` 写成 `NaN`——正是 0.1.230 在数据侧
  关掉的那条单向污染，只是从参数侧进来，早一步。
- `eps` 是根号下的加数 `sqrt(running_var + eps)`。`eps = -1` 时 `running_var = 1` 让根号变成虚数，
  `ops.sqrt` 如实报 `NaN`，`eval` 于是零除零、整层输出 `NaN`；`eps = NaN` 走分母直接做到同一件事。
- 现在两个都在构造函数里判：`momentum ∈ [0, 1]`、`eps >= 0`，`NaN` 一并拒绝（`!(x >= lo)` 对 `NaN` 为真，
  不需要单独分支）。问题不在某一批数据而在层的整个生命周期，所以「等第一批出错再说」等于每一批都错一次。
  `eps = 0.0` 仍合法（它是下溢护栏，三轮测试靠它钉精确算术），`momentum = 0` 冻结、`= 1` 直接替换都照旧。

### Docs

- `docs/acceptance.md` 第 83 节记下两个超参越界时的实测走向、为什么构造即判、与 0.1.230 的同一句判据、
  七条见证与 RED 记录；`docs/errors.md` 补两条消息；`docs/limits.md` 训练语义表新增一行；
  `docs/architecture.md` 的 `nn` 测试行补 6 项（57 → 61）。`LayerNorm` / `GroupNorm` 的 `eps` 是同一件事的
  未修处，已记台账。

## [0.1.230] - 2026-12-24

### Fixed

- `BatchNorm2d::update_running` 把每通道的和除以 `count = N * H * W` 折进滑动统计，而 `0.0 / 0.0` 是 `NaN`。
  一批空数据走过之后，动量混合写成 `(1 - momentum) * running_mean + momentum * NaN`，即 `NaN`，而
  `cast_value(NaN)` 对每个 dtype 仍是 `NaN`——一次单向注入，这个层在本进程剩下的生命里都带着一个不是数的
  均值。`running_var` 一点没动（`count > 1` 那一支不会进），于是层里并排放着合理的方差与坏掉的均值，
  `eval` 读两者、把每个激活归一化成 `NaN`。训练那一步不报错：`ops/batch_norm` 只查秩与 `gamma`/`beta`
  长度，`N = 0` 时算出的 `NaN` 落在 `numel == 0` 的输出缓冲里、一处也没写，症状延后到下一次 `eval` 才出现。
  现在 `count == 0` 直接返回、两个统计都不折——与 0.1.226 对 `count == 1` 的处理是同一句话的下一格
  （一个样本钉住均值、钉不住散布；零个样本什么都钉不住）。`hw == 0` 是同一件空，从另一个因子进去。
  `BatchNorm1d` 复用同一个 `update_running`，一并修好。

### Docs

- `docs/acceptance.md` 第 82 节记下 `0.0/0.0` 的注入路径、训练那一步为何不报错、与 S77 `count == 1`
  的关系、四条见证与 RED 记录；`docs/limits.md` 训练语义表新增「空批不折统计」一行；
  `docs/architecture.md` 的 `nn` 测试行补 4 项（53 → 57）。

## [0.1.229] - 2026-12-23

### Fixed

- `accuracy`、`top_k_accuracy` 与 `confusion_matrix` 用 `target.data[i].to_int()` 直读标签。上一版把两个
  损失函数的同一处修好了，这三个读者没有。指标做的是**相等比较**，所以 `to_int` 的向零截断不会报错，
  只会把结果算高：`accuracy([0], [-0.5])` 返回 `1.0`——`-0.5` 截断成 `0`，正好等于预测的 `0`，一次
  不存在的命中被记上了；`1.5` 截断成第 1 类；`top_k_accuracy` 的 `-0.25` 同理。`confusion_matrix` 是
  真正可达的那一个：它只读 logits、前面没有一次损失会先拒收这批标签，`-0.5` 被归进第 0 行之后，
  混淆矩阵看上去预测正确。现在三者共用一个私有助手 `whole_class`（`train/metrics.mbt`，同包跨文件可见）：
  先判整性（`raw != raw.floor()` → `InvalidArgument: accuracy target class -0.5 is not an integer`，
  前缀是调用方的名字），再按 `Int32` 上界防御，最后才转换；范围仍由知道类别数的调用方判
  （`confusion_matrix` 原有的 `target class ... outside [0, C)` 一字未改）。`epoch_run.mbt::targets_i32`
  保留直读并补上注释：它的三个调用者都先在同一批标签上算过损失，分数标签走不到它。

### Docs

- `docs/acceptance.md` 第 81 节记下三个读者的截断后果、可达性表（哪条路径前面有损失）、`whole_class`
  与 `ops.class_index` 为什么不合并、RED 记录（四条红全是"没报错"而不是算错值）；`docs/limits.md`
  训练语义表新增「指标读标签也要整」一行，并把「类别下标必须整」里"`train` 侧仍直读"的旧话去掉；
  `docs/errors.md` 的 `target class` 行补上三个指标入口；`docs/architecture.md` 的 `train` 测试行补 4 项
  （21 → 25）。

## [0.1.228] - 2026-12-23

### Fixed

- `cross_entropy` 与 `nll_loss` 用 `target.data[i].to_int()` 取类别下标，再对**截断后的整数**做范围检查。
  `to_int` 向零截断，所以 `1.5` 静默变成第 1 类、`-0.5` 变成第 0 类（一个同时越界又非整数的标签通过了
  `cls < 0`）、`NaN` 同样变成第 0 类。现在两处先判整性（`raw != raw.floor()` → `InvalidArgument:
  cross_entropy target class 1.5 is not an integer`）、再判范围（`0 <= raw < C` → 旧的
  `target class 5 outside [0, 3)` 一字未改），两次都拿原值比，最后才转换；前向与两个反向闭包共用一份
  校验过的 `idx` 数组。这与 `ops/embed` / `ops/gather` 对下标的既有口径一致（"an index tensor holds
  integers"），此前只有两个损失函数没有这条检查。

### Docs

- `docs/acceptance.md` 第 80 节记下三种截断后果、与 `embed`/`gather` 的关系、RED 记录（含第 5 条用例
  自己先红的两处前提错）与 `train` 侧的残余口径；`docs/limits.md` 训练语义表新增「类别下标必须整」一行；
  `docs/architecture.md` 的 `ops` 测试行补 4 项（67 → 71）。

## [0.1.227] - 2026-12-23

### Fixed

- `BestWeights::restore` 与 `ParameterAnchor::restore`/`matches` 校验的是**元素个数**，而两处 docstring
  写的是"checks the parameter shapes"。`[2, 3]` 与 `[3, 2]` 都装 6 个值，所以转置过的模型能通过检查，
  拿到一份按错顺序铺进去的参数——大小对、dtype 对、含义错；`matches` 正是 `RateSweep` 用来问"这个
  起点还能不能放回去"的那句话，对转置模型答"能"。现在两处都逐轴比较形状，错误消息给出两侧的形状
  （`best snapshot tensor 0 is [2, 3] but the parameter is [3, 2]` /
  `anchor tensor 0 is [2, 3] but the model is [3, 2]`）。
- 两条回写路径都把快照里的 `Double` 直接赋给 `data[j]`，不走 `DType::cast_value`。同形状跨 dtype 的
  交接（`f32` 训练 → `f16` 部署）因此会把 `0.1` 写进 `f16` 参数，而那个 dtype 表示不了它，下一次
  存盘/读盘就变成 `0.0999755859375`。这与 0.1.220 给 `load_parameters` 立的规矩同源。
- **接口变化**：`BestWeights.sizes` / `ParameterAnchor.sizes : Array[Int32]` →
  `shapes : Array[Array[Int32]]`（公开结构体字段）。

### Docs

- `docs/acceptance.md` 第 79 节记下"个数不是形状"与跨 dtype 回写、RED 记录与那条测试自己的前提错；
  `docs/limits.md` 训练语义表新增「快照回写要认形状」一行；`docs/architecture.md` 的 `train` 测试行
  补 4 项（17 → 21）。

## [0.1.226] - 2026-12-23

### Fixed

- `BatchNorm2d` 把**有偏**方差（`accs / count`）折进了 `running_var`，而有偏那一份只该用于前向归一化：
  `running_var` 要的是总体方差的无偏估计（`accs / (count - 1)`，`torch.nn.BatchNorm2d` 的
  "running estimates ... unbiased variance estimate"）。`eval` 按 `sqrt(running_var + eps)` 归一化，
  所以 eval 激活相对训练态被放大 `sqrt(count/(count-1))`——`count=2` 时 41%、`count=16` 时 3.3%。
  `count == 1` 时无偏估计不存在（`0/0`），原来折进去的 `0` 等于用一个样本断言"没有散布"，现在
  只折均值、`running_var` 保持原值。`BatchNorm1d` 走同一个 `update_running`，一并修好。

### Docs

- `docs/acceptance.md` 第 78 节记下两条方差口径、放大倍数与 `count == 1` 的处置；`docs/limits.md`
  训练语义表新增「BatchNorm 的两个方差」一行；`docs/architecture.md` 的 `nn` 测试行补 5 项。

## [0.1.225] - 2026-12-23

### Fixed

- `numerics` 的三条精度声明实测都对不上：`approx_exp` 写 `~1.2e-7`、实测 `1.61e-7`；`fast_tanh` 写
  `~5e-8`、实测 `6.20e-8`；`fast_tanh` 还说指数自身的误差是 `~1e-13`，而 `fast_exp` 自己的声明是
  `1e-11`（实测 `9.4e-12`）。算法一行没改，改的是"写一个数"与"量一个数"的区别：三条 docstring
  现在写的是量出来的上限 + 最差点，并由 `numerics/precision_bounds_sprint76_wbtest.mbt` 钉住。
- `numerics/tanh.mbt` 首段 docstring 里的字面 `\n` 残留清掉。

### Docs

- `docs/acceptance.md` 第 77 节记下三条声明的原值、实测值与最差点；`docs/architecture.md` 的
  `numerics` 测试行补 4 项。

## [0.1.224] - 2026-12-23

### Fixed

- `on_nonfinite=ZeroGrads` 之前走的是 `@tensor.zero_grads(params)`，而那个函数把 `grad` 置成
  `None`（它是每批开头的复位）。所有优化器把 `None` 读成"这个参数没参与这一批"、整段跳过，于是
  "零梯度走一步"实际是"什么也没走"：动量缓冲冻结、weight decay 不应用、Adam 一阶/二阶矩不动——
  而 `steps` 照样 `+1`，Adam 的偏差修正下标 `t` 因此被一步没发生的步吃掉，害得**下一次真实步**被
  错的下标修正。0.1.223 文档里"动量/二阶矩照常衰减"的说法在那一版并不成立。现在改为把梯度元素清零。
- `docs/limits.md` 与 `docs/acceptance.md`（第 75/76 节）记下这条错话与它的修法，`docs/usage.md`
  的 `on_nonfinite` 说明同步。

### Added

- `Tensor::zero_grad_values`：保留 `grad` 的前提下把它的值填 0——"这一步梯度为零"与"这一步没有
  梯度"从此是两个可区分的操作。

## [0.1.223] - 2026-12-23

### Added

- `on_nonfinite~ : NonfiniteGrad` 进四个 epoch 驱动（`train_epoch` / `train_epoch_accum` /
  `train_epoch_mse` / `train_epoch_mse_accum`）与全部 11 个 `fit*` 包装：`Step`（默认，照旧 step）、
  `SkipBatch`（丢掉该批）、`ZeroGrads`（清零后 step）。此前驱动层写的是
  `ignore(clip_grad_norm(params, clip_norm))`——裁剪算出的范数被扔掉，等于无论梯度是不是
  `inf`/`NaN` 都照样落地。
- 四个报告结构新增 `skipped`（`EpochReport` / `AccumEpochReport` / `RegressionEpoch` /
  `RegressionAccumEpoch`，各带访问器，两个 `to_*` 映射同步带上）。

### Changed

- 报告的 `batches` 现在是**真正走过的步数**：`train_epoch` / `train_epoch_mse` 之前报批数，
  与 `train_epoch_accum` / `train_epoch_mse_accum` 报步数不一致。默认 `Step` 下两者相等，
  只有 `SkipBatch` 才分叉。

### Fixed

- `fit` 系列在溢出批上的死法：`History::append` 拒绝非有限 loss，运行在**报账那一步**抛错，
  离造成它的梯度隔着好几帧。`on_nonfinite=SkipBatch` 让这一轮跑完并把丢了哪几批说清楚。

## [0.1.222] - 2026-12-23

### Fixed

- `clip_grad_norm` / `clip_grad_norm_per_param` 在 `inf` 梯度上把梯度变成 `NaN`：范数是 `inf` 时
  `max_norm / (inf + 1e-6)` 是 `0`，`inf * 0 = NaN`，同一张量里**有限的元素也被一起抹成 0**
  （`1.0 * 0 = 0`）——恰在裁剪存在的场景（反向溢出要救的一步）里既没把范数压进 `max_norm`，又毁掉
  还好的那部分；`per_param` 变体还按 `max_norm` 记账，返回值谎报"已裁到 1"。现在非有限范数
  **不缩放、如实返回 `inf`**（`NaN` 梯度本来就原样穿过），由调用方决定丢步、清零或终止。
  代价写在 `docs/limits.md`：调用方若忽略返回值，下一步会写出 `±inf` 权重（此前是 `NaN`）。

## [0.1.221] - 2026-12-23

### Changed

- **基准的测量口径换成"轮长跟着工作量走 + 报最快轮"**：`cmd/bench` 每行先热身、再标定，
  按 `plan_iterations` 把一轮定到至少 20 ms 的工作（5–50000 次迭代），重复 5 轮取最快的一轮。
  此前是固定 5 次迭代、报平均值：`mlp graph: verify` 一行只值 1 µs，5 次合计 5 µs，一次调度
  抖动就让数字翻倍；`add` 那行 5 次已 5 ms——同一个次数伺候不了两端。输出格式（`name: N ms/iter`）
  不变，所以 `scripts/check_bench.mjs` / `check_perf_commit.mjs` 的解析不受影响。
- **性能门禁的判定改成能识别噪声的**：PC-1/PC-2 的比值取 N 次的中位数（取最小值等于把噪声
  单向翻译成"跌破承诺带"）；PC-3 的逐项阈值抬到 `max(1.35, 该项实测重复性)`，天花板
  `noise_compensation_max_ratio` = 2.0；采样数与基线 `samples` 不一致、噪声超天花板、
  半数以上项同时超预算（整机降速）三种情况一律判"不可判定"并指明下一步，而不是红/绿二选一。
  `--record` 现在把每项的实测重复性写进基线的 `noise` 字段。参考机采样数从 3 提到 5。
- `docs/perf-baseline.json` 按新口径重录（`min-of-5`，31 + 31 条度量，含机器指纹）。

### Fixed

- 门禁的假红：0.1.220 收尾时同一份 HEAD 连跑五次性能门禁只绿一次，`IR execute` 那轮实测
  0.0135–0.0257 ms（1.9×）而预算是 1.35×，`scaling add` 的 big/small 比在 2.44–4.14 之间摆动
  （承诺带下界 2.8）。同一份代码在旧 tag 的 worktree 上复现，故障在测量不在算子。按新口径，
  同一份 HEAD 连跑三轮完整门禁（每轮 5 + 5 份输出）全部 `exit 0`。

## [0.1.220] - 2026-12-23

### Fixed

- `load_parameters` 校验形状却把载荷里的 `Double` 直接写进活参数的 `data`，于是 `f16` 参数能装下
  `f32` 才表示得出的值（`0.1` 而不是 `0.0999755859375`）：不报错，且「存 → 装 → 再存」不是不动点，
  每往返一轮值就被舍入一次。现在写回走 `target.dtype.cast_value`，与库里其它每条写入路径一致；
  载荷 dtype 与参数 dtype 不同不再意味着跳过转换（对应 PyTorch `copy_` 的转换语义）。

## [0.1.219] - 2026-12-23

### Changed

- **`Tensor::copy` 接上自动微分链路（语义变更）**：它保留 `requires_grad=true` 却不挂闭包，于是
  副本是个「声称要梯度的叶子」——`backward()` 不报错，副本收下梯度，源张量什么也拿不到
  （`x.grad` 保持 `None`），训练跑起来了而参数不动。四个存储入口里 `detach` / `contiguous` 明确断链、
  `to` 明确接链，只有 `copy` 取了两头最坏的组合。现在 `copy` 与 `to` 一致：独立缓冲 + 接链路，
  `no_grad` 下不记录。要独立缓冲且断链用 `detach().copy()` 或 `no_grad` 里的 `copy`；
  直通估计用 `tracked_output`（`tensor/autograd_sprint39_wbtest.mbt` 里 `copy()` 的旧断言随之改写）。
- **`argmax` 的下标改为 `i32`（语义变更）**：此前用输入的 dtype 存下标，`bool` 把非零折成 1
  （`argmax([0,0,1])` 答 1，而最大值在 2），`f16` 超过 2048 只能存偶数（4100 元素、最大在 4099 时答
  4100，比最后一个合法下标还大）。`topk` 的下标一直是 `i32`、`row_argmax` 返回 `Array[Int32]`，
  `argmax` 是唯一的例外。`.data[0]` 仍是下标本身，只是不再随输入 dtype 漂移。

## [0.1.218] - 2026-12-23

### Fixed

- **`cat` 在首块为空时静默拼错值**：块偏量是 `chunk * 前序轴 0 之和`，而 `chunk` 取自
  `first.numel() / first.shape[0]`——唯一保护是「`shape[0] == 0` 时除以 1」，于是
  `cat([zeros([0, 3]), ones([1, 3]), twos([1, 3])])` 的偏量全是 0：最后一块胜出、前面被覆盖、
  尾部留 0，返回 `[2, 3]` 却装着 `2,2,2,0,0,0`。现在尾部乘积直接由形状算（与轴 0 大小无关），
  四块连拼也逐块落位。
- **`cat` 不接受 rank-0 输入，而是越界读 `shape[0]`**：空形状数组的 `[0]` 以 `PanicError` 结束
  进程（`0xc0000409`，`catch` 不到）。现在报 `InvalidArgument: cat needs at least one axis`。
- **`cat` 不校验 dtype / device，且不参与自动微分**：结果取第一个块的 dtype，把 `f32` 的 3.7
  静默截成 3（现报 `DTypeMismatch: cat requires equal dtypes`），跨设备输入被当作「已经在那儿」
  （现报 `cat requires equal devices`）；更严重的是它走 `Tensor::from_data` 而不是
  `tracked_output`，`requires_grad` 恒为 false——用 `cat` 拼批次的模型被无声切断，
  `backward()` 抛 `backward() called on a tensor that does not require grad`。同一对输入
  `concat` 给每个元素 2，`cat` 一个梯度都给不到；现在两者一致，反向按前向写数据的同一组偏量切片。

## [0.1.217] - 2026-12-23

### Fixed

- **元素数超出 `Int32` 的形状被静默接受，装出一个形状与缓冲区不一致的张量**：`numel` 在 `Int32`
  里连乘，`[65536, 65536]`（`2^32`）回绕成 `0`，于是 `zeros([65536, 65536])` 返回「形状说四十亿
  元素、缓冲区为空」的张量，`zeros([65536, 65537])` 回绕成 65536——而 `from_data` 的长度校验用的是
  同一个回绕值，两处错误正好抵消，谁都不报错。现在 `numel` 用 `Int64` 累乘并在越限时抛
  `InvalidArgument: shape [...] needs N elements, above the 2147483647 limit`：`data` 用 `Int32`
  寻址，超过就没有合法下标。`0` 轴仍然短路为 `0`（`[65536, 65536, 0]` 是合法的空张量），负轴仍是
  第一句拒绝。
- **广播里也能踩到同一条路**：`zeros([65536, 1])` 与 `zeros([1, 65536])` 各 65536 个元素，广播结果
  却是 2^32 个元素，而 `broadcast_shape` 只合并轴、从不乘。现在它在返回前问一次 `numel`，用同一句
  文案拒绝；不能广播仍是 `ShapeMismatch`，两种错不混。
- **图上的声明同样被拒**：`Graph::add_node` 在声明处调 `numel`，带不可索引节点形状的文档
  `graph_from_json_string` 直接加载失败——文档是要被存下来和交付的，没有一个节点能存在的文档不该能加载。

## [0.1.216] - 2026-12-23

### Fixed

- **`uniform` 的非法区间直接结束进程**：采样器 `@random.Rand::double` 的前提是
  `min < max`，而 `uniform` 把 `low`/`high` 原样递下去，于是 `uniform([2], 3.0, 1.0)`、
  `uniform([2], NaN, 1.0)` 与 `uniform([2], 2.5, 2.5)` 都以 `PanicError`（`0xc0000409`）
  结束进程——不是 `TorchError`，调用方 catch 不到。现在三种输入都在采样前裁决：非有限
  边界先拒（`NaN` 会让顺序比较两边都假，`[Infinity, Infinity]` 又能通过顺序检查），
  `low > high` 之后拒且文案带两侧取值，`low == high` 是合法的单点区间、返回常量且不消耗
  随机流。参数校验先于空形状早退。
- **`uniform` 缺 `device~`**：它是唯一不带这个参数的构造器（`rand` / `randn` / `zeros` /
  `full` 都带），`device~` 已补齐；`.mbti` 的位移是这一处。

### Changed

- **负轴从右数，视图算子补齐**：`transpose` / `unsqueeze` / `flatten_from` 此前拒绝
  `dim < 0`，而 `narrow` / `softmax` / `mean_dim` / `sum_dim` / `concat` / `stack` /
  `gather` 一直把 `-1` 读成末轴，IR 的 `dim_of` 也先加秩再查范围。于是同一份图
  **声明得通、执行不通**：`Transpose(d0=-1)` 推断出 `[3,2]`，执行时把裸 `-1` 递给 eager
  核并抛 `InvalidArgument: transpose dimension out of range`。三个视图算子现在统一为负轴
  从右数（`unsqueeze` 的窗口是 `[-rank-1, rank]`），越界文案不变，梯度按解析后的轴路由。
  这是本库第一处**语义变更**：`transpose(-1, 0)` 在 0.1.215 及之前是报错，现在是合法调用。

## [0.1.215] - 2026-12-23

### Fixed

- **空批次的注意力直接结束进程**：`scaled_dot_product_attention` 逐批计算后从 `heads[0]`
  开始拼接，`B = 0` 时读的是空数组的第 0 个元素，进程以 `PanicError` 退出——不是
  `TorchError`，调用方 catch 不到。其它算子（`conv2d`、两种池化、`matmul`、`softmax`、
  `batch_norm`、`layer_norm`、`concat`、`stack`、GRU/LSTM 单元）对同一个输入都返回空张量，
  现在注意力也返回 `[0, T, D]`，dtype 跟随 query。
- **同一个形状在图上同样可达**：IR 的 `Sdpa` 节点由 eager 核执行，空批次在图上也会崩；
  现在形状推断接受 `0` 批、执行返回空张量、图文档往返后形状不变。

## [0.1.214] - 2026-12-23

### Fixed

- **相等的无穷判不等于，异号的无穷判相等**：`Tensor::allclose` 与 `Tolerance::allows` 的
  判据是 `|a - b| <= atol + rtol * |b|`，`b` 为无穷时右侧预算也是无穷（任何值都过），
  两个相等的无穷相减又是 `NaN`（任何比较都为假）。于是 `allclose([inf], [inf])` 为
  `false`、`allclose([-inf], [inf])` 为 `true`——两个方向同时错。现在先裁决非有限值：
  相等（含 `±inf`、`±0`）即通过，其余涉及 `NaN` 或不等无穷一律不通过。
- **全 `NaN` 的缓冲报「零误差」**：`max_abs_diff` / `max_relative_error` 只保留最大值，
  而 `NaN > worst` 恒假，于是全 `NaN` 的输入得到 `0`——唯一一个读起来像「完全一致」的
  错答案。现在遇 `NaN` 位或不等无穷返回 `Infinity`，两个相等的无穷仍报 `0`。
- **跑飞的 checkpoint 认不出自己**：`nn::same_parameters` 走 `allclose`，因此上一版会把
  「权重翻成另一个无穷」的模型判为未变、把诚实 round-trip 判为变了。上面两条修完即一致。

## [0.1.213] - 2026-12-23

### Fixed

- **`F16` / `BF16` 把无穷存成 `NaN`**：`DType::cast_value` 的取整步长由
  `log2(|value|)` 算出，无穷的 `log2` 还是无穷，于是 `round(inf / inf) * inf`
  得 `NaN`——同一个溢出在 `F32` 里是 `Infinity`，在低精度里变成「不是数」。
  `round_to_bits` 现在让 `NaN` 与 `±inf` 直接通过（它们没有尾数可舍入），
  溢出与 `0 * inf` 不再由 dtype 决定。
- **跑飞的张量存不下来**：`serialize` 一直把 `NaN` / `±inf` 写成字符串
  `"NaN"` / `"Infinity"` / `"-Infinity"`（JSON 数字无法承载它们），而
  `deserialize` 只接受 `Number`，于是「写得出、读不回」，报错还是关于文档
  形状的 `data entries must be numbers`。现在读回接受这三种拼写，失败对象
  仍是真正的非数字（`"inf"`、`1e999` 之外的字符串）。
- **`checksum` 对非有限张量被静默跳过**：读端只认 `Number` 的 `checksum`，
  非有限时改以重算的 `sum_all()` 兜底，等于不校验。现在非有限 `checksum`
  要求与数据求和完全一致（`NaN` 配 `NaN`，`±inf` 同号），并新增
  `tensor::json_double` 作为读写两侧唯一的解码口径。
- **优化器动量读不回**：`Adam` 的 `m` / `v`、`SGD` 的 `velocity`、`RMSprop` 的
  `square_avg` 都是裸 `Double` 缓冲，写端用同一套编码、读端却只认 `Number`，
  跑飞后的状态无法 resume。现在与张量数据共用 `@tensor.json_double`。

### Added

- `tensor::json_double`：把 `Number` 与三种非有限哨兵解码为 `Double`，是本库
  写读两侧唯一的口径，供 `tensor` / `optim` 使用。
- `core/nonfinite_cast_wbtest.mbt`（3）、`tensor/nonfinite_roundtrip_wbtest.mbt`（5）、
  `optim/nonfinite_state_wbtest.mbt`（3）：非有限值的 dtype 存取、张量往返、
  `checksum` 校验与优化器状态往返，共 11 条。
- `docs/limits.md`：新增 `F16` / `BF16` 指数范围、序列化非有限值、非有限和的
  完整性检查、优化器动量四条边界。

## [0.1.212] - 2026-12-23

### Fixed

- `ops/elementwise.mbt`: `sqrt` returned `0` for every negative input. The guard
  `if x <= 0.0 { 0.0 }` was written for the gradient at zero (`0.5 / sqrt(0)` is infinite)
  but it also swallowed the whole negative half of the domain, so `sqrt(-1)` and `sqrt(-4)`
  both came back as `0`. A parameter that diverged into the negative therefore turned into a
  plausible zero at every square root instead of producing a NaN someone could see, and
  `sqrt(NaN)` already returned NaN, so the function disagreed with itself about which
  non-numbers it reports. Negative input now yields NaN, with a NaN gradient to match;
  `sqrt(0)` and its zero slope at the origin are unchanged.
- `ops/activation.mbt`: `relu(NaN)` was `0`. `relu` is `max(x, 0)`, and `max`, `min`,
  `argmax`, `row_argmax` and `max_pool2d` all propagate a NaN since 0.1.211 -- so the one
  activation every model has was the single place a NaN could disappear on the way through.
  It now comes out as NaN in both the value and the gradient.
- `ops/embed.mbt`: `embedding_gather` accepted any double as an index. `Double::to_int`
  truncates toward zero and maps NaN to 0, so a token id of `3.5` read row 3 and a diverged
  id of `NaN` silently read row 0 -- through the backward pass, into row 0's gradient. Its
  sibling `gather` has refused non-integer indices since 0.1.203; the embedding lookup now
  raises the same `InvalidArgument: embedding index … is not an integer`, while `+inf` keeps
  reporting as out of range.

### Added

- `ops/domain_edges_wbtest.mbt` (5 tests): the sqrt domain in both directions, the origin
  slope, the NaN/infinity pass-through, and relu's NaN with its gradient.
- `ops/embed_index_wbtest.mbt` (4 tests): the fractional, NaN and negative-fraction indices,
  the still-working whole indices, `+inf`, and the gradient landing on the rows the indices
  named.
- `docs/limits.md`: `sqrt`'s domain, `relu`'s NaN, and the integer rule for index tensors.
- `docs/errors.md`: `is not an integer` for `gather` / `embedding_gather`.

## [0.1.211] - 2026-12-23

### Fixed

- `tensor/tensor.mbt`: `Tensor::max_value` and `Tensor::min_value` were order-dependent in
  the presence of NaN. `NaN > m` and `NaN < m` are both false, so a NaN sitting at
  `data[0]` was returned and a NaN anywhere else was skipped: `max([NaN, 5, 1])` was `NaN`
  while `max([5, NaN, 1])` was `5`, the same three numbers in another order. Both scans now
  return a NaN from any position, which is what `softmax` already did (the NaN enters its
  `exp` and the row sum) and what `bce` relies on when it calls a NaN loss "poison".
- `ops/reduce.mbt`: `argmax` picked the NaN only when it happened to be at index 0. It now
  reports the index of the first NaN, so the answer is a property of the data rather than
  of the storage order.
- `ops/conv.mbt`: `max_pool2d` seeded its window scan with a `-1.0e308` constant instead of
  the window's first element. A window made only of NaN pooled to `-inf` -- a clamp where
  the rest of the library propagates -- and `arg` was left at index 0, so the backward pass
  pushed the gradient at an element that was never the maximum. The scan now starts from
  the window's own first element, a NaN in any corner wins the comparison, an all-`-inf`
  window stays `-inf`, and ties keep the first maximum with the gradient following it.
- `train/metrics.mbt`: `row_argmax` carried the same comparison-only scan as `ops.argmax`,
  so the class it reported depended on the column a NaN sat in -- and accuracy differed
  between two orderings of the same scores.

### Added

- `gradcheck/ops_check.mbt`: 19 rows added to the numerical derivative table, taking it from
  21 to 40 ops: `max_pool2d` (non-overlapping and `stride=1`), `avg_pool2d` with overlapping
  windows, `pad` (the backward is a crop), `gather` and `take_rows` with repeated indices,
  `narrow`, `permute`, `stack`, `concat`, `bmm`, `scatter_add` checked through its source
  operand, `select`, `masked_fill`, `mse_loss`, `nll_loss`, `sum_dim` with `keepdim`,
  broadcast `div`, broadcast `mul` under a reduction, and a transposed `matmul`. These are
  the operators whose gradient lands somewhere other than "one term per input element", so a
  plausible-but-wrong backward no longer passes unnoticed.
- `ops/nan_best_wbtest.mbt`, `train/nan_row_argmax_wbtest.mbt`: the NaN reduction rule and
  the `max_pool2d` window seeding, asserted from every position rather than from one.
- `ops/mask_dtype_wbtest.mbt`: `select` / `masked_fill` refuse a `BOOL` mask against `f32`
  data with `DTypeMismatch: operands have different dtypes: bool vs f32`; the `F32` `0/1`
  mask `equal_mask` produces is accepted and broadcasts per row.
- `docs/limits.md`: the NaN reduction rule, the `max_pool2d` window seeding, the deliberate
  opposite boundary in `topk` / `row_topk` (comparison sort, no NaN propagation) and the mask
  dtype rule are now listed with the tests that pin them.

## [0.1.210] - 2026-12-23

### Added

- `docs/perf-commitment.md` + `scripts/check_perf_commit.mjs` + `docs/perf-baseline.json`:
  the performance commitments are now executable gates rather than prose. PC-1 bounds
  the scaling of add (4x elements), matmul (8x FLOPs) and softmax (4x elements); PC-2
  bounds wasm-vs-native degradation to 5x on metrics above 0.5 ms; PC-3 enforces a
  1.35x regression budget against the recorded baseline on the reference machine; PC-4
  caps the OS peak working set at 24 MiB; PC-5 refuses incomplete benchmark output.
  The first four are machine-independent and run in CI, the fifth (`--profile=ci`) skips
  PC-3 because public runners are not the reference machine.
- `cmd/bench`: a `scaling` section printing the big/small ratio for add, matmul and
  softmax, with the ratio — not the absolute milliseconds — declared as the commitment.

### Fixed

- `ops/activation.mbt`: `softmax` and `log_softmax` divided by `numel / (dim_size * inner)`
  before looking at the size, so a zero-width axis divided by zero. That is an integer
  trap, not a `TorchError`: the process died with `0xc0000094` and no `try` around the
  call could catch it. Reachable from a direct `ops` call, from `nn.SoftmaxLayer` and from
  an IR `Softmax` node (`ir/exec.mbt`). Both kernels now return an empty tensor of the
  same shape and dtype -- the elementwise contract, and the same zero-dimension guard
  `topk` and `take_rows` already carry -- with a zero-length gradient on the way back.
- `ops/loss.mbt`: `cross_entropy` and `nll_loss` returned a `NaN` scalar for an empty
  batch (`loss / 0.0`), which then spread through every parameter on the next backward
  pass without raising. Both now refuse the empty set with `needs at least one sample`
  or `needs at least one class`, matching `bce_loss`'s existing
  `needs at least one element`. `nll_loss` also indexed `target.data[i]` for `i < N`
  without checking the target length, so a short target walked off its buffer; the length
  check now raises `expects one target per sample` first.
- `docs/limits.md` / `docs/errors.md`: three boundaries the public surface had never
  stated -- zero-width normalisation, non-finite input to a normalisation, and empty
  losses -- plus the `log` floor at `-1e30` (deliberately not `-inf`, unlike PyTorch).
  These messages are constant strings rather than interpolated ones, so they can be
  quoted verbatim in `docs/errors.md` and found with `git grep`, the way
  `scripts/check_errors.mjs` requires.
- `core/shape.mbt`, `ir/shape_infer.mbt`: `broadcast_shape` merged dimensions by taking
  the larger side, so `0` broadcast against `1` became **1**. An empty tensor was widened
  into a non-empty output and the kernel then indexed past its buffer -- `PanicError`,
  reachable through any elementwise op on mixed empty/singleton shapes
  (`add(zeros([2,0]), zeros([1]))`). The rule now matches NumPy/PyTorch: `0` with `1` is
  `0`. The IR carries its own copy of the same function with the same bug; both are
  fixed, and `ir/empty_broadcast_wbtest.mbt` compares the two shape by shape so the
  copies cannot drift apart again.
- `ops/norm.mbt`: `layer_norm` on an empty batch (`[0,D]`) crashed for the same reason --
  subtracting the row mean is a `[N,D] - [N,1]` broadcast with `N = 0`. It now returns
  `[0,D]`; `batch_norm` on `[0,C,H,W]` likewise returns an empty tensor. A zero last
  dimension is still refused (`cannot infer shape [-1, 0]`), because there is no row to
  normalise.
- `ops/einsum.mbt`: `size_of` used `0` as its "label not found" sentinel, which is
  indistinguishable from a label whose dimension really is zero, so
  `einsum("ij,jk->ik", [0,3], [3,4])` reported `output label 'i' is not in any operand`.
  The sentinel is now `-1` and existence is a separate predicate. A contracted axis of
  size zero yields the sum's additive identity (all zeros), matching `sum` over an empty
  set and PyTorch; a free axis of size zero yields an empty output.
- `scripts/check_errors.mjs`: the catalogue gate is now bidirectional
  (`errors-gate@2`). The forward half still requires every documented message to exist in
  the source; the reverse half requires every `raise` message *added by this change* to
  appear in `docs/errors.md`. Only added lines are inspected, so the catalogue stays a
  curated shortlist instead of an exhaustive transcript. The base ref is resolved from
  `--since` / `ERRORS_GATE_BASE` / `origin/$GITHUB_BASE_REF` / `origin/main` / `main` /
  `HEAD`, and a total failure to resolve is an error rather than a silent skip; CI's
  `quality` job therefore checks out with `fetch-depth: 0`.

### Changed

- The `bench` job samples three runs per target (`bench-{wasm,native}-{1,2,3}.txt`) and
  judges on the per-metric minimum. A single run varies up to 1.5x (2.1x on sub-millisecond
  rows), so a snapshot-based regression gate only produced false reds; `--record` now
  refuses to rebuild the baseline from fewer than three samples.
- `scripts/check_release_ready.mjs` asks git which directories are ignored before
  scanning for binary assets. Local caches such as `.openseek/` never reach the
  repository, and flagging them turned the hygiene check red for files no reader can see.

## [0.1.209] - 2026-12-22

### Added

- `nn/trait_surface_sprint61_wbtest.mbt`: the methods a module only exposes through
  `&Module`.

  Every layer has a concrete `apply` that the training code calls, plus a `Module`
  impl that a caller holding `&Module` gets instead. Nothing had ever gone through
  that second path -- `forward`, `set_training` and `name` were the last unreached
  lines in `nn/` -- and the path is not decoration: a `LayerNorm` inside a
  `Sequential` is called through `forward`, not `apply`, and a nested `Sequential`
  is named through `name`. The four cases pin `forward == apply` to within 1e-7, the
  fixed `"Sequential"` label, `MultiheadAttention`'s `set_training` as a verified
  no-op (no dropout, no running statistics), and the `checkpoint has no tensor list`
  refusal for a payload that carries the format tag but not its tensors.

### Changed

- Coverage: `nn/norm.mbt`, `nn/sequential.mbt`, `nn/attention.mbt` and
  `nn/checkpoint.mbt` all reach full line coverage. Warehouse coverage 6817/8302 =
  82.11% -> **6823/8302 = 82.19%**, library-only 6772/6920 = 97.86% ->
  **6778/6920 = 97.95%**, tests 987 -> **991**.

## [0.1.208] - 2026-12-22

### Added

- `ops/attention_guard_sprint60_wbtest.mbt`: the three shape errors of scaled
  dot-product attention, each pinned separately.

  The function peels the batch axis off, multiplies 2-D, and stitches the heads back
  with `concat`, so it reads three dimensions one at a time -- the batch, the feature
  width the score matrix contracts over, and the row count of `value`. They are three
  different bugs: a wrong batch pairs samples with someone else's head, a wrong width
  multiplies mismatched features, and a wrong row count attaches values to the wrong
  positions. All three keep their own message, and the smallest legal case (B=2, T=1,
  where a single position makes softmax 1) shows the output is `value` batch by batch.

### Fixed

- The feature-width message in `scaled_dot_product_attention`. It printed only the
  query width and the key width, so when `value` was the operand at fault it said
  "differ: 4 vs 4" -- a sentence that contradicts itself and leaves the caller to
  guess which tensor to fix. All three widths are now named. This is the only
  behaviour change in this release, and the error catalogue in `docs/acceptance.md`
  follows it.

### Changed

- Coverage: `ops/attention.mbt` 24/26 -> **26/26**. Warehouse coverage 6815/8302 =
  82.09% -> **6817/8302 = 82.11%**, library-only 6770/6920 = 97.83% ->
  **6772/6920 = 97.86%**, tests 984 -> **987**.
## [0.1.207] - 2026-12-22

### Added

- `ops/embed_gather_guard_sprint59_wbtest.mbt`: the rank precondition of both table
  lookups, and the dead branch it exposed in `select`.

  `embedding_gather` opens by requiring a rank-2 weight and `gather` by requiring at
  least one axis of data. A rank check is the one guard a lookup cannot recover
  from: a rank-1 table has no column stride to multiply by, and a rank-0 datum has
  no axis to read along, so any "best effort" would be guessing which dimension the
  caller meant. Both are pinned with the exact message text and a healthy
  counterpart -- a `[1, 2]` index tensor yielding `indices.shape ++ [dim]`, and a
  negative `dim` counting from the right.

### Removed

- The second dtype check in `select`. `check_compatible(condition, a)`,
  `(condition, b)` and `(a, b)` already establish that `a` and `b` agree, so the
  following `if a.dtype != b.dtype` could never be the branch that raised: it was an
  error message nobody had ever seen. Coverage flagged it as unreached, and the
  honest fix is to delete it rather than write a test reaching for a condition that
  cannot occur.

### Changed

- Coverage: `ops/embed.mbt` 19/20 -> **20/20**, `ops/gather.mbt` 26/27 ->
  **27/27**, `ops/select.mbt` 42/43 -> **42/42**. Warehouse coverage 6813/8303 =
  82.05% -> **6815/8302 = 82.09%**, library-only 6768/6921 = 97.79% ->
  **6770/6920 = 97.83%**, tests 982 -> **984**.
- `docs/roadmap.md`: the per-sprint release labels are restored. A blanket version
  rewrite had made S52 through S58 all claim the current release, which erased the
  record of when each shipped; they now read 0.1.200 through 0.1.206, with the exit
  numbers each sprint actually measured.

## [0.1.206] - 2026-12-22

### Added

- `ops/scatter_pad_bmm_guard_sprint58_wbtest.mbt`: `pad` on partly named axes, and
  the degenerate ends of `scatter_add` and `bmm`.

  `pad` reads its amounts from the last axis backwards, and every earlier test
  named every axis, so the branch where an axis keeps its own stride had never run
  -- yet that is exactly what a single-axis pad in a CNN exercises, and getting it
  wrong misplaces only the unnamed axes while the named ones look correct. A [2, 2]
  input with `pads=[1, 1]` now pins the eight output values and the all-ones
  gradient of the crop.

  `scatter_add` refuses a rank-0 target (`scatter_add needs at least one axis`) and
  a dtype mismatch (`scatter_add requires equal dtypes`), with a repeated-index case
  proving the "add" variant accumulates (`[1, 32]`, not `[1, 20]`). `bmm` refuses an
  empty batch (`bmm needs at least one batch entry`).

### Changed

- Coverage: `ops/scatter.mbt` 16/18 -> **18/18**, `ops/pad.mbt` 36/38 ->
  **38/38**, `ops/bmm.mbt` 14/15 -> **15/15**. Warehouse coverage 6808/8303 =
  81.99% -> **6813/8303 = 82.05%**, library-only 6763/6921 = 97.72% ->
  **6768/6921 = 97.79%**, tests 979 -> **982**.

## [0.1.205] - 2026-12-22

### Added

- `ops/bce_matmul_guard_sprint57_wbtest.mbt`: the empty end of both binary cross
  entropies, `matmul`'s shape refusals, and `linear` without a bias.

  Both BCE forms reduce over every element, so `n = 0` divides by zero; the NaN
  does not stay in the loss, it travels through backward into the gradients and
  the parameters, turning one empty batch into a corrupted model. Empty inputs now
  raise `InvalidArgument: bce_loss needs at least one element` /
  `bce_with_logits_loss needs at least one element`, with `[1]` cases alongside
  proving the guard rejects emptiness rather than shape (`bce_loss(0.5, 1) = ln 2`,
  `bce_with_logits_loss(0, 0.5) = ln 2`).

  `matmul` names both shapes when the ranks are wrong
  (`matmul expects rank-2 tensors, got [2, 2, 2] and [2, 2]`) and both inner
  dimensions when they differ (`matmul inner dimensions differ: 3 vs 2`), because
  broadcasting makes a rank-3 operand look usable and "which side is wrong" depends
  on which operand the caller meant to transpose.

  `linear` with `bias=None` is now pinned to be element-wise identical to
  `matmul`, with the biased form shifting by the bias: an optional argument must
  not change what the layer computes, or `nn.Linear` and a hand-written product
  would disagree inside one model.

### Changed

- Coverage: `ops/bce.mbt` 40/43 -> **43/43**, `ops/matmul.mbt` 37/40 -> **40/40**.
  Warehouse coverage 6802/8303 = 81.92% -> **6808/8303 = 81.99%**, library-only
  6757/6921 = 97.63% -> **6763/6921 = 97.72%**, tests 975 -> **979**.

## [0.1.204] - 2026-12-22

### Added

- `train/history_finite_sprint56_wbtest.mbt`: non-finite numbers in a history
  document, which JSON cannot write but can still produce.

  `1e999` is a well-formed literal that overflows to infinity, so a hand-written
  record can carry one without being a syntax error. Each column is now pinned by
  name: `{"loss":1e999}` raises `IoError: history row 0 has a non-finite loss`,
  and the `metric` and `epoch` columns report their own name the same way. A
  literal `inf` stays a *parse* error (`invalid history json:`), so the two kinds
  of mistake remain distinguishable -- reporting an overflow as a syntax error
  sends the caller looking for a brace that is not missing.

  The writer's guard is the first line of defence and is pinned too:
  `append(loss=1/0)` raises `InvalidArgument: history loss must be finite, got
  Infinity`, `append(..., metric=1/0)` the same for the metric, while a finite
  curve (including a loss-only row) still round-trips. The reader's check exists
  for documents this writer would not have produced.

### Changed

- Coverage: `train/history_json.mbt` 53/55 -> **55/55**. The three remaining lines
  of `train/training_state.mbt` are recorded in `docs/limits.md` as unreachable:
  the two embedding `catch` handlers need the writers to emit strings their own
  reader rejects (and `append` already refuses non-finite values), and
  `_checkpoint_of`'s missing-tensor branch is pre-empted by `peek`'s identical
  guard. Warehouse coverage 6800/8303 = 81.90% -> **6802/8303 = 81.92%**,
  library-only 6755/6921 = 97.60% -> **6757/6921 = 97.63%**, tests 973 -> **975**.

## [0.1.203] - 2026-12-22

### Added

- `train/validated_guards_sprint55_wbtest.mbt`: the shared opening of the
  early-stop, plateau and validation-driven drivers, and the CSV columns they
  leave blank.

  `fit_early` refuses `epochs=-1` before the first step (the learning rate is
  unchanged afterwards, so the refusal is a refusal rather than a partial run)
  and appends to a carried curve instead of replacing it.

  `fit_plateau` now has its seeded branch covered; `rate_at(2)` on a 2-epoch run
  raises `rate row 2 is out of range for 2 epochs`, and a report whose curve
  carries no metric exports `0,0.5,,0.1` -- an absent accuracy, not a zero one.

  `fit_validated` and `fit_regression_validated` each pin three refusals: a rank-1
  input, a negative epoch count, and a split that leaves both sides empty (a
  zero-row dataset). `fit_regression_validated` also covers the
  `restore_best=false` path together with a schedule, so `restored()` is false and
  the rate used is `rate_at(0)`.

### Changed

- Coverage: `train/fit_early.mbt` 37/39 -> **39/39**, `train/fit_plateau.mbt`
  40/43 -> **43/43**, `train/validate.mbt` 77/81 -> **81/81**,
  `train/regress_validated.mbt` 71/78 -> **78/78**. Warehouse coverage 6784/8303
  = 81.71% -> **6800/8303 = 81.90%**, library-only 6739/6921 = 97.37% ->
  **6755/6921 = 97.60%**, tests 969 -> **973**.

## [0.1.202] - 2026-12-22

### Added

- `train/accum_epoch_run_sprint54_wbtest.mbt`: empty epochs, the measurement
  point of `clip_norm`, parameters without gradients, and a resumed regression
  curve.

  An epoch over zero batches (`@tensor.zeros([0, 2])`) now has a test on both
  runners: `train_epoch` reports `samples=0 / batches=0 / loss=0 / accuracy=0 /
  grad_norm=0` and `train_epoch_mse_accum` reports `samples=0 / slices=0 /
  loss=0 / grad_norm=0`, so an empty split is a usable report rather than NaN.

  `clip_norm` is pinned as "bounds the step, not the number": two runs of one
  logical batch differ only in `clip_norm=0.001`, and while the parameters end up
  different the reported `grad_norm` is bit-identical to the unclipped run,
  because the norm is taken before clipping. Measuring it after would pin the
  number at the threshold and hide a diverging run.

  A frozen weight (`set_requires_grad(false)`) is still returned by
  `parameters()`, so the norm loop must tolerate `None`: the same case covers
  `total_grad_norm`'s missing-gradient branch, asserts the frozen weight does not
  move, and asserts the norm still comes from the live parameters.

  `fit_regression_accum` now has its resume path covered: the curve is appended
  to rather than replaced, the schedule is read at the curve's length (so a
  resumed run is index 1, not 0), and the unseeded branch is taken when no seed
  is given.

### Changed

- Coverage: `train/accum.mbt` 123/132 -> **130/132**, `train/epoch_run.mbt`
  46/51 -> **50/51**. The three remaining lines are the empty-batch guards of the
  epoch runners; `epoch_batches` only pushes a batch when `start < stop`, so an
  empty batch cannot occur and the guards are structurally unreachable
  (`docs/limits.md`). Warehouse coverage 6773/8303 = 81.57% -> **6784/8303 =
  81.71%**, library-only 6728/6921 = 97.21% -> **6739/6921 = 97.37%**, tests
  965 -> **969**.

## [0.1.201] - 2026-12-22

### Added

- `ops/einsum_norm_guard_sprint53_wbtest.mbt`: the refusal surface of
  `einsum`, `layer_norm` and `batch_norm`.

  `einsum` now names each of the five ways a spec can be wrong instead of
  collapsing them: `"ij->ji"` raises `einsum accepts exactly two operands, got
  one`, `"ij,jk,kl->il"` `... got more`, a missing arrow `einsum needs an
  explicit "->"` (checked first), a digit label `einsum label '1' is not an
  ASCII letter`, an f32 x i32 pair `DTypeMismatch: einsum requires equal dtypes`
  (no implicit promotion, so the f32 accumulation order stays the contract), and
  an output-only label `einsum output label 'z' is not in any operand`.

  `layer_norm` refuses a rank-0 input and affine parameters whose length differs
  from the last dimension (`ShapeMismatch: layer_norm affine parameters must
  match the last dim`); `batch_norm` refuses a non-4-D input and parameters whose
  length differs from the channel count. Both lengths would otherwise broadcast
  and scale only the leading channels while training looks normal.

### Changed

- Coverage: `ops/einsum.mbt` 105/111 -> **110/111**, `ops/norm.mbt` 51/55 ->
  **55/55**. The single remaining line is the zero-dimension branch of
  `einsum_decompose`, which no spec can reach (a zero dimension already forces
  the loop product to zero) and is recorded in `docs/limits.md`. Warehouse
  coverage 6764/8303 = 81.46% -> **6773/8303 = 81.57%**, library-only
  6719/6921 = 97.08% -> **6728/6921 = 97.21%**, tests 961 -> **965**.

## [0.1.200] - 2026-12-19

### Added

- `ops/elementwise_guard_sprint52_wbtest.mbt`: elementwise refusals and
  degenerate gradients, and the geometry guards of `conv2d` / `max_pool2d`.

  `div_scalar(..., 0.0)` raises `InvalidArgument: division by zero scalar`;
  `pow_scalar([0,2], 2)` backpropagates `[0,4]`, `log([0,2])` `[0,0.5]`,
  `sqrt([0,4])` forward `[0,2]` and backward `[0,0.25]`, and `abs([-2,0,3])`
  gives `[2,0,3]` with gradient `[-1,1,1]`.

  `conv2d` and `max_pool2d` now validate geometry like `avg_pool2d`:
  `stride <= 0` is refused (`conv2d stride must be positive` / `max_pool2d
  stride must be positive`) and `max_pool2d` refuses `kernel <= 0`
  (`max_pool2d kernel must be positive`); rank and channel mismatches are
  pinned verbatim (`conv2d expects 4-D input and weight`, `conv2d channel
  mismatch: 1 vs 2`, `max_pool2d expects a 4-D tensor`). Negative/zero stride
  no longer reaches the output-size subtraction or division.

- `docs/limits.md`: the structurally unreachable guards -- `conv2d`'s
  shape-product check (same shape product on both sides), the post-division
  `out_h <= 0 || out_w <= 0` branches of `conv2d` / `max_pool2d` (preceded by
  the kernel/padding check and the positive stride guards), and `equal_mask`'s
  `catch` around `tracked_output` (data length matches the shape and there are
  no parents).

### Changed

- `ops/elementwise.mbt` line coverage 95/109 -> **107/109**; `ops/conv.mbt`
  67/73 -> **73/76**. Repository coverage 81.28% -> 81.46% (6746/8300 ->
  6764/8303); library-only 96.86% -> 97.08% (6701/6918 -> 6719/6921). Test
  count 958 -> 961.

## [0.1.199] - 2026-12-19

### Added

- `ops/pow_kernel_sprint51_wbtest.mbt`: the folded exponents and general
  power path of `pow_scalar` / `pow_kernel`.

  `p=1` returns the input, `p=0` is all ones, `p=2` / `p=3` are exact
  products, and `p=0.5` is `sqrt` (`[4,9,0.25] -> [2,3,0.5]`). A general
  exponent goes through the platform kernel on both signs: `[4,9]` with
  `p=1.5` gives `[8,27]`, `[-2,-4]` with `p=-1` gives `[-0.5,-0.25]`.
  Backpropagation on `p=0.5` at `[4,9]` gives `[0.25, 1/6]` (tolerance
  `1e-5`).

- `docs/limits.md`: the `#cfg(not(target="native"))` forwarding bodies
  (`fast_tanh`, `fast_pow`, and the same-shaped `exp_kernel` forwarding) are
  compiled only for wasm / wasm-gc / js; they are covered by those target test
  runs and stay invisible to the native coverage run.

### Changed

- `ops/math_kernel.mbt` line coverage 5/18 -> **16/18**. Repository coverage
  81.14% -> 81.28% (6735/8300 -> 6746/8300); library-only 96.70% -> 96.86%
  (6690/6918 -> 6701/6918). Test count 955 -> 958.

## [0.1.198] - 2026-12-19

### Added

- `ir/exec_plan_refusal_sprint50_wbtest.mbt`: the refusal surface and optional
  branches of planned execution.

  `PlannedRun::describe()` is pinned to
  `PlannedRun(outputs=1, transfers=1, tensors_copied=1, copied_elements=2)`,
  and the wrong input count is refused with `InvalidArgument: graph expects 1
  inputs, got 0` / `got 2`. A hand-built plan that stops after node 1 is
  refused with `InvalidArgument: plan segments cover 1 nodes, graph has 2`;
  a plan carrying an empty segment skips it without recording a segment while
  still keeping the second segment's output bit-identical to eager execution.
  A later segment reading the same earlier result twice (`add(relu(x),
  relu(x))`) copies it once (`tensors_copied()=1`, `copied_elements()=2`), and
  a graph that never called `set_outputs` returns its last value, matching
  `execute` on `[-1.5, 4.0]`.

### Changed

- `ir/exec_plan.mbt` line coverage 99/108 -> **108/108**. Repository coverage
  81.04% -> 81.14% (6726/8300 -> 6735/8300); library-only 96.57% -> 96.70%
  (6681/6918 -> 6690/6918). Test count 951 -> 955.
- `docs/roadmap.md`: Phase 5 closes with S50 above; Phase 6 (S51--S54) is
  scheduled around `ops` kernels, remaining elementwise/conv/einsum/norm
  guards, and the accumulated training guards.

## [0.1.197] - 2026-12-19

### Added

- `optim/sgd_none_grad_sprint49_wbtest.mbt`: the clipping helpers when some
  parameters have no gradient, and the quadratic objective.

  `quadratic_loss([1,2,3])` produces `[1,4,9]` and backpropagates `[2,4,6]`.
  `grad_norms([a, none])` reports `[5.0, 0.0]`; `clip_grad_norm` and
  `clip_grad_value` scale/clamp the healthy tensor while leaving the `None`
  parameter's `grad` missing and its data untouched; `clip_grad_norm_per_param`
  reports `1.0` and caps only the healthy tensor. `None` is never written back
  as a zero vector.

- `docs/limits.md`: the `None => ()` arm inside `clip_grad_norm_per_param`'s
  `if norm > max_norm` block. `grad_norms` reports `0.0` for a missing gradient
  and the entry point already refuses a non-positive `max_norm`, so
  `0.0 > max_norm` is always false; the arm remains as a defensive guard.

### Changed

- `optim/sgd.mbt` line coverage 71/77 -> **76/77**. Repository coverage 80.98%
  -> 81.04% (6721/8300 -> 6726/8300); library-only 96.50% -> 96.57%
  (6676/6918 -> 6681/6918). Test count 948 -> 951.

## [0.1.196] - 2026-12-19

### Added

- `nn/activation_module_sprint48_wbtest.mbt`: the module surface of the
  stateless activation wrappers.

  `Sigmoid`, `Tanh` and `SoftmaxLayer` now pin their `set_training` no-op in
  both directions: the flattened output over a `[2, 3]` input is equal
  element-by-element before and after `set_training(false)`, and again after
  `set_training(true)`, while `parameters()` stays empty. `SiLU::parameters()`
  is pinned as an empty list, with `name() == "SiLU"` and a forward shape
  check.

### Changed

- `nn/activation.mbt` line coverage 48/55 -> **55/55**. Repository coverage
  80.89% -> 80.98% (6714/8300 -> 6721/8300); library-only 96.40% -> 96.50%
  (6669/6918 -> 6676/6918). Test count 946 -> 948.

## [0.1.195] - 2026-12-19

### Added

- `train/history_edges_sprint47_wbtest.mbt`: the empty ends of `History` and
  the non-finite metric guard.

  On an empty curve `is_empty()` is true and every "last / best" accessor
  answers `None`: `last_loss`, `last_metric`, `best_index`, `best_epoch`,
  `best_loss`; `improvements()` is 0 and `window_mean_loss(3)` is `None` -- no
  panic and no invented first row.

  The metric branch gets the same refusal as the loss: `metric=NaN` raises
  `InvalidArgument: history metric must be finite, got NaN` and
  `metric=Infinity` raises `... got Infinity`, both before the row is pushed
  (length stays 1, the first row keeps `metric_at(0)=0.5`). When the last row
  was appended without a metric, `last_metric()` is `None` even if earlier
  rows carried one.

### Changed

- `train/history.mbt` line coverage 70/76 -> **76/76**. Repository coverage
  80.82% -> 80.89% (6708/8300 -> 6714/8300); library-only 96.31% -> 96.40%
  (6663/6918 -> 6669/6918). Test count 943 -> 946.

## [0.1.194] - 2026-12-19

### Added

- `train/sweep_guard_sprint46_wbtest.mbt`: the sweep's anchor refusals and the
  empty ends of a `RateSweep`.

  `ParameterAnchor::matches` is pinned on both mismatch directions -- fewer
  tensors (`restore([])` -> `InvalidArgument: anchor covers 2 tensors but the
  model has 0`) and the same count with a different value count (`[2,2]` vs
  `[3,2]` weight -> `InvalidArgument: anchor tensor 0 covers 4 values but the
  model has 6`).

  An empty `RateSweep` (constructed directly in the whitebox test) answers
  `length()=0`, exports only the CSV header, returns `None` from `best()` and
  `best_rate()`, refuses `best_index()` with `InvalidArgument: best_index called
  on an empty sweep`, and refuses `trial_at(0)` with `InvalidArgument: trial 0
  is out of range for 0 trials`. A one-rate sweep refuses `-1` and `1` with
  messages that keep the requested index and the trial count. Ties go to the
  earlier trial: two `val_loss=0.25` rows leave `best_index()=0` and
  `best_rate()=Some(0.1)`.

### Fixed

- `ParameterAnchor::restore` now names the mismatching tensor and its value
  count when a model has the same number of tensors but a different size. The
  old path called `matches` and printed `anchor covers 2 tensors but the model
  has 2` -- a sentence that named no mismatch at all.

### Changed

- `train/sweep.mbt` line coverage 66/73 -> **77/77 (full file)**. Repository
  coverage 80.72% -> 80.82% (6697/8296 -> 6708/8300); library-only 96.21% ->
  96.31% (6652/6914 -> 6663/6918). Test count 939 -> 943.

## [0.1.193] - 2026-12-19

### Added

- `train/accum_validated_guard_sprint45_wbtest.mbt`: the five guards and the
  three optional branches of the sliced validated driver.

  The guards are asserted verbatim: a flat input
  (`InvalidArgument: fit_validated_accum expects an [N, ...] input, got rank 1`),
  `every=1` (`InvalidArgument: ... needs every > 1 to leave a training split,
  got 1`), `epochs=-1` (`InvalidArgument: ... epochs must be non-negative, got
  -1`), a target count that disagrees with the rows (`ShapeMismatch: ... needs
  one target per row: 3 vs 20`), and a split that leaves no training rows
  (`InvalidArgument: ... split left 0 training and 1 validation rows`). After
  the three pre-call refusals the rate is unchanged and the parameters match a
  twin model bit for bit (`accum_param_gap == 0.0`): a guard after the loop
  would still raise, but the model would already have stepped.

  The optional branches: a schedule is read at the curve index (`rate_at(1)`
  after two epochs) while the call omits `seed`, running the unseeded epoch
  path; and `restore_best=false` stops after three epochs with `restored=false`
  even though a best snapshot exists (`best_epoch < epochs_run`), leaving the
  last epoch's weights in place.

### Changed

- `train/accum_validated.mbt` line coverage 50/60 -> **60/60**. Repository
  coverage 80.60% -> 80.72% (6687/8296 -> 6697/8296); library-only 96.07% ->
  96.21% (6642/6914 -> 6652/6914). Test count 935 -> 939.

## [0.1.192] - 2026-12-19

### Added

- `train/confusion_guard_sprint44_wbtest.mbt`: the degenerate cells of the
  confusion table and the refusal surface around it.

  The score side has two zero ends that are easy to get wrong: an empty table
  must divide by nothing only once (`accuracy` returns 0 when `total == 0`),
  and a class with no samples must report recall 0 rather than an invented
  perfect score. Out-of-range `recall` / `precision` answer 0 like `count`
  does, a zero-class table exports only its corner header, and `macro_f1` over
  zero classes returns 0 instead of `0/0`.

  The input side has six refusals, each asserted verbatim: a flat input
  (`InvalidArgument: confusion_matrix expects an [N, ...] input, got rank 1`),
  a target count that disagrees with the row count
  (`ShapeMismatch: ... needs one target per row: 3 vs 4`), a non-positive batch
  size (`0` and `-2`), a model whose logits are not `[N, C]` -- a
  `Flatten(start_dim=0)` model returns rank 1 -- (`ShapeMismatch: ... needs
  [N, classes] logits, got rank 1`), an empty visit (`drop_last` with a batch
  larger than the dataset -> `InvalidArgument: confusion_matrix visited no
  samples`), and a target class outside `[0, classes)` (both `5` and `-1`,
  `IndexOutOfBounds: target class ... outside [0, 2)`).

- `docs/limits.md`: the predicted-class guard in `confusion_matrix`'s pair
  loop. `row_argmax` only ever returns an index in `[0, logits.shape[1])` and
  `classes` is that same `shape[1]`, so `predicted < 0 || predicted >= classes`
  cannot fire; it remains as a self-check before the cell index and is
  recorded as unreachable with the test as evidence.

### Changed

- `train/confusion.mbt` line coverage 58/70 -> 69/70. Repository coverage
  80.47% -> 80.60% (6676/8296 -> 6687/8296); library-only 95.91% -> 96.07%
  (6631/6914 -> 6642/6914). Test count 932 -> 935.

## [0.1.191] - 2026-12-19

### Added

- `train/regress_guards_sprint43_wbtest.mbt`: the refusal surface of the
  regression loop, the accessors that report what an epoch visited, and the two
  ends of the shape agreement.

  A regression driver has three inputs that can disagree -- the input's rank, the
  target's row count, the model's output shape -- and all three are rejected here
  rather than left to broadcasting. A `[N, 1]` prediction against an `[N, 3]`
  target broadcasts happily and scores every output against the same number: a
  run that reports a plausible loss and trains nothing. `same_shape` compares
  ranks first, and the test includes `[3, 1, 1]` vs `[3, 1]` -- equal element
  counts, different ranks, still rejected -- because an element-count check would
  pass it.

- `evaluate_regression` reports samples / elements / batches, and a one-batch-per-
  row run must say `batches = 3`. Each guard's message is asserted verbatim.

- Empty work at both ends: `drop_last` on a dataset smaller than one batch yields
  `batches = 0` with zero loss and zero gradient norm (no division, no NaN); a
  zero-row dataset is an *error* on the evaluation side
  (`visited no samples`) because silence there reads as a perfect score, while a
  training epoch with nothing to do is legal and reports zeros. The `clip_norm`
  path runs on both the empty epoch and a real one.

- `fit_regression`: negative epochs refused, and a carried history shifts the
  schedule (one carried entry -> the two epochs are indices 1 and 2, leaving
  `rate_at(2)`), with `loss_at(0)` still 9.0.

- `docs/limits.md`: the `count == 0 -> continue` guard in `train_epoch_mse`.
  `epoch_batches` never emits an empty batch -- an empty dataset gives an empty
  list, a short tail batch has at least one sample, and `drop_last` drops the
  batch rather than emptying it.

### Changed

- `train/regress.mbt` line coverage 78/94 -> 93/94. Repository coverage 80.29% ->
  80.47% (6676/8296); library-only 95.69% -> 95.91% (6631/6914).

## [0.1.190] - 2026-12-19

### Added

- `train/fit_accum_guard_sprint42_wbtest.mbt`: the two guards of the accumulated
  drivers -- the epoch count they refuse, the seed they forward, and the index the
  schedule reads.

  A negative epoch count is rejected *before* the first epoch. That ordering is
  the observable part: a guard after the loop would still error, but the model
  would already have moved by one update, so a caller retrying with a corrected
  count would silently train from a different starting point. The test checks the
  message and then that neither the rate nor a single parameter moved.

- The schedule is read at the epoch index, and the index is `curve.length()`
  rather than the loop counter. So resuming a curve resumes the schedule with it:
  entering with one carried entry makes the three new epochs indices 1..3, and the
  rate left behind is `rate_at(3)`, not `rate_at(2)`. Pinned as measured,
  together with the carried entry surviving untouched (length 4, `loss_at(0)`
  still 1.0).

- `fit_plateau_accum` forwards its seed, and two seeded runs agree on epochs run,
  final rate, best loss, the whole curve, and the weights themselves.

### Changed

- `train/fit_early_accum.mbt` 28/33 -> **33/33** and
  `train/fit_plateau_accum.mbt` 21/23 -> **23/23**. Repository coverage 80.21% ->
  80.29% (6661/8296); library-only 95.59% -> 95.69% (6616/6914).

## [0.1.189] - 2026-12-19

### Added

- `gradcheck/op_row_sprint41_wbtest.mbt`: a row of the op table that raises
  becomes a failed row, not a failed table.

  `ops_check` is a table, and a table's value is that one broken row does not
  hide the others. So `row` / `row_vjp` wrap `check` / `check_vjp` in a `catch`
  that turns the raised error into a note on that row plus a zeroed report. That
  arm never fires in a healthy build -- which is why it needs a test that makes it
  fire: the failure path of a diagnostic tool is the one path nothing exercises
  until a derivative is already wrong, and a diagnostic that panics on the case
  it exists to report is worse than none.

  Three rows are pinned: a raising closure (note preserved verbatim,
  `checked = 0`, `max_abs_error = 0.0`, `report.ok = false` -- so an aggregate
  that sums `checked` cannot mistake it for a compared row); a wrong-shaped
  cotangent (the note names both shapes); and a healthy row immediately after a
  broken one, still `ok`, still `checked = 5` -- the failure is local to the row.

- `docs/limits.md`: the three lines of `assert_ops_check`'s failing branch
  (285/286/288). All 21 rows pass today and the function takes no external rows,
  so reaching them would mean first making a derivative return a wrong value.

### Changed

- `gradcheck/ops_check.mbt` line coverage 123/136 -> 131/136. Repository coverage
  80.11% -> 80.21% (6654/8296); library-only 95.47% -> 95.59% (6609/6914).

## [0.1.188] - 2026-12-19

### Added

- `tensor/format_dtype_sprint40_wbtest.mbt`: the dtype / device vocabulary of a
  serialized tensor, and the checksum that guards the payload.

  Both vocabularies are `match` tables in the reader, and both are the kind of
  code that falls behind the enum silently: adding `bf16` to `DType` without
  adding the arm here breaks no existing test -- it just makes `deserialize`
  reject files that `serialize` produced. So the test walks the whole set
  (`f32 / f16 / bf16 / i32 / i64 / bool`) and checks the name and the values in
  both directions. `wasm` is covered the same way, twice, because the device name
  is part of the format rather than only of the runtime.

- Unknown words are named in the error -- `unknown dtype 'f8'`,
  `unknown device 'tpu'` -- so a bad file from a newer writer can be identified
  without guessing.

- Checksum behaviour, pinned as measured rather than as assumed: editing `data`
  gives `checksum mismatch on load: tensor is corrupted`; a **missing**
  `checksum` field is rejected (`missing field 'checksum'`), because it goes
  through `require_field`; a field present but not a number falls back to
  recomputing the sum. The guard is about detecting edits, not about the field's
  type -- and "no checksum" is a malformed file, not "do not verify".

### Changed

- `tensor/format.mbt` line coverage 108/114 -> **114/114**. Repository coverage
  80.04% -> 80.11% (6646/8296); library-only 95.39% -> 95.47% (6601/6914).

## [0.1.187] - 2026-12-19

### Added

- `tensor/autograd_sprint39_wbtest.mbt`: the four small entry points on the tape
  that are not `backward` -- leaf identity, gradient materialisation, the refusal
  path, and an inactive branch.

  `is_leaf` is `grad_fn is None`, so `copy()` is the interesting case: it keeps
  `requires_grad` but attaches no closure, which makes the copy a new starting
  point. The test pins that the gradient stops there -- `x.grad` stays `None`
  while `copied.grad` receives the seed.

- `grad_tensor` returns `None` before `backward` (absence, not a zero tensor: an
  optimizer reads the difference as "no step is defined"), returns a detached
  snapshot afterwards, and that snapshot survives `zero_grad` -- materialising is
  a copy.

- The same accessor degrades to `None` when handed a buffer that does not fit the
  shape. `set_grad` is an escape hatch, so it can be given a wrong-length array,
  and this is the only way `from_data` can fail there -- the `catch` arm exists
  for it and is now executed.

- `backward()` on a constant is refused before the graph walk, so no seed is
  written; the message names the call rather than the tensor.

- A straight-through estimator -- identity in value, zero gradient, writing
  nothing into its parent -- leaves that parent's gradient `None` rather than
  `0.0`. This is the first execution of `match node.grad { None => () }` in the
  walk: "no gradient arrived" has to be a skip, not a crash, and the distinction
  between `None` and `0.0` has to survive. A live branch through the same node
  still works, so the skip is local.

- `zero_grads` clears every parameter without invalidating the tape; a second
  `backward` refills both buffers.

### Changed

- `tensor/autograd.mbt` line coverage 52/56 -> **56/56**. Repository coverage
  79.98% -> 80.04% (6640/8296); library-only 95.31% -> 95.39% (6595/6914).

## [0.1.186] - 2026-12-19

### Added

- `numerics/fast_log_sprint38_wbtest.mbt`: the degenerate inputs of `fast_ln`
  and the subnormal branch.

  A bit-level logarithm that misses one special case does not fail -- it returns a
  plausible number. So all four IEEE cases are pinned: `NaN` in, `NaN` out
  (compared with `x != x` so the compiler cannot fold it); `ln(0) = -inf`, not
  the largest finite double; `ln(-2)` is `NaN` and specifically *not* `-inf`,
  because clamping would hide a sign error; `ln(+inf) = +inf`.

- The subnormal case is where the silent version lives: with `biased == 0` the
  exponent field carries nothing, so `ln(1e-320)` without the `2^54` scaling
  comes back at `ln(mantissa) ≈ 0.405`. The test asserts both the correct value
  and the size of that gap (> 700), so the wrong answer is distinguishable at a
  glance rather than merely out of tolerance.

- Accuracy on the normal range is checked at `0.5 / 0.75 / 1.0 / 1.2 / sqrt(2) /
  2 / 10 / 1e6` against `@math.ln` within `1e-11` relative, including the
  `sqrt(2)` boundary where the reduction halves the mantissa.

- `docs/limits.md`: the two `#cfg(not(target="native"))` forwarders
  (`sin_turns` / `cos_turns`) are compiled only for wasm / wasm-gc / js, so the
  native coverage run cannot see them; the non-native test runs do exercise them.

### Changed

- `numerics/fastmath.mbt` line coverage 24/30 → 28/30. Repository coverage
  79.93% → 79.98% (6635/8296); library-only 95.26% → 95.31% (6590/6914).

## [0.1.185] - 2026-12-19

### Added

- `tensor/create_view_sprint37_wbtest.mbt`: the two shape-view refusals and the
  edges of the range constructors.

  `transpose` rejects a negative axis and an axis past the rank with the same
  sentence (`transpose dimension out of range`) -- from the caller's side both
  mean "that index does not exist". `t()` on rank 3 is a different refusal
  (`t() expects a rank-2 tensor`), because the caller wanted a matrix transpose
  and does not have a matrix.

- `arange` is checked on its counting rule rather than a convenient case: `[0,1)`
  in steps of `0.25` is four elements with the last at `0.75`, because the count
  is a ceiling and the upper bound stays exclusive. Both directions of an empty
  range (`2→2`, `5→2`) are zero-length tensors, not errors -- a configuration
  driven caller deriving a batch size from a range should not need a special
  case for "no elements".

- `eye(3)` writes ones on the diagonal, and `eye(0)` is a legal `[0,0]` tensor.

- `docs/limits.md`: the `pad < 0` branch of `seed_bytes` is unreachable (a
  12-character prefix plus at most 8 digits is 20 < 32); recorded with the test
  as evidence.

### Changed

- `tensor/create.mbt` line coverage 60/67 → 66/67; `tensor/view.mbt` 86/89 →
  88/89. Repository coverage 79.83% → 79.93% (6631/8296); library-only 95.14% →
  95.26% (6586/6914).

## [0.1.184] - 2026-12-19

### Added

- `tensor/device_move_sprint36_wbtest.mbt`: what `to(device)` actually promises.
  It is a *move* -- values, dtype and the gradient flag survive, the buffer is a
  copy (writing through the result cannot reach the source, which is what keeps
  two devices from aliasing one array) -- and it is also a *node in the graph*:
  `parents` is length one, `grad_fn` is set, and after a backward through
  `sum(y)` the source's gradient arrives unchanged at `1.0` per coordinate.

- The counterpart is `detach`, which drops the graph but shares the buffer: the
  test writes through the detached tensor and observes the source change. Shared
  versus copied is invisible in the numbers; only writing through it tells.

- `l2_distance` is covered both ways (`[0,0]` to `[3,4]` is `5.0`) together with
  its shape refusal.

### Fixed

- `Tensor::to` attached `parents` and `grad_fn` unconditionally, while
  `requires_grad` was computed as `requires_grad && is_grad_enabled()`. Inside
  `no_grad` that produced an object claiming `requires_grad=false` while still
  carrying a `grad_fn` and a reference to its source. No gradient was ever
  computed wrongly (`acc_grad` returns early for a non-grad tensor), but the two
  fields contradicted each other, and the source stayed reachable for as long as
  the copy lived. The link is now built only when the result requires grad.

### Changed

- `tensor/tensor.mbt` line coverage 58/75 → 73/76. Repository coverage 79.66% →
  79.83% (6623/8296); library-only 94.94% → 95.14% (6578/6914).

## [0.1.183] - 2026-12-19

### Added

- `gradcheck/self_check_sprint35_wbtest.mbt`: the self-check entry point and the
  function that ignores its input.

  `self_check()` is what a user runs against *their* build, because a derivative
  that is correct on native can drift on wasm or js. Its contract is a fixed
  sample plus one report per hand-written derivative, so two runs are comparable:
  the test calls it twice and asserts `max_abs_error`, `max_rel_error` and
  `checked` are identical bit for bit, and that the five reports cover
  `tanh` / `sigmoid` / `silu` / `x*x` / `mse` with entry counts `5/5/5/5/3`.

- The interesting refusal is a function that ignores its input. Its finite
  differences are all zero, so the numeric side looks healthy -- only the
  analytic side knows there was nothing to compare. `check` raises
  `gradcheck: backward produced no gradient` instead of reporting a match between
  two zero vectors, and a companion assertion shows `numerical_grad` really does
  return zeros for a constant function, which is why the refusal has to come from
  the analytic side.

### Changed

- `gradcheck/gradcheck.mbt` line coverage 49/68 → 68/68. Repository coverage
  79.43% → 79.66% (6608/8295); library-only 94.66% → 94.94% (6563/6913).

## [0.1.182] - 2026-12-19

### Added

- `gradcheck/module_assert_sprint34_wbtest.mbt`: the raising half of the module
  check, and the parameter the loss never reads.

  `check_module` returns a table so a caller can see every tensor;
  `assert_module_check` is a different contract -- it stops at the first failing
  tensor -- and it was the untested one. The test pins that it reports *which*
  tensor drifted (`module gradcheck failed at param 0 [3, 2]: max_abs=...,
  max_rel=...`), because a module with a bad branch usually has exactly one wrong
  tensor and an index plus a shape is a direct pointer.

- The zero-case matters more than it looks. A parameter the loss never touches
  leaves `grad` as `None` after `backward`, not as a zero vector; comparing an
  empty vector against the numeric side would drop the row, and a shortened table
  is exactly how "nothing was wired in" would pass unnoticed. The check therefore
  substitutes explicit zeros, and the test asserts the rows still exist with both
  sides exactly `0.0`.

- A frozen parameter is refused before the perturbation loop starts, through the
  same sentence in both entry points (`check_module needs parameters with
  requires_grad=true`).

### Changed

- `gradcheck/module_check.mbt` line coverage 33/46 → 46/46. Repository coverage
  79.28% → 79.43% (6589/8295); library-only 94.47% → 94.66% (6544/6913).

### Notes

- Two assumptions were corrected by the test itself. A negative `atol` alone does
  not make a correct module fail: the report accepts `max_rel <= rtol` as the
  second condition, so the failure path needs a negative `rtol` too. And a
  module cannot be defined outside `nn`: `@nn.Module` is a readonly trait, so the
  unused-parameter case is reached by building the loss from
  `parameters()[0]` instead of from a hand-written module.

## [0.1.181] - 2026-12-18

### Added

- `train/training_doc_sprint33_wbtest.mbt`: the resume document, read from the
  outside in. A payload glues a parameter checkpoint, an optimizer state and a
  schedule position into one JSON object, and two properties of that object are
  invisible from the signature of `load`.

  The first is that `peek` answers "which step, which rate" without building a
  model. Waiting to restore before asking means constructing the module -- dropout
  seeds, device placement -- just to read two integers, and it means the
  negative-counter checks fire after the weights were already overwritten. The
  test drives each refusal through the public entry point: not an object, no
  `format` tag, the wrong tag, a missing tensor list, a missing `step` (as a
  missing field and as a string), a missing `optimizer` string, and then the three
  impossible counters `-3` steps, `-2` epochs and `lr=0`.

  The second is that the nesting is real. `optimizer_state()` hands back the inner
  `mtorch-optimizer/1` document, and a fresh `SGD` can consume it directly --
  `load_state_json` restores `steps` to the recorded `1` without going through
  `load`. If the nesting lost a byte, the combined restore would still pass its
  own checks while the moments came back empty.

- The optional sections are checked in both directions: a document without them
  raises `training state has no history section` / `has no plateau section`
  rather than handing back an empty curve, and a document carrying both reads the
  curve back row for row (`0.7/0.5`, `0.4/0.8`) while `load_plateau` writes the
  schedule into the object the caller already holds.

- `docs/limits.md`: the write-side embedding guards in `save` (`cannot embed
  history` / `cannot embed plateau state`) and the missing-tensor branch of
  `_checkpoint_of` are unreachable by construction -- the writers only produce
  valid JSON, and `load` calls `peek` first. Recorded with the test as evidence
  instead of being left as unexplained uncovered lines.

### Changed

- `train/training_state.mbt` line coverage 108/121 → 118/121. Repository
  coverage 79.14% → 79.28% (6576/8295); library-only 94.32% → 94.47%
  (6531/6913).

## [0.1.180] - 2026-12-18

### Added

- `optim/state_payload_sprint32_wbtest.mbt`: a state payload that does not
  describe *this* optimizer. The restore path reads a document written by
  another process -- possibly by an older build, possibly edited by hand -- and
  the refusals come in three tiers, deliberately using different exceptions.

  `IoError` when the document is not well formed as state: a field is missing
  (`no string field kind`, `no numeric field momentum`, `no array field
  velocity`) or the schedule document is not an object, has no tag, or carries
  the wrong one. Nothing about the live object can be compared, because the
  document does not say.

  `InvalidArgument` when the document is readable but describes an impossible
  number: `records -3 steps`, in SGD and in RMSprop with the same sentence,
  because the count is the same idea in both.

  A plateau document gets its own two: `rate 0.5 is outside (0, base]` -- the
  schedule only ever lowers the rate, so a rate above the base means the
  document was not written by this schedule -- and `records a negative counter`.

  That last check is the reason the file exists: it has to run on the number as
  read, before `to_int()`. `-0.5` truncates to `0` and a schedule that has
  "seen 0 epochs" would resume silently, with the curve looking perfectly
  normal.

### Changed

- `optim/state.mbt` line coverage 205/210 -> 210/210, so the file is now fully
  covered; `optim/plateau_state.mbt` is at 71/72. Repository coverage
  6556/8295 = 79.04% -> 6565/8295 = 79.14%, library 6511/6913 = 94.18% ->
  6520/6913 = 94.32%. Tests 877 -> 882.

### Docs

- `docs/acceptance.md` gains section 36; "not in this slice" moves to 37.
- `docs/roadmap.md`: Phase 4 gains S32.

## [0.1.179] - 2026-12-18

### Added

- `ops/stack_refusal_sprint31_wbtest.mbt`: the ways `stack` can be handed
  inputs that do not stack. `stack` joins tensors along a **new** axis, which
  makes it stricter than `concat`: not only must the shapes be equal, they must
  be identical, because there is no axis that absorbs a difference. That gives
  four refusals, each pointing at a different repair.

  An empty list is an `InvalidArgument` and names the list rather than a shape;
  a rank difference is caught before the extents are compared
  (`stack requires equal ranks`); a same-rank difference carries both shapes and
  the operand's position (`stack input 1 has shape [2, 4], expected [2, 3]`,
  `input 2` for a third operand), since that is a diff where "stack failed" is a
  bisection; and mixing f32 with i32 is a `DTypeMismatch`, in `stack` and in
  `concat` with the same shape of sentence.

  The axis is resolved against `rank + 1`, the rank of the *result*: a rank-2
  tensor stacks at dim 0, 1 or 2 and at -1, and `dim = 3` reports
  `dimension 3 out of range for rank 3` -- the result rank, one more than the
  operands'. The last test weights the stacked rows differently and checks that
  each slice's gradient returns to its own source (`[1, 2]` and `[3, 4]`), so a
  stack cannot be mistaken for a shared scalar path.

### Changed

- `ops/index.mbt` line coverage 113/117 -> 117/117, so the file is now fully
  covered. Repository coverage 6552/8295 = 78.99% -> 6556/8295 = 79.04%,
  library 6507/6913 = 94.13% -> 6511/6913 = 94.18%. Tests 871 -> 877.

### Docs

- `docs/acceptance.md` gains section 35; "not in this slice" moves to 36.
- `docs/roadmap.md`: Phase 4 gains S31.

## [0.1.178] - 2026-12-18

### Fixed

- `ir/shape_infer.mbt`: `MaxPool2d` did not compare the window against the
  input before dividing. With integer division truncating toward zero,
  `(2 - 3) / 3` is `0`, so a 3x3 window over a 2x2 input inferred `out = 1` and
  the graph **loaded** -- then failed at execution. `ops.max_pool2d` and the IR
  `AvgPool2d` case both guard before the divide; `MaxPool2d` now does too, with
  the same `ShapeMismatch: max_pool2d window larger than input`. The `oh < 1`
  guard behind it is therefore unreachable, which is recorded in
  `docs/limits.md` rather than left as an untested branch.

### Added

- `ir/shape_refusal_sprint30_wbtest.mbt`: the sentences shape inference uses to
  refuse a graph. It runs on the load path, so those sentences are the reader's
  error messages, and the two exception kinds are deliberately different:
  `InvalidArgument` when the graph is malformed in a way no shape could fix (an
  operator handed the wrong rank of operand, a `permute` listing the wrong
  number of axes), `ShapeMismatch` when the operands are individually fine but
  do not fit together (a `concat` whose non-axis dims disagree, a window wider
  than the input).

  The numbers in each sentence are part of the contract -- "concat axis 1
  differs: 3 vs 4" names the axis and both widths, and `permute dim -9 out of
  range for rank 3` echoes the number as written in the document rather than
  the wrapped one, since the reader is looking at `-9` in the file.

  The last test records a second line of defence: `Graph::infer_shapes` checks
  that a node does not read a value before it exists, but `Graph::add_node`
  refuses first, so that branch is unreachable through the public API.

### Changed

- `ir/shape_infer.mbt` line coverage 238/252 -> 248/253. Repository coverage
  6541/8294 = 78.86% -> 6552/8295 = 78.99%, library 6496/6912 = 93.98% ->
  6507/6913 = 94.13%. Tests 865 -> 871.

### Docs

- `docs/limits.md`: two new boundaries (the node-index guard, the pooling
  window guard and the branch behind it).
- `docs/acceptance.md` gains section 34; "not in this slice" moves to 35.
- `docs/roadmap.md`: Phase 4 gains S30.

## [0.1.177] - 2026-12-18

### Added

- `ir/op_spelling_sprint29_wbtest.mbt`: the operator spelling table, and the
  fact that it is one table. A graph document names its operators as strings,
  so `OpKind::to_str` and `OpKind::parse` are two halves of one contract:
  whatever the writer emits, a reader must accept, and it must come back as the
  same operator. Nothing in the type system connects them -- add a variant,
  forget the `parse` arm, and the writer keeps producing documents the reader
  rejects, which only shows up on a file that went through disk.

  All forty variants round-trip, and the length is asserted so a variant added
  later has to be added to the test. The four spellings that are not the
  variant name in snake case get their own test, since they are what a second
  table would get wrong: `reduce_mean` for `DimMean`, `reduce_sum_dim` for
  `DimSum`, `scaled_dot_product_attention` for `Sdpa`, `topk_indices` for
  `TopKIndex`. Two more check that no spelling is shared (a duplicate would
  make the document ambiguous) and that a spelling is lowercase, digits and
  underscores, with no leading or trailing underscore.

  The last one proves the reader actually uses that table: a document whose
  node says `"op": "warp"` fails with `InvalidArgument: unknown op warp`, not
  `IoError` -- the document parsed, its content did not -- while the same
  document with `relu` loads. `OpKind::parse` had no test at all before this
  file, and the whole function was uncovered.

### Changed

- `ir/serialize.mbt` line coverage 138/166 -> 166/166, so the file is now fully
  covered. Repository coverage 6513/8294 = 78.53% -> 6541/8294 = 78.86%,
  library 6468/6912 = 93.58% -> 6496/6912 = 93.98%. Tests 859 -> 865.

### Docs

- `docs/acceptance.md` gains section 33 (the spelling table); "not in this
  slice" moves to 34.
- `docs/roadmap.md`: Phase 4 gains S29.

## [0.1.176] - 2026-12-18

### Added

- `train/accum_resume_sprint28_wbtest.mbt`: resuming a sliced run, and the two
  conversions around it. `fit_accum` takes the learning-rate index and the row
  number from the curve it is appending to, not from a counter of its own --
  that is what makes a run resumable, and nothing in the signature says so,
  since `history?` and `schedule?` are both optional. A driver that reset the
  counter would draw a plausible curve until someone compared it with the
  unsliced run.

  The test uses `StepLR(0.1, step_size=1, gamma=0.5)` so the rate the optimizer
  holds names the index the driver asked for: `0.05` after two epochs, `0.025`
  after resuming one more, where a reset counter would leave `0.1`. Row numbers
  continue (`epoch_at` gives 0/1/2 across two calls) instead of repeating.

  The rest pins the reporting seam and the guards: `to_epoch_report()` maps all
  six fields, an epoch with no samples reports zeros rather than dividing by
  zero (both in cross-entropy and MSE), `slices` counts the ragged tail (ten
  samples in slices of four is three slices, not `10/4 = 2`), and both sliced
  drivers refuse a negative epoch count.

### Changed

- `train/accum.mbt` line coverage 114/132 -> 123/132. Repository coverage
  6504/8294 = 78.42% -> 6513/8294 = 78.53%, library 6459/6912 = 93.45% ->
  6468/6912 = 93.58%. Tests 853 -> 859.

### Docs

- `docs/acceptance.md` gains section 32 (resuming); "not in this slice" moves
  to 33.
- `docs/roadmap.md`: Phase 4 gains S28.

## [0.1.175] - 2026-12-18

### Added

- `ops/equal_mask_sprint27_wbtest.mbt`: `equal_mask` is the library's only
  comparison operator and its only purpose is to produce the `condition`
  operand of `select` -- the standard way to put a causal or padding mask on
  attention scores. It was exported and had no test at all; this file fixes
  that with five.

  Two of its properties are invisible from the type. The mask must broadcast
  the same way the arithmetic operators do, or a per-row mask cannot be
  compared against a per-element tensor: `[2,3]` against `[3]` gives
  `[1,1,1,1,0,1]` at shape `[2,3]`. And the mask must be constant: a
  comparison is not differentiable, so a mask that joined the graph would send
  backward looking for a derivative that does not exist -- both operands are
  `requires_grad=true` and the result is still `requires_grad=false` with
  `grad=None`.

  The remaining three pin the values, the pairing with `select` (mask
  `[1,0,1]` gives `[1,-1e9,3]`, with `x.grad=[1,0,1]` and `pad.grad=[0,1,0]`
  so the unit gradient lands on the branch actually taken), and the cross-type
  rejection `operands have different dtypes: f32 vs i32`.

### Changed

- `ops/elementwise.mbt` line coverage 85/109 -> 95/109. Repository coverage
  6494/8294 = 78.30% -> 6504/8294 = 78.42%, library 6449/6912 = 93.30% ->
  6459/6912 = 93.45%. Tests 848 -> 853.

### Docs

- `docs/acceptance.md` gains section 31 (the equality mask); "not in this
  slice" moves to 32.
- `docs/roadmap.md`: Phase 4 gains S27.

## [0.1.174] - 2026-12-18

### Added

- `nn/conv_export_sprint26_wbtest.mbt`: the export path of a convolution
  layer. Deploying a trained layer means copying its kernel into a document,
  and the exporter can only call `weight()` / `bias_tensor()` -- it does not
  see the private fields. So those getters must hand out the tensors the layer
  computes with, not snapshots: an exporter that read a copy and then trained
  another step would write stale weights without any error.

  Identity is proved the only way it can be: mutating `weight().data[0]` in
  place changes the layer's output for the same input. Shape and value equality
  would hold for a copy too, so they are necessary but not sufficient. The
  parameter list is `[kernel, bias]` with the same numbers as the getters, a
  biasless layer reports `None` and one parameter, and `stride()` / `padding()`
  match the constructor. Finally the kernel and the bias each survive
  `serialize()` -> `deserialize()`, so a writer that only handles the larger
  tensor is ruled out.

### Changed

- `nn/conv.mbt` line coverage 18/21 -> 20/21. Repository coverage
  6492/8294 = 78.27% -> 6494/8294 = 78.30%, library 6447/6912 = 93.27% ->
  6449/6912 = 93.30%. Tests 845 -> 848.

### Docs

- `docs/acceptance.md` gains section 30 (the export path); "not in this slice"
  moves to 31.
- `docs/roadmap.md`: Phase 4 gains S26.

## [0.1.173] - 2026-12-18

### Added

- `train/history_json_grammar_sprint25_wbtest.mbt`: the training-history
  document's grammar, one sentence per malformation. The round trip was
  already tested, but only as "raises IoError" -- not "raises for this reason".
  The reader is the only thing between a truncated or hand-edited curve and
  `best_epoch` pointing at a row that is not that epoch.

  Document level: not an object, missing `format`, a different tag
  (`history format mtorch-history/2 is not mtorch-history/1`), missing `rows`.
  Row level: not an object, a missing or non-numeric `epoch`, an epoch that does
  not equal its position (`claims epoch 1, expected 0`), a missing `loss`, and
  a `metric` that is present but not a number. Broken JSON keeps the parser
  text behind `invalid history json:`.

  "No metric" and "metric is not a number" stay two sentences: the first is the
  normal shape of an epoch without a validation pass, the second is a broken
  document. Epoch is checked before loss because the epoch decides where the
  row sits on the curve. On the writing side, a record with one metric among
  two rows contains `"metric"` exactly once -- the field is omitted, not
  written as `null`.

### Changed

- `train/history_json.mbt` line coverage 47/55 -> 53/55. Repository coverage
  6486/8294 = 78.20% -> 6492/8294 = 78.27%, library 6441/6912 = 93.19% ->
  6447/6912 = 93.27%. Tests 840 -> 845.

### Docs

- `docs/acceptance.md` gains section 29 (history document grammar); "not in
  this slice" moves to 30.
- `docs/roadmap.md`: Phase 4 gains S25.

## [0.1.172] - 2026-12-18

### Added

- `ir/einsum_spec_sprint24_wbtest.mbt`: the einsum spec as a small language.
  The spec is encoded into node attributes as three length-prefixed label
  groups, so the reader and the writer must agree. An encoding that decodes
  differently is worse than a rejection: the graph runs while the operator and
  its attributes disagree.

  Round trip: `ij,jk->ik`, `ab,bc->ac`, `ij,j->i` and `abc,cd->abd` survive
  encode and decode verbatim; `ij,jk->ik` encodes to nine attributes. Text
  refusals, each verbatim: two arrows (`has two arrows`), a misplaced comma
  both at `ij,,jk->ik` and after the arrow at `ij,jk->i,k`, a non-letter label,
  a missing `->`, and an empty operand (`needs two operands`). Attribute
  refusals: fewer than three groups, a declared length longer than what
  follows (`declare 2 labels with 1 left`), a group member that is not a
  letter, and trailing values. Shape inference: rank mismatch (`2 and 1`),
  shared-label disagreement (`3 vs 4`), a repeated label inside one operand
  (diagonal form, reported as unsupported rather than as a shape error) and
  two output mistakes -- an unknown label and a repeated one.

  The comma rule is explicit rather than incidental: it may appear once and
  only before the arrow, which is why both comma cases produce the same
  sentence.

### Changed

- `ir/einsum.mbt` line coverage 105/111 -> 108/110. Repository coverage
  6479/8294 = 78.12% -> 6486/8294 = 78.20%, library 6434/6912 = 93.08% ->
  6441/6912 = 93.19%. Tests 835 -> 840.

### Docs

- `docs/acceptance.md` gains section 28 (the einsum spec grammar); "not in
  this slice" moves to 29.
- `docs/roadmap.md`: Phase 4 gains S24.

## [0.1.171] - 2026-12-18

### Added

- `ops/conv_pad_sprint23_wbtest.mbt`: `conv2d` with padding, where the first
  and last windows hang off the input. Without padding the accumulation loops
  never reach their boundary branches, so those paths had no numeric evidence.

  Forward: a `2x2` input with a `2x2` all-ones kernel and `padding=1` gives
  `[[1,3,2],[4,10,6],[3,7,4]]` -- the corner window sees one real element, the
  centre sees four. Backward: every input element lies under four of the nine
  windows (gradient all `4`), each kernel tap accumulates `1+2+3+4` (gradient
  all `10`), and `4 taps x 10` equals the sum of the output, so the two
  directions agree on the total. With `stride=2` and `padding=1` each of the
  four windows covers exactly one corner, so the output reproduces the input
  `[1,2,3,4]` -- the opposite of the "windows straddle the corner" intuition.

  The padded bound is checked as its own rule: a `5x5` kernel on a `2x2` input
  needs `4x4` of padded plane, is refused at `padding=1` and runs at
  `padding=3`, where only the centre window carries data. A bias shorter than
  the output channels is refused with
  `conv2d bias must have one value per output channel`, and `[1,2,3]` shifts
  the three planes to `4/5/6`.

### Changed

- `ops/conv.mbt` line coverage 66/73 -> 67/73. Repository coverage
  6478/8294 = 78.10% -> 6479/8294 = 78.12%, library 6433/6912 = 93.07% ->
  6434/6912 = 93.08%. Tests 830 -> 835.

### Docs

- `docs/acceptance.md` gains section 27 (padding and border backward);
  "not in this slice" moves to 28.
- `docs/roadmap.md`: Phase 4 gains S23.

## [0.1.170] - 2026-12-18

### Added

- `gradcheck/gate_sprint22_wbtest.mbt`: the checker as an object under test.
  `gradcheck` is what the rest of the suite trusts when it claims a derivative
  is right, so its own failure modes matter more than its successes. Two are
  silent if untested -- a report that says `ok` regardless of the numbers, and
  a refusal that names the wrong reason.

  Covered: `numerical_grad` reproduces `2x` for `sum(x*x)` within `1e-3`;
  `check` agrees at the default tolerance (`checked = 3`, `max_abs <= 1e-2`);
  `check` disagrees when the tolerance is pushed to `1e-9`, below the f32 noise
  floor of the central difference, and `assert_ok` raises
  `gradcheck failed: max_abs=... over 3 entries`; the three input refusals
  (empty, `requires_grad=false`, non-scalar output) are compared verbatim;
  `check_vjp` reports both shapes on a cotangent mismatch and passes an
  asymmetric cotangent `[0.3, -1.7, 2.1]`.

  Tightening the tolerance below the noise floor is what separates "the check
  ran and agreed" from "the check ran and disagreed": an implementation that
  hard-codes `ok = true` passes every positive case and fails that one. The
  asymmetric cotangent matters for the same reason -- `ones` only sees row sums
  of the Jacobian, so a backward that swaps two output coordinates slips past.

### Changed

- `gradcheck/gradcheck.mbt` line coverage 46/68 -> 49/68. Repository coverage
  6475/8294 = 78.07% -> 6478/8294 = 78.10%, library 6430/6912 = 93.03% ->
  6433/6912 = 93.07%. Tests 825 -> 830.

### Docs

- `docs/acceptance.md` gains section 26 (the checker's own failures);
  "not in this slice" moves to 27.
- `docs/roadmap.md`: Phase 4 gains S22.

## [0.1.169] - 2026-12-18

### Added

- `ops/broadcast_grad_sprint21_wbtest.mbt`: gradients through broadcasting.
  A broadcast operand is stored once but read many times, so its gradient must
  be the sum over every position that read it. Assigning instead of
  accumulating keeps the shape and a plausible value (the last element's
  contribution), so the tests compare elements rather than totals.

  `add` with `[2,1] + [1,3]`: forward `[[11,21,31],[12,22,32]]`, `dx = [3,3]`
  (column count), `dy = [2,2,2]` (row count). A scalar plus `[2,3]` gives
  `ds = [6]` and `dm` all ones. `mul` with `[2,1] x [1,3]`: `dx = [6,6]`
  (`sum(y)`), `dy = [3,3,3]` (`sum(x)`) -- assigning would yield `[2,2,2]`, the
  same shape and the same total. `div` with `[2,1] / [1,2]`: `dx = 0.75`,
  `dy = [-3, -0.75]`. The last case sends one leaf through both the same-shape
  fast path and the broadcasting path and checks the sum (`3`), so acc_grad is
  additive rather than overwriting.

### Changed

- Tests 820 -> 825. Coverage is unchanged (6475/8294 = 78.07% repository,
  6430/6912 = 93.03% library): the broadcasting branch was already reached by
  existing tests, so this round buys assertion strength, not lines.

### Docs

- `docs/acceptance.md` gains section 25 (backward through broadcasting);
  "not in this slice" moves to 26.
- `docs/roadmap.md`: Phase 4 gains S21.

## [0.1.168] - 2026-12-18

### Added

- `ops/broadcast_sprint20_wbtest.mbt`: the two index primitives every
  elementwise operator stands on. `broadcast_index_map` is pinned for each
  broadcast species -- trailing (`[2,3] <- [3]` gives `[0,1,2,0,1,2]`), size-1
  axis (`[2,3] <- [1,3]` the same, `[2,3] <- [2,1]` gives `[0,0,0,1,1,1]`),
  scalar (`[2,3] <- []` all zeros) and mixed (`[2,2,2] <- [2,1,2]` gives
  `[0,1,0,1,2,3,2,3]`). `coords_of` is checked as its inverse: on four shapes,
  every element satisfies `sum(coord * stride) == flat`.

  Note the `[2,3] <- [2,1]` map indexes the *broadcast operand* (two elements),
  not the output, so entries are `0` and `1`. Getting that backwards leaves the
  shape right and the values wrong.

  `resolve_dim` accepts negatives and rejects out-of-range indices with
  `dimension 3 out of range for rank 3`, keeping the value the caller wrote
  (`-4`, not the normalised `-1`). Binary operators refuse mismatched dtypes
  (`operands have different dtypes: f32 vs i32`) and mismatched devices
  (`operands live on different devices: cpu vs cuda:0`), the latter exercised
  by placing one operand on `cuda:0` with the same dtype.

### Changed

- `ops/util.mbt` line coverage 25/28 -> 27/28. Repository coverage
  6473/8294 = 78.04% -> 6475/8294 = 78.07%, library 6428/6912 = 93.00% ->
  6430/6912 = 93.03%. Tests 815 -> 820.

### Docs

- `docs/acceptance.md` gains section 24 (broadcast index map and dimension
  resolution); "not in this slice" moves to 25.
- `docs/limits.md` records the zero-stride branch in `broadcast_index_map` as
  unreachable: it needs a zero-length output axis, and `numel_of` is then zero
  so the loop body never runs.
- `docs/roadmap.md`: Phase 4 gains S20.

## [0.1.167] - 2026-12-18

### Added

- `ops/avg_pool_sprint19_wbtest.mbt`: `avg_pool2d` had no direct test -- it
  was reached only through shape inference. Four sentences of geometry
  refusal (rank, non-positive kernel, non-positive stride, window larger than
  input) are now compared verbatim, and the arithmetic is pinned in both
  directions. Forward: `3x3` input with `kernel=2, stride=1` gives
  `[[3, 4], [6, 7]]`; the default `stride = kernel` tiles to `[[3]]`; a
  `kernel=3` window averages everything to `5`. Backward: differentiating
  `sum` over overlapping windows gives `0.25` at a corner, `0.5` along an edge
  and `1.0` at the centre -- coverings times `1/(k*k)`, which is exactly what
  an assigning (rather than accumulating) backward pass would collapse.

### Changed

- `ops/pool.mbt` line coverage 22/26 -> 25/26. Repository coverage
  6470/8294 = 78.01% -> 6473/8294 = 78.04%, library 6425/6912 = 92.95% ->
  6428/6912 = 93.00%. Tests 811 -> 815.

### Docs

- `docs/acceptance.md` gains section 23 (pooling divisor and backward
  accumulation); "not in this slice" moves to 24.
- `docs/limits.md` records the unreachable `out_h <= 0` guard: with
  `kernel <= h` and `s >= 1`, `(h - kernel) / s + 1` is at least one.
- `docs/roadmap.md`: Phase 4 gains S19.

## [0.1.166] - 2026-12-18

### Added

- `ir/serialize_grammar_sprint18_wbtest.mbt`: every refusal the graph reader
  (`graph_from_json`) performs, asserted as a sentence. Document level: not an
  object, missing or unsupported `format` tag, missing array field, `inputs`
  whose elements are not shapes, and an empty `inputs` list. Node level: not an
  object, missing `op`, wrong types for `attrs`, `text`, `shape` and `inputs`,
  and each of the two missing-field messages. Index positions must hold
  integers (`node shape holds a non-integer`), value positions numbers
  (`node attrs holds a non-number`), and broken JSON is reported as
  `invalid graph json: ...` with the parser text carried through.

  The field order is part of the contract and the tests are laid out to hit it:
  `format` before `inputs`, the node object before `op`, then `attrs`, `text`,
  `shape`, `inputs`. An empty `inputs` list and a missing one stay two distinct
  sentences -- merging them would report "this model has no inputs" as "the
  field was forgotten".

### Changed

- `ir/serialize.mbt` line coverage 122/166 -> 138/166. Repository coverage
  6454/8294 = 77.82% -> 6470/8294 = 78.01%, library 6409/6912 = 92.72% ->
  6425/6912 = 92.95%. Tests 805 -> 811.

### Docs

- `docs/acceptance.md` gains section 22 (reader grammar), and the "not in this
  slice" section moves to 23.
- `docs/roadmap.md`: Phase 4 gains S18.

## [0.1.165] - 2026-12-18

### Added

- `ir/shape_reject_sprint17_wbtest.mbt`: every rejection `OpKind::infer_shape`
  performs, asserted as a sentence with its prefix. Arity comes first
  (`op add expects 2 inputs, got 1`), then rank and contraction for `matmul`,
  the two `linear` cases (weight rank, last dimension), both `reshape` cases
  (negative target, element count), four `conv2d` cases (layout, channel,
  stride, window), the two pooling families -- which differ: `avg_pool2d`
  rejects up front on `k > side`, `max_pool2d` through the output size -- then
  `permute`, `pad`, `topk` parameters and three `sdpa` relations (batch,
  feature width, value rows).

  Because `Conv2d`, `Linear` and `Sdpa` all take three operands, the layout
  cases must supply the third operand or they hit the arity check first; the
  test makes that ordering explicit so an arity error is never mistaken for a
  layout error.

### Changed

- `ir/shape_infer.mbt` line coverage 224/252 -> 238/252. Repository coverage
  6440/8294 = 77.65% -> 6454/8294 = 77.82%, library 6395/6912 = 92.52% ->
  6409/6912 = 92.72%. Tests 798 -> 805.

### Docs

- `docs/acceptance.md` gains section 21 (shape-inference refusals).
- `docs/limits.md` gains the refusal-surface row.
- `docs/roadmap.md`: Phase 4 gains S17.

## [0.1.164] - 2026-12-18

### Added

- `docs/errors.md`: fifteen of the most common `TorchError` messages, each with
  the condition that raises it, what to do instead, and the file that owns the
  text -- from `matmul expects two rank-2 inputs` through
  `SGD learning rate must be positive` to `planning requires at least one
  backend`. The page also states the prefix rule: `ShapeMismatch` is a shape
  disagreement, `InvalidArgument` a bad parameter value, and `e.to_str()`
  carries the prefix while `catch` branches usually should not match on it.

- `scripts/check_errors.mjs`: reads the table, and for every row checks that the
  path exists and that the message still appears verbatim in that source file.
  A reworded message with a stale doc fails the build instead of quietly
  misdirecting a reader who searched the old text. `--self-test` runs the row
  parser on a two-line sample first.

### Docs

- CI `quality` gains an `Error catalogue` step, alongside `Quickstart drift`
  and `Limits evidence`.
- `docs/acceptance.md` gains section 20; "explicitly not done" moves to 21.
- `docs/roadmap.md`: Phase 4 gains S16.

## [0.1.163] - 2026-12-18

### Added

- `ir/backend_contract_sprint15_wbtest.mbt`: the wasm claim turned into
  arithmetic. The vocabulary is 40 operators, wasm claims 33, and the seven
  exclusions are named in order (`argmax`, `conv2d`, `max_pool2d`,
  `batch_norm`, `cross_entropy`, `avg_pool2d`, `einsum`). Seven exclusions carry
  five distinct reasons, and the test asserts that the three windowed operators
  share one on purpose -- one missing kernel covers all three -- while each
  reason runs past twenty characters and names its own machinery (`SIMD`,
  `kernel`, `batch axis`, `contraction`). The cost model is pinned at three
  points: metadata-only operators cost `0` on both backends, `relu` on `[8,8]`
  is `64` (cpu) versus `32` (wasm), and `matmul` is `256` versus `384` -- the
  one shape class where wasm is the more expensive target, which is why the
  planner keeps heavy nodes on `cpu-ref`. The reference backend claims all 40
  and calls itself `cpu-ref`; the lowered program opens with
  `# lowered for <backend>: N nodes` and lists nodes in graph order.

### Changed

- `ir/backend.mbt` 32/42 -> fully covered. Repository coverage
  6430/8294 = 77.53% -> 6440/8294 = 77.65%, library 6385/6912 = 92.38% ->
  6395/6912 = 92.52%. Tests 793 -> 798.

### Docs

- `docs/acceptance.md` gains section 19 (backend claims as arithmetic).
- `docs/limits.md` gains the wasm subset row.
- `docs/roadmap.md`: Phase 4 gains S15.

## [0.1.162] - 2026-12-18

### Added

- `nn/norm_eval_sprint14_wbtest.mbt`: seven assertions that separate the two
  questions `BatchNorm2d` answers. Eval mode reads only the running buffers:
  with `rm=1`, `rv=4`, `eps=0` the input `[3,5]` becomes `[1,2]`, while the
  same input through the batch statistics (mean 4, variance 1) is `[-1,1]`.
  Training folds the batch in with the configured momentum: `momentum=0.5`
  over `[2,6]` moves `rm` to `2` and `rv` to `2.5`, then to `3` and `3.25` on
  a second pass. After one `momentum=1.0` pass, eval output becomes
  `(x-2)/sqrt(2/3)`. A zero-variance channel returns `0`, not `NaN`, because of
  `eps`. `LayerNorm` keeps zero mean and unit variance for `eps=0`, collapses a
  constant row to `beta`, and `Sequential.set_training` is shown to carry the
  flag through to both modes.

### Changed

- `nn/norm.mbt` line coverage 46/52 -> 50/52; repository coverage
  6426/8294 = 77.48% -> 6430/8294 = 77.53%, library 6381/6912 = 92.32% ->
  6385/6912 = 92.38%. Tests 786 -> 793.

### Docs

- `docs/acceptance.md` gains section 18 (normalisation paths); "explicitly not
  done" moves to 19.
- `docs/limits.md` gains a row for the train/eval split.
- `docs/roadmap.md`: Phase 4 gains S14.

## [0.1.161] - 2026-12-18

### Added

- `ops/topk_edges_sprint13_wbtest.mbt`: five boundary cases for `topk`, the one
  operator in the decoding path that carries both an order and an index. A
  rank-0 tensor is refused with its own message. Ties keep the lower index
  first in both directions (`[3,1,3,2]`, k=2 gives values `[3,3]` at `[0,2]`
  and values `[1,2]` at `[1,3]`), and a line of identical values still returns
  `[0,1]`. `k` equal to the line length returns the whole line sorted. A
  `permute([1,0])` input is read by stride: column maxima `[4,5,3]` at
  `[1,0,0]`, with the gradient landing on flat positions `3/1/2` of the
  original tensor. The result keeps the input dtype and device.

### Changed

- `docs/limits.md` now explains the five remaining uncovered lines in
  `ops/topk.mbt` as structurally unreachable: the `k` range check runs before
  the empty-line check, so `[2,0]` rejects every `k`, and a zero leading axis
  forces `outer = 0`, so the `size == 0` coordinate branch never runs.
- Repository coverage 6425/8294 = 77.47% -> 6426/8294 = 77.48%, library
  6380/6912 = 92.30% -> 6381/6912 = 92.32%. Tests 781 -> 786.

### Docs

- `docs/acceptance.md` gains section 17 (`topk` boundaries); "explicitly not
  done" moves to 18.
- `docs/roadmap.md`: Phase 4 gains S13.

## [0.1.160] - 2026-12-18

### Added

- `ir/audit_drift_sprint12_wbtest.mbt`: six plans, each built to trigger one
  kind of disagreement that `ExecPlan::audit` knows about, with the expected
  messages compared exactly rather than by `contains`. A plan one node short
  reports `plan assigns 1 nodes, graph has 2`; two assignments with one id
  report `plan has 1 node ids for 2 assignments`; assignments pointing at the
  graph input or past the last node report `points at value 0 / 99, which is
  not a node`; a segment that starts at the wrong node fires both the order and
  the coverage message; an empty segment list reports coverage only, because
  the boundary-copy rule does not apply; and forcing `argmax` onto `wasm`
  reports `node 1 (argmax) is assigned to "wasm", which does not support it`
  while the planner's own assignment of the same graph stays executable.

### Changed

- `ir/audit.mbt` line coverage 32/42 -> fully covered. Repository coverage
  6415/8294 = 77.35% -> 6425/8294 = 77.47%, library 6370/6912 = 92.16% ->
  6380/6912 = 92.30%. Tests 775 -> 781.

### Docs

- `docs/acceptance.md` gains section 16 (plan audit counter-examples); the
  "explicitly not done" section moves to 17.
- `docs/roadmap.md`: Phase 4 gains S12.

## [0.1.159] - 2026-12-18

### Added

- `optim/sgd_branches_sprint11_wbtest.mbt`: seven assertions that pin the
  optional branches of `SGD` to explicit numbers instead of "does not panic".
  Under one gradient, plain/momentum/nesterov produce `0.8 / 0.62 / 0.675`, so
  the difference can only come from the momentum term. Nesterov equals momentum
  on the first step (velocity starts at zero) and diverges on the second.
  `exempt_rank=1` decays the rank-2 weight (`1.0 -> 0.95`) and leaves the rank-1
  bias at `1.0`. `lr_scale=[1.0, 0.5]` yields `0.8 / 0.9`, and
  `set_learning_rate(0.4)` keeps the ratio (`0.4 / 0.7`) rather than resetting
  it. Per-parameter norm clipping caps each gradient by its own norm, value
  clipping clamps both ends and keeps the middle, and the three constructor
  rejections (`lr <= 0`, `momentum = 1.0`, nesterov without momentum) are
  compared word for word.

### Changed

- `optim/sgd.mbt` line coverage 62/77 -> 70/77; repository coverage
  6407/8294 = 77.25% -> 6415/8294 = 77.35%, library 6362/6912 = 92.04% ->
  6370/6912 = 92.16%. Tests 768 -> 775.

### Docs

- `docs/acceptance.md` gains section 15 (optimizer branches); the "explicitly
  not done" section moves to 16.
- `docs/roadmap.md`: Phase 4 gains S11, and a stray bullet left over from S9 is
  removed.

## [0.1.158] - 2026-12-18

### Added

- `docs/limits.md`: every measured boundary in one page -- dtype precision,
  empty-tensor reductions, the `Tensor::max_value` panic that the `ops` layer has
  to guard, slice equivalence, resume equality, schedule composition order, the
  kernel transpose asymmetry, the WASM operator subset, and the benchmark caveat.
  Each row carries the file that proves it.

- `scripts/check_limits.mjs`: checks that every backticked path on that page
  exists, that the README links the page, that the "explicitly not done" section
  survives, and that at least ten evidence rows are present. `--self-test` runs
  the extractor first, so a broken regex fails instead of silently finding
  nothing and reporting success.

### Changed

- CI `quality` gains a `Limits evidence` step.
- README's coverage line and acceptance section 7 now quote the 0.1.157
  measurement (library 6362/6912 = 92.04%) instead of the previous run.

### Docs

- `docs/acceptance.md` section 14 records what the limits gate refuses.
- `docs/roadmap.md`: Phase 4 gains S10.

## [0.1.157] - 2026-12-18

### Added

- `examples/minimal.mbt` + `examples/minimal_wbtest.mbt`: sprint S9, the three
  lines a reader copies after `moon add`. They are compiled and asserted like any
  other code: shape `[1, 3]`, agreement with a hand-computed `matmul + bias` to
  `1e-6`, three outputs that are not all equal (so a zero-returning stub cannot
  pass), and two calls that agree bit for bit.

- `scripts/check_quickstart.mjs`: compares the first `moonbit` fence after the
  README's `<!-- quickstart -->` marker against the `BEGIN/END quickstart` region
  in `examples/minimal.mbt`, normalising only trailing whitespace, blank lines and
  `//` comments, and refusing a snippet longer than five lines. `--self-test`
  exercises both parsers first, so a broken extractor fails loudly instead of
  reporting "identical".

### Changed

- Tests 766 -> 768; coverage 6403/8290 = 77.24% -> 6407/8294 = 77.25%
  (library 6358/6908 = 92.04% -> 6362/6912 = 92.04%).
- CI `quality` gains a `Quickstart drift` step: a README example that no longer
  matches the compiled one fails the build.

### Docs

- `docs/acceptance.md` section 13 records the three links of the chain (source,
  correctness, consistency) instead of just claiming "the example works".
- `docs/roadmap.md`: Phase 4 opens with S9.

## [0.1.156] - 2026-12-18

### Added

- `cmd/convbench`: sprint S8, the bundle-inference benchmark. Same conv net, same
  `1x1x6x6` input, three paths timed side by side -- the eager module, a
  hand-written op chain over the served weights, and the reloaded document. Each
  path gets 20 iterations per round, best of 5 rounds, with tensors and the
  document built before any clock starts.

  Measured here: eager `0.0221` / plain `0.0173` / bundle `0.0120` ms on native,
  `0.0342` / `0.0306` / `0.0273` ms on wasm. `bundle/eager` is `0.54x` and
  `0.80x`: serving is not more expensive than calling the trained layer, because
  reloaded weights carry no gradient history and the interpreter therefore builds
  no tape. At 75 elements the cost is allocation, not arithmetic, so the table is
  only meaningful as a same-machine A/B.

- `scripts/check_convbench.mjs`: structural gate over both targets' output. It
  checks that all three paths are present and that the ratios are finite and
  positive; it deliberately sets no timing threshold.

### Changed

- Tests 762 -> 766; coverage 6384/8197 = 77.88% -> 6403/8290 = 77.24%, library
  unchanged at 6358/6908 = 92.04% (the new `cmd/convbench` lines enter the `cmd`
  denominator, which the library gate excludes).
- CI `bench` job now runs `cmd/convbench` on wasm and native and gates its output,
  so an inference path that stops being reported fails the build.

### Docs

- `docs/benchmarks.md` section "模型包推理基准" carries the table and the caveat
  that the ratio is the durable number and the milliseconds are not.
- `docs/acceptance.md` section 12 records the three-path comparison; the manual
  numbering gap between section 11 and the closing section is fixed.

## [0.1.155] - 2026-12-18

### Added

- `examples/conv_bundle.mbt` + `examples/conv_bundle_wbtest.mbt`: sprint S7 takes
  the train-export-serve path past `Linear` and onto a conv net,
  `conv2d(1->2, k3, p1) -> relu -> max_pool2d(2) -> reshape(18) -> linear(18->3)`.
  After 40 Adam steps the two documents (one with `max_pool2d`, one with
  `avg_pool2d`) are reloaded and compared against the eager model on three
  probes: the largest absolute difference is exactly `0.0` on both paths.

- The kernel crosses the boundary **without** a transpose -- `nn.Conv2d` stores
  `[out, in, k, k]`, which is what `ops.conv2d` reads -- while `Linear` still has
  to transpose. That asymmetry is the reason the rule is per-operator: a bundle
  built by "transpose every 2-D weight" would be wrong for exactly one of the two
  layers, and would still load and still return the right shape.

- `nn.Conv2d::weight`, `::bias_tensor`, `::stride`, `::padding`: the deployment
  path has to read a trained kernel without the layer's help, so these are public
  like `Linear`'s accessors.

### Changed

- Tests 759 -> 762; coverage 6303/8114 = 77.68% -> 6384/8197 = 77.88%
  (library 6277/6825 = 91.97% -> 6358/6908 = 92.04%), because the new `Conv2d`
  accessors are covered by the same tests that use them.

### Docs

- `docs/acceptance.md` section 11 records the three places a conv bundle can be
  silently wrong (kernel transpose, pool op kind, flatten order) and the two
  documents' measured agreement.
- `docs/roadmap.md`: S7 done; S8 stays at 0.1.156.

## [0.1.154] - 2026-12-18

### Added

- `optim/schedule_combos_sprint6_wbtest.mbt`: sprint S6, treating a schedule as
  a `epoch -> rate` function and checking 40 epochs of it against a hand table.
  `StepLR(0.4, step_size=10, gamma=0.5)` walks `0.4 / 0.2 / 0.1 / 0.05` with
  `lr(10) == lr(9) / 2` exactly, not approximately. `WarmupCosineLR(0.3,
  warmup=5, t_max=40)` ramps `0.06, 0.12, 0.18, 0.24, 0.3`, hands over with
  `lr(5) == lr(4)` so the rate does not spike at the join, crosses 0.15 between
  epoch 22 and 23 (the decay half-way point is 22.5, not 25), reaches exactly
  `0.0` at `t_max`, and matches the closed form `0.3*(1+cos(3*pi/7))/2` at epoch
  20 to `1e-15`. Multiplying a warmup into a `StepLR` scales the decades without
  moving their boundaries. `ReduceLROnPlateau(1.0, factor=0.5, patience=1)` over
  forty flat metrics makes 19 reductions, ends at `0.5^19 = 1.9073486328125e-6`,
  and every single change is either flat or exactly one factor down.

- The last test pins the composition order: warmup `0.36` times plateau `0.5` is
  `0.18`, while "warmup replaces plateau" gives `0.36`. The two differ by exactly
  a factor of two, and only inside the warmup window, which is why a replacement
  bug can survive a short smoke test.

### Changed

- Tests 754 -> 759; coverage unchanged at 6303/8114 = 77.68% (library
  6277/6825 = 91.97%), since the sprint adds assertions rather than new library
  branches.

### Docs

- `docs/roadmap.md`: Phase 2 is complete with S6, and the S1-S5 rows now carry
  the versions they actually shipped in (`0.1.148`, `0.1.150`, `0.1.151`,
  `0.1.152`, `0.1.153`) instead of all pointing at the latest tag; S7 and S8
  move to `0.1.155` and `0.1.156`.

## [0.1.153] - 2026-12-18

### Added

- `train/slice_equivalence_sprint5_wbtest.mbt`: sprint S5, drawing the line
  between layers where gradient accumulation is the same arithmetic and layers
  where it is not. A linear stack reproduces the batch bit for bit (difference
  exactly `0.0`), and `micro_batch=4` over eight samples takes the same step as
  one full batch (`dw` and `db` both `0.0`, report says 2 slices / 1 batch /
  8 samples). Training-mode `BatchNorm2d` does not: slicing an eight-value half
  normalises it by its own statistics and moves the largest element by `0.758`,
  in a systematic direction rather than as noise. Training-mode `Dropout` does
  not either: its mask advances per element, so at `p = 0.5` a disagreement is
  exactly `2.0`, while in eval mode both layers agree to `0.0`.

### Docs

- `docs/acceptance.md` section 9 is new: a table of which layers are slice
  equivalent and the measured magnitude when they are not, so "accumulation
  equals a big batch" is a claim with a boundary instead of a slogan.

### Changed

- Coverage 6301/8114 = 77.66% -> 6303/8114 = 77.68%; library packages
  6275/6825 = 91.94% -> 6277/6825 = 91.97%.

Tests 749 -> 754. Phase 2 continues with S6 (learning-rate schedule
combinations).

## [0.1.152] - 2026-12-18

### Added

- `optim/resume_sprint4_wbtest.mbt`: sprint S4, five more resume paths held to
  bit equality rather than a tolerance. SGD with Nesterov momentum (5 + 5
  steps), RMSprop (4 + 4), AdamW with decoupled decay (3 + 3), two parameters
  under Adam driven by a coupled loss so a swapped state slot cannot hide
  (3 + 3), and `ReduceLROnPlateau` restarted alongside its optimizer over eight
  epochs -- the rate sequence for the resumed epochs, `reductions`,
  `best_metric` and `bad_epochs` all match the run that was never interrupted.

### Notes

- A tolerance here would hide the exact bug the test is for: a dropped moment
  or a reset step counter still lands close after a few steps, but it does not
  reproduce the same arithmetic. Every assertion is `.abs() == 0.0` or an exact
  equality on the derived loss.

### Changed

- Coverage 6298/8114 = 77.62% -> 6301/8114 = 77.66%; library packages
  6272/6825 = 91.9% -> 6275/6825 = 91.94%.

Tests 744 -> 749. Phase 2 continues with S5 (gradient accumulation vs a real
batch).

## [0.1.151] - 2026-12-18

### Added

- `ops/stable_at_scale_wbtest.mbt`: closes sprint S3 with seven tests at the
  logit scale a real model actually reaches. `softmax` on `[1e4, 1e4 + 1]`
  stays a finite distribution summing to one (and shifting the whole row by 1e4
  moves it by less than 1e-7), `log_softmax` keeps the gap exact to 5e-7, and a
  `2e4` spread saturates the tail to `[1, 0]` / `[0, -20000]` instead of
  running through `log(0) = -inf`. `bce_with_logits` returns 0 for a confident
  correct prediction and exactly `1e4` for a confident wrong one, where a naive
  `log(sigmoid(x))` would produce `-inf` and `+inf`. `layer_norm` keeps the
  unit that separates 1e4, 1e4 + 1 and 1e4 + 2 (z-scores of
  `-1.2247356 / 0 / 1.2247356`).

### Notes

- Cross-backend: the fast `exp` on wasm and js differs from libm on native by
  one f32 ulp (`0.7310585379600525` vs `0.7310585975646973`). The assertion is
  written `1.5e-7` wide, which is tight enough that any larger drift fails.
- Storage saturates at the f32 boundary: `1e39` stores as `Infinity`, so a row
  of such values softmaxes to NaN. That limit is pinned rather than papered
  over; the reachable range is f32's.

Tests 737 -> 744. Sprint S3 is complete; Phase 1 is closed.

## [0.1.150] - 2026-12-18

### Fixed

- `ops/activation.mbt`: `softmax` and `log_softmax` accepted integer and boolean
  tensors, computed the distribution in f64, and then wrote it back through the
  storage cast — an I32 result was `[0, 0]` with a sum of 0, and a BOOL result
  was `[1, 1]` with a sum of 2. Both now raise
  `InvalidArgument: softmax expects a float dtype, got i32` (and the
  `log_softmax` counterpart) instead of returning something that is not a
  distribution.

### Added

- `ops/bf16_dtype_wbtest.mbt`: closes sprint S2. BF16 keeps eight significant
  bits scaled to the exponent (`0.1 -> 0.10009765625`, `1/3 -> 0.333984375`,
  `1234.5 -> 1232`), `add` rounds once onto the normalised grid
  (`0.30078125`), `matmul` error is bounded by the sum of three half-ulps
  (`< 5.0e-3`) with the exactly representable cells pinned, and `softmax`
  returns `0.474609375 / 0.5234375` summing to `0.998046875` — off by exactly
  one 2^-8 step, which is the most BF16 can do at 1.0. The mixed-dtype matrix
  asserts `bf16 vs f16`, `f16 vs f32` and `i32 vs f32` wordings across `div`,
  `sub`, `add` and `matmul`, and shows that `relu`, `sum` and `mean` do keep an
  integer dtype where they have an integer meaning.

### Changed

- Coverage 6294/8110 = 77.61% -> 6298/8114 = 77.62%; library packages
  6268/6821 = 91.89% -> 6272/6825 = 91.9%.

Tests 730 -> 737. Sprint S2 is complete; S3 (numerical stability) is next.

## [0.1.149] - 2026-12-18

### Added

- `ops/mixed_precision_wbtest.mbt`: the first slice of sprint S2, pinning what
  the storage cast actually does so "close enough" stops being an argument.
  F16 keeps eleven significant bits (`0.1` stores as `0.0999755859375`), an op
  rounds once at the write and rounds half away from zero
  (`0.0999755859375 + 0.199951171875 = 0.300048828125`), `matmul` and `softmax`
  stay within half an ulp of the exact result (`4.8828125e-4`), I32 truncates
  towards zero before the op runs (`0.5` multiplies as `0`, so `1 * 0.5 = 0`),
  and BOOL collapses to a flag. Every dtype mismatch asserts its wording:
  `DTypeMismatch: operands have different dtypes: f16 vs f32` for `add`, `mul`
  and `matmul`.

### Changed

- Coverage is unchanged at 6294/8110 = 77.61%; the new tests exercise paths that
  already had cases, and exist to stop the rounding rule from drifting silently.

Tests 723 -> 730.

## [0.1.148] - 2026-12-18

### Fixed

- `ops/reduce.mbt`: `max`, `min` and `argmax` read `data[0]` before checking for
  an empty buffer, so an empty tensor panicked instead of reporting a typed
  error — a shape a validation split with no rows reaches directly. All three
  now raise `InvalidArgument` naming the shape (`max of an empty tensor is
  undefined, got shape [0]`). `mean` divided by `numel()` and answered `NaN`,
  which silently poisoned any loss it touched; it now raises with the same
  wording, and `mean_dim` refuses an empty axis and names the dimension
  (`... got shape [2, 0] at dim 1`).
- `sum` keeps its additive identity: `sum` of an empty tensor is still `0`, which
  is the case the formal proof `gsum` in `formal/MTorch/Accum.lean` starts from.

### Added

- `ops/empty_input_wbtest.mbt`: six tests covering the shapes a run actually
  reaches at its edges — empty tensor, trailing empty dimension `[2, 0]`, single
  element, `[1, 1]` single element, row / column / rank-0 broadcasting, and the
  three broadcast-mismatch messages (which carry both shapes).

### Changed

- Sprint S1 of `docs/roadmap.md` is closed with this release, and the remaining
  sprint numbers move forward by one (S2 0.1.149 … S8 0.1.155).

Tests 717 -> 723. Coverage 6284/8100 = 77.58% -> 6294/8110 = 77.61%;
library packages 6258/6811 = 91.88% -> 6268/6821 = 91.89%.

## [0.1.147] - 2026-12-18

### Added

- `formal/`: a Lean 4 project that turns the assumptions the kernels make into
  16 theorems, with no Mathlib dependency and no `sorry`/`axiom`. Four modules
  mirror four places in the library: `Shape.lean` proves an in-bounds
  multi-index always lands inside the buffer (the obligation behind every
  flattened index), `Clip.lean` proves a clamp stays in range and is idempotent
  (why re-clipping after a resume cannot change a step), `Accum.lean` proves
  accumulation is order-insensitive and that per-slice weighting equals
  weighting the sum (the invariant `train/accum.mbt` rests on), `Softmax.lean`
  proves scaling numerators scales the denominator.
- `scripts/check_formal.mjs`: static audit (files present, toolchain pinned, no
  `sorry`/`admit`/`axiom`) plus `--build` to run `lake build` on a machine with
  Lean; `--self-test` covers the hole detector and the theorem counter.
- `docs/formal.md` and `formal/README.md`: what is proved, what is deliberately
  not (f32 arithmetic has no ring laws; chain-rule correctness stays with
  `gradcheck`'s finite differences), and how to rebuild.

### Changed

- `quality` job runs `check_formal.mjs`, so a proof replaced by `sorry` or an
  `axiom` standing in for a theorem fails CI without needing a Lean toolchain.
- `check_release_ready.mjs` now requires `docs/roadmap.md` and `docs/formal.md`
  to be present, alongside the other five documents.
- `.gitignore` excludes `formal/.lake/`.

Evidence for this release: `lake build` ends with
`Build completed successfully (12 jobs).` (cold build ~5 s) and
`node scripts/check_formal.mjs --build` reports `ok: true` with `lakeBuild.ok:
true`.

No test or coverage change: 717 tests, 6284/8100 = 77.58%, library packages
6258/6811 = 91.88%.

## [0.1.146] - 2026-12-18

### Added

- `scripts/check_scope.mjs`: the declared first-phase scope (eleven items) is
  now machine-checked instead of described. Each item only passes on evidence a
  third party can re-read: public API comes from `pkg.generated.mbti` snapshots
  (Tensor's five fields, the 25 named MVP operators inside `ops`' 61 exports,
  `backward` / `zero_grads` / `no_grad`, the seven `nn` modules, `SGD` / `Adam` /
  `adamw`, `gradcheck`'s finite-difference entry points), behaviour comes from
  committed example and test files, and CI comes from the workflow text
  (three runner labels plus the debug/release matrix). `--online` additionally
  compares the registry's latest version and build status with `moon.mod`.
- The audit has its own `--self-test`, so a parser regression (generic function
  names, type lines, operator-table length) fails before the real check runs.
- `docs/roadmap.md`: phases and sprints after the declared scope, with the
  release rule (one sprint per version, fixed gate chain, rollback on failure)
  and an explicit do-not-do list.

### Changed

- `quality` job runs `check_scope.mjs --self-test` and `check_scope.mjs`, so a
  declared-scope regression fails CI rather than waiting for review.
- `docs/acceptance.md` gains a machine-verification table and corrects the
  CI-sample paragraph: the 7/7 run `50192919842` belongs to `v0.1.141`, and the
  latest sample is `v0.1.146` moving forward.

No test count change: 717 tests, coverage unchanged at 6284/8100 = 77.58%
(library packages 6258/6811 = 91.88%); this release adds tooling and docs.

## [0.1.145] - 2026-12-18

### Tests

- Added `nn/container_surface_wbtest.mbt`, driving the two containers that can
  change after construction and the two composite blocks that stack modules.
  `Sequential::push` and `ModuleList::push` / `set_at` had never run, and the
  `Module` impls of `MultiheadAttention` and `TransformerBlock` were never
  entered, so the forward wrappers and the feed-forward width guard were dead
  code.
- The tests check that mutation reaches the forward pass and the parameter list
  rather than only the length counter: a pushed `ReLU` joins the run without
  adding parameters, a pushed `Linear` extends `params()` with the very tensors
  that layer owns, `ModuleList::apply_at` runs one block instead of the stack,
  `set_at` rewrites the slot it replaces, and both out-of-range index messages
  name the index and the count.
- The composite blocks are pinned to the same rule as the rest of the package:
  `forward` equals `apply` element for element, the attention `embed_dim` /
  `heads` refusals and the `[1, T, D]` input guard carry their text, and
  `TransformerBlock` refuses a negative feed-forward width while
  `set_training(false)` leaves its output unchanged.

Tests 713 -> 717. Coverage 6273/8100 = 77.44% -> 6284/8100 = 77.58%;
library packages 6247/6811 = 91.72% -> 6258/6811 = 91.88%.

## [0.1.144] - 2026-12-18

### Tests

- 新增 `train/topk_guard_wbtest.mbt`（5 项）。已有的 top-k 用例只断言异常**类型**，
  `row_topk` 四条拒绝里的数字都没被检查过，而 `top_k_accuracy` 的空集分支（返回 `0.0`）
  此前从未执行——它的存在是为了让空验证集报 `0.0` 而不是除零成 `NaN`。
  - 秩：`row_topk expects a [N, C] tensor`，秩 1 与秩 3 输入分别触发；
  - `k` 两端：`top-k needs k >= 1, got 0` / `got -2`，以及
    `top-k of 4 exceeds the 3 classes available`；`k` 等于类数合法，返回每行完整排列；
  - 目标数不符：`top_k_accuracy needs one target per row: 2 vs 3`；
  - 空集：`top_k_accuracy([], [])` 精确等于 `0.0` 且 `is_nan()` 为假；
  - 入口透传：`top_k_accuracy_of_logits` 把 `k=0` 与 `k=9` 两条拒绝原样抛出，
    合法 `k=1` 时为两辅助函数的组合结果 `0.5`。
- 测试总数 708 → 713（四目标全通过）。
- 覆盖率：全仓 6271/8100 = 77.42% → **6273/8100 = 77.44%**；
  仅库包 6245/6811 = 91.69% → **6247/6811 = 91.72%**。

## [0.1.143] - 2026-12-18

### Tests

- 新增 `optim/ctor_guard_wbtest.mbt`（5 项），补齐四个优化器与两个裁剪辅助函数此前只在
  合法取值上被调用过的全部边界拒绝：
  - `SGD`：`SGD learning rate must be positive`（`0.0` 与 `-0.1` 两个方向）、
    `SGD momentum must be in [0, 1)`（`1.0` 与 `-0.5`——上界是开区间，
    `0.999` 才是合法的）、`Nesterov momentum requires a non-zero momentum`；
    `set_learning_rate(0.0)` 取同一条文案，且拒绝后 `learning_rate()` 仍是原值。
  - `Adam` / `adamw`：`Adam learning rate must be positive`、
    `Adam betas must be in [0, 1)`（`beta1=1.0` 与 `beta2=1.5`）、
    `AdamW learning rate must be positive`（`adamw` 是函数入口，不是类型）。
  - `RMSprop` 五条：rate / `alpha must be in [0, 1)` / `epsilon must be positive` /
    `weight decay must not be negative` / `momentum must be in [0, 1)`。
  - `clip_grad_norm` 与 `clip_grad_value` 在非正上界下拒绝，且**不伪造梯度**：
    拒绝后 `grad is None` 原样保持。
  - `ReduceLROnPlateau`：`base` 非正、`factor=1.0`、`patience=-1` 三条。
- 测试总数 703 → 708（四目标全通过）。
- 覆盖率：全仓 6258/8100 = 77.26% → **6271/8100 = 77.42%**；
  仅库包 6232/6811 = 91.50% → **6245/6811 = 91.69%**。

## [0.1.142] - 2026-12-18

### Tests

- 新增 `nn/pool_module_wbtest.mbt`（3 项），补齐两个池化层此前零执行的 `Module` 表面：
  - `MaxPool2d` / `AvgPool2d` 的 `forward` 与 `apply` 逐元素一致，形状 `[1,1,4,4] -> [1,1,2,2]`，
    最大值 5/7/13/15、均值 2.5 的实际取值直接断言；
  - 两者 `parameters()` 返回**空**列表（无参数层不应带占位张量），`set_training(false)`
    不改变输出（无 running statistic）；
  - 四条构造守卫：`MaxPool2d kernel must be positive`、
    `MaxPool2d stride must be non-negative`、`AvgPool2d kernel must be positive`、
    `AvgPool2d stride must be non-negative`；
  - `name()` 把 `stride=0` 解析为「跟随 kernel」，因此 `MaxPool2d::new(3)` 与
    `MaxPool2d::new(3, stride=3)` 打印同一个名字。
- 测试总数 700 → 703（四目标全通过）。
- 覆盖率：全仓 6256/8100 = 77.23% → **6258/8100 = 77.26%**；
  仅库包 6230/6811 = 91.47% → **6232/6811 = 91.50%**。

### Docs

- 收窄「三 OS CI」的表述，使文档与 `push` 时的实际作业数一致：`test` / `test-release`
  是矩阵，`push` 上只跑 ubuntu + Windows × debug/release（加 quality / coverage / bench
  共 7 个作业），macOS 只在 PR 与手动触发时进矩阵。`docs/acceptance.md` 的条目 10 与
  README 的作业表同步改写，并补记 `v0.1.141` 的 7/7 成功与 `v0.1.140` 的 mbti 漂移失败样本。

## [0.1.141] - 2026-12-18

### Fixed

- 发布门禁补上 `pkg.generated.mbti` 的版本比对。`v0.1.140` 的 CI 在
  `Quality gates (fmt / check / mbti / release-ready)` 挂了：quality gate 跑 `moon info`
  后 `git diff --exit-code -- '*.mbti'` 报 `pkg.generated.mbti` 仍是
  `VERSION = "0.1.139"`。本地所有检查都过，是因为 `moon.info` 的产物从未进入提交复核
  清单——`check_release_ready.mjs` 现在直接读该文件的 `VERSION` 行并与 `moon.mod` 比对，
  不一致即报「请运行 moon info 后提交」，且把结果写进 `mbtiVersion` 字段供审计。
  该文件本轮已重新生成。

### Tests

- 新增 `tensor/seed_alias_wbtest.mbt`（4 项），把种子派生的可观测语义钉住：
  - `seed` 与 `seed + 100000000` 抽出**完全相同**的流（模 `1e8` 折叠），边界处
    `seed=0` 与 `seed=100000000` 同样相同；
  - 窗口内仍然分离：`seed=1` 与 `seed=2` 不同、`rand` 的 `seed=7` 与 `seed=8` 不同，
    同 seed 两次调用逐位相等；
  - 负 seed 不是熵源而是固定流：两次默认 `randn` / `rand` 调用相等，且与 `seed=0`
    的流不同；
  - `rand` 的 256 个样本全部落在 `[0, 1)`。
- 测试总数 696 → 700（四目标全通过）。
- 覆盖率：全仓 6255/8100 = 77.22% → **6256/8100 = 77.23%**；
  仅库包 6229/6811 = 91.45% → **6230/6811 = 91.47%**。

### Docs

- `docs/ci.md` 与门禁说明补记 mbti 一致性这一条（此前只写在 workflow 里，文档未列）。

## [0.1.140] - 2026-12-18

### Tests

- 新增 `nn/recurrent_guard_wbtest.mbt`（5 项），首次执行 `GRUCell` / `LSTMCell` /
  `GroupNorm` 的 `Module` 表面（此前只有固有 `apply` 被调用过，`forward` 从未运行）。
  - `Module::forward` 与 `apply(state=None)` 逐元素一致：GRU 只传输入、LSTM 丢弃 cell
    状态只返回 `h`，因此两条路径必须给出同一组数。
  - 两个构造守卫从任一方向都触发：`GRUCell sizes must be positive`（`(0,4)` 与 `(4,0)`）、
    `LSTMCell sizes must be positive`（`(0,4)` 与 `(4,-1)`）。
  - 状态形状：`GRUCell state must be [2, 5], got [2, 4]`；输入先于状态被检查
    （`GRUCell expects [B, 3], got [3]`）；LSTM 对 `h`、`c` 分别校验，
    `got [2, 1]` 与 `got [1, 5]` 各自报出。
  - `GroupNorm needs at least one group` 先于除法触发，另有
    `GroupNorm needs channels 6 divisible by groups 4`；`forward` 等于 `apply`，
    `parameters()` 顺序为 gamma 后 beta，`set_training(false)` 不改变输出（该层无 running
    statistic）。
- 测试总数 691 → 696（native / wasm / wasm-gc / js 四目标全通过）。
- 覆盖率：全仓 6243/8100 = 77.07% → **6255/8100 = 77.22%**；
  仅库包 6217/6811 = 91.28% → **6229/6811 = 91.45%**。

### Docs

- 更正 `docs/usage.md` 对 `seed = -1` 的描述：该值走的是 `Rand::chacha8()` 的**固定流**
  而非熵源，同一个 seed 永远得到同一组数，两次 `seed = -1` 调用彼此也相同；要更换初始化
  必须显式给不同非负 seed。
- 补充 seed 派生范围：`seed_bytes` 使用 `seed % 100000000`，故 `seed` 与
  `seed + 100000000` 产生同一条随机流；以 run 序号当 seed 时编号跨度不应越过 `1e8`。

## [0.1.139] - 2026-12-17

### Tests

- 新增 `train/accum_guard_wbtest.mbt`（4 项），把 `train_epoch_accum` /
  `train_epoch_mse_accum` / `fit_accum` 此前只有类型断言、没有文案断言的入口校验
  逐条钉住，并首次覆盖 `fit_accum` 的学习率调度分支。
  - 分类侧四条：`micro_batch must be positive, got 0`、
    `micro_batch 8 exceeds batch_size 4`、
    `train_epoch_accum expects [samples, ...] inputs`、
    `train_epoch_accum has 10 inputs and 9 labels`。
  - 回归侧四条独立文案：`train_epoch_mse_accum expects [samples, ...] inputs`、
    `train_epoch_mse_accum has 10 inputs and 5 target rows`（按**行**计数，不是元素），
    以及两条与分类侧同文的 slice 规则——两个孪生入口各自持有一份校验，任何一处
    复制粘贴走样只会在这里暴露。
  - `fit_accum epochs must be non-negative, got -1`；`epochs=0` 合法，且不改写传入的
    `history`（原曲线长度与首项损失逐字保持）。
  - `StepLR(base=0.4, step_size=1, gamma=0.5)` 驱动两个 epoch 后优化器停留
    在 `rate_at(1)=0.2`，说明调度按 epoch 序号逐轮生效。
- 测试总数 687 → 691（native / wasm / wasm-gc / js 四目标全通过）。
- 覆盖率：全仓 6233/8100 = 76.95% → **6243/8100 = 77.07%**；
  仅库包 6207/6811 = 91.13% → **6217/6811 = 91.28%**。

## [0.1.138]

### 测试

- 新增 `nn/init_policy_wbtest.mbt`（6 项）。初始化策略此前只验过一两处闭式值，
  `kaiming_normal`、`normal(mean, std)` 与「fan_in 为 0」的兜底分支从未执行。
  - `kaiming_normal()` 自带 ReLU 增益 √2，`fan_in=2` 时标准差是 **√2 而不是 1**；
    128 个样本的实测均值与标准差都落在其附近，且明显不等于 0（走到零点回退分支就会
    得到标准差恰 0、整层开不了工）。
  - `normal(mean=3.0, std=0.5)` 的实测均值与标准差各自守住，`normal_std` 如实返回 0.5，
    `uniform_bound` 返回 `None`。
  - `zeros` 全零且保留传入的 `requires_grad=false`，两种闭式都返回 `None`。
  - `fan_in=0` 时 `inv_sqrt` 返回 1（而非除零），抽到的值落在 `[-1, 1]`；正常 fan_in
    仍取倒数平方根。
  - xavier 的 `√(6/(fan_in+fan_out))`、`√(2/(fan_in+fan_out))` 与 kaiming 的增益线性
    缩放（`0.5·√(6/3)`）逐项比对。
  - 七种策略的 `describe()` 逐字比对，含 `kaiming_normal(gain=1.4142135623730951)`。

### 变更

- 测试 681 → 687（四个目标一致通过）；覆盖率 76.84% → **76.95%**（6233/8100），
  仅库包 91.00% → **91.13%**（6207/6811）。

## [0.1.137]

### 测试

- 新增 `tensor/index_wbtest.mbt`（6 项）。`at` / `set_at` / `flat_index` 此前**一行测试都
  没有**——所有既有断言都走整张量的辅助函数，单点读取的边界检查与写入时的 dtype 转换
  从未被执行。
  - `at` 按行主序寻址（`[1,2]` 是存储下标 5），`set_at` 落到同一个格子。
  - 索引个数不符报两个计数（`expected 2 indices, got 1` / `got 3`），写路径共用同一检查。
  - 每一维单独检查：越界与**负索引**都报出维号与尺寸
    （`index -1 out of range for dim 1 of size 3`），负值不会从末尾数起。
  - `set_at` 走 dtype 转换而非绕过它：f32 张量写入 `2^24+1` 存成 `2^24`，I32 张量写入
    `±2.7` 截断为 `±2`。
  - `transpose(0,1)` 得到的是**连续副本**：形状 `[3,2]`、`is_contiguous()` 为真，
    且通过视图写入不回流到源张量。
  - `set_name` / `requires_grad_` 返回同一个对象（构建器链），改名与置位均可观察到。

### 变更

- 测试 675 → 681（四个目标一致通过）；覆盖率 76.73% → **76.84%**（6224/8100），
  仅库包 90.87% → **91.00%**（6198/6811）。
- 覆盖率分母随本轮统计口径记录（测试文件同样计入总行数），文档中的分子/分母均为
  `check_coverage.mjs` 当次输出的原值。

## [0.1.136]

### 测试

- 新增 `ir/model_parse_wbtest.mbt`（3 项），覆盖 `model_from_json_string` 的信封解析。
  这些分支此前完全未执行：读到的坏文档一律只会变成「某个错误」，说不出缺的是 `format`、
  `graph` 还是 `weights`。
  - 截断的 json（`invalid model json:` 前缀）、非对象（`model document must be a json
    object`）、无 `format` / `format` 不是字符串、外来 `format`
    （`model format mtorch-model/0 is not mtorch-model/1`）。
  - 缺 `graph`（`model document has no graph`）与有图无 `weights` 数组
    （`model document has no weights array`）——后者按真实 bundle 去掉该键构造。
  - 权重条目不是对象、缺 `slot`、缺 `tensor` 三条各自的原文。

### 变更

- 测试 672 → 675（四个目标一致通过）；覆盖率 76.63% → **76.73%**（6215/8098），
  仅库包 90.75% → **90.87%**（6189/6809）。`ir/model.mbt` 余下 4 行位于
  「图文档里的 input 形状不是数组/非数字」处，`graph_from_json` 会先一步拒绝这类文档，
  该分支在正常调用路径上不可达，如实保留。

## [0.1.135]

### 测试

- 新增 `ir/model_guard_wbtest.mbt`（5 项），补齐 `Model::new` 的校验分支。`ir/model.mbt`
  的文档理由是「权重放错槽位会静默装载出一堆看似合理的垃圾」，但这些分支此前只被
  「替换 JSON 后捕获任意异常」间接碰过，文案、以及槽位越界/负槽位这类情形没有断言。
  - 槽位数与权重数不符（`model takes 1 weight slots but 2 weights`）、形状表条数与图输入数
    不符（`model graph has 2 inputs, got 1 shapes`）。
  - 槽位越界与**负槽位**都按原文报出（`weight slot -1 is not a graph input`），负值不会
    绕回最后一个输入。
  - 秩不符与维度不符分开报：`weight for slot 1 has rank 1, input shape is [2, 2]` /
    `weight for slot 1 has shape [3, 2], input shape is [2, 2]`。
  - `graph()` / `weights()` / `weight_count()` / `data_input_count()` 返回构造时的对象与
    计数。
  - 权重占槽位 1 时，`forward` 把数据填进升序的其余槽位：`[1,2,3,4] + w` 逐元素等于
    `[11,22,33,44]`，而不是 `w + w`。

### 变更

- 测试 667 → 672（四个目标一致通过）；覆盖率 76.54% → **76.63%**（6207/8098），
  仅库包 90.65% → **90.75%**（6181/6809）。

## [0.1.134]

### 修复

- `load_parameters` 校验到一半就写：它边校验边把张量拷进**活的**参数里，所以一个在
  第三个张量上形状不符的检查点，会先把前两个参数换成新文件里的值再抛错。模块随后持有
  两个文件的数字，调用方拿到异常也难以察觉这件事。`docs/usage.md` 第 8 节对 `train.load`
  承诺过「不会留下只覆盖了一半的模型」，`nn` 这一层此前并没有做到。
  - 改为两遍：先把全部张量反序列化并逐个比对形状，全部通过后才开始写；任一项不符都在
    第一次写入之前退出。

### 测试

- 新增 `nn/checkpoint_wbtest.mbt`（5 项）。此前 `nn/checkpoint.mbt` 的拒绝分支只断言了
  异常类型（`nn_wbtest.mbt` 里一处），文案与「校验先于写入」都没有断言。
  - 非 json 对象、缺 `format`、`format` 不是字符串、外来 `format` 各自的原文
    （含 `checkpoint format mtorch-model/1 is not mtorch-checkpoint/1`）。
  - 张量个数不符报出两个数：`checkpoint holds 2 tensors, module has 4`。
  - 形状不符按索引与两侧形状命名：`checkpoint tensor 2 is [5, 4], parameter is [4, 4]`
    （顺带钉住 `Linear` 的权重按 `[out, in]` 存放）。
  - **拒绝后模块逐位不变**：取拒绝前后的 `save_parameters` 快照逐字比对，这条正是上述
    缺陷的回归测试。
  - 合法检查点仍恢复全部张量，且重复装载幂等。

### 变更

- 测试 662 → 667（四个目标一致通过）；覆盖率 76.51% → **76.54%**（6200/8098），
  仅库包 90.62% → **90.65%**（6174/6809）。

## [0.1.133]

### 修复

- `Dropout` 的 mask 在**每次前向都完全相同**。`apply` 每次调用都新建
  `Rand::chacha8()`，而该构造器给出的是固定流：逐次前向抽到的 0/1 序列一模一样，于是
  dropout 从未真正随机过 —— 每一轮训练都在丢同一批单元，正则化退化成「永久屏蔽固定子集」，
  而且没有任何测试会失败（这个层此前一行测试都没有）。
  - 随机流改为由层持有（`Dropout` 增加 `rng` 字段，构造时建一次），每次前向推进。
  - 随机流不进检查点：续训时该层从自己的起点重新抽取，这一点写进 `docs/usage.md`。
  - 训练/推理语义不变：推理模式与 `p=0` 仍原样返回同一个张量，不消耗随机数。

### 测试

- 新增 `nn/dropout_wbtest.mbt`（6 项），`nn/dropout.mbt` 此前**无任何测试**。
  - 连续两次训练前向的 mask 不同（本条正是上述缺陷的回归测试：修复前 512 个位置全部相同）。
  - 推理模式与 `p=0` 都逐值等于输入，且不消耗随机流。
  - mask 只含 `0` 与 `1/(1-p)`（按 f32 舍入比对），2048 个单元上的存活率与期望值各在
    5% 内。
  - `p=-0.1` 与 `p=1.0` 被拒且文案为 `dropout probability must be in [0, 1)`；
    `0` 与 `0.999` 合法。
  - 反传：被丢位置梯度恰 0、存活位置恰 `1/(1-p)`，梯度总和在 256 附近（2 倍缩放抵消
    0.5 存活率）。
  - 名字带速率（`Dropout(p=0.25)`）、无参数、trait 的 `set_training(false)` 同样生效。

### 变更

- 测试 656 → 662（四个目标一致通过）；覆盖率 76.49% → **76.51%**（6196/8098），
  仅库包 90.59% → **90.62%**（6170/6809）。

## [0.1.132]

### 测试

- 新增 `optim/groups_message_wbtest.mbt`（6 项），把参数组学习率乘子的拒绝文案与
  **检查顺序**钉住。这些函数此前只断言异常类型，`grouped_lr_scale` 里「组大小为正、
  组乘子也为正」的第二处校验（`groups.mbt:67`）从未被执行过。
  - 长度不符同时报出两个数（`lr_scale has 1 entries for 2 parameters`）。
  - 非正乘子报出具体值；整数形式的 Double 打印成 `0`、`-1` 而非 `0.0`，这条本身
    也钉住，因为外部配置失效时使用者是照这段文字去查的。
  - 组大小为 0 或负数被拒；**组大小与组乘子同时非法时报组大小**——负数量的组根本
    不存在，乘子无意义。
  - 组乘子为 0 或负数被拒（此前完全未覆盖）。
  - 组覆盖数不足与超出都被计数拒绝（`cover 0/1/3 parameters, expected 2`），
    不做补齐。
  - 三参数按 `(2, 0.1) + (1, 1.0)` 分组后，乘子布局原样进入 SGD 的一步：前两个各走
    0.05、第三个走 0.5。

### 变更

- 测试 650 → 656（四个目标一致通过）；覆盖率 76.48% → **76.49%**（6194/8098），
  仅库包 90.57% → **90.59%**（6168/6809）。`optim/groups.mbt` 自此无未覆盖行。

## [0.1.131]

### 测试

- 新增 `optim/state_corrupt_wbtest.mbt`（9 项），把优化器检查点「被手工编辑或外来工具
  写坏」时的拒绝路径逐条钉住。此前 `optim/state.mbt` 的校验分支只覆盖了 round-trip
  的正向路径，坏输入的报错文案与触发顺序没有任何断言，一旦重排校验顺序或改写字样，
  使用者看到的是别的问题。
  - payload 不是 json object；缺 `format` 标签；`format` 是外来值。
  - 另一种优化器写的 state 被拒绝（`kind` 不符）。
  - 超参不符时**报出具体是哪一个**（`beta1=0.8 does not match this optimizer's 0.9`）。
  - buffer 与参数在三层深度上不符：`m` 不是数组的数组、条目数不符、单条长度不符。
  - `steps` 为负（只可能由编辑产生）被拒绝，而不是让偏差修正 `1 - beta^t` 除出负数。
  - `lr_scale` 四种不一致：不是数组、含非数字、长度不符、逐项数值不符。
  - `square_avg` 为负的值被拒绝，而不是交给开方得出 `NaN`。
  - `nesterov=true` 写下的 SGD state 被普通 SGD 拒绝。

### 变更

- 测试 641 → 650（四个目标一致通过）；覆盖率 76.32% → **76.48%**（6193/8098），
  仅库包 90.38% → **90.57%**（6167/6809）。

## [0.1.130]

### 修复

- 包根导出的 `VERSION` 常量**一直停在 `0.1.0`**，而 `moon.mod` 已经走到 `0.1.129`。
  消费者运行时读到的版本号与实际发布的模块不是同一份，且原来的测试
  `torch_wbtest.mbt` 里写的是 `assert_eq(version(), "0.1.0")` —— 测试与缺陷站在同一边，
  所以它从未失败过。
  - 常量改为与 `moon.mod` 一致。
  - 测试改为**相对断言**：`version() == VERSION`，且 `VERSION` 是三段版本串。绝对值的
    比对交给脚本（见下），避免每次发版都要改测试、也避免测试再次固化一个错误的值。
  - `scripts/check_release_ready.mjs` 新增一处检查：`torch.mbt` 的 `pub const VERSION`
    必须等于 `moon.mod` 的 `version`，否则 `ok=false` 并给出
    `torch.mbt VERSION=x 与 moon.mod y 不一致`。这条检查已用「常量 0.1.130 / 模块 0.1.129」
    的错配实测触发过一次，确认它在错的时候真的会拦。

### 测试

- `torch_wbtest.mbt` 3 条（原 1 条），测试 639 → 641。
  - `the tolerance table answers for unknown dtypes`：未知 dtype 回退到 `f32` 容差而不是返回
    空数组（调用方直接索引 `[0]` 会越界），并断言 `i32` 的容差恰为 0、`f16` 松于 `f32`。
  - `the operator groups are the eight families the README advertises`：把八个族名逐字拼成
    字符串比对，防止改名或漏族。

### 覆盖率

- 全仓 76.28%（6177/8098）→ **76.32%（6180/8098）**；仅库包 90.34%（6151/6809）→
  **90.38%（6154/6809）**。`torch.mbt` 从 6/9 提升到 9/9。

## [0.1.129]

### 文档

- `docs/usage.md` 第 2 节补「形状编辑」：`reshape` / `unsqueeze` / `squeeze` / `cat` 四个
  入口、各自的形状语义与拒绝条件，并写明 `reshape` 之后的 `backward()` 会原样回传梯度。
  这四个函数此前在 README 与使用文档里**一次都没出现**。
- `docs/usage.md` 新增第 8.5 节「损失函数」：`cross_entropy` / `nll_loss` / `mse_loss` 的
  输入约定、行内减最大值的稳定性、`nll_loss` 只吃对数概率且梯度只在目标类非零、三者都是
  取平均不是求和。`nll_loss` 此前同样没有文档。

### 测试

- 新建 `optim/schedule_guard_wbtest.mbt`，2 条，测试 637 → 639。三处从未被触达的构造函数
  校验（`StepLR` 的 `gamma`、`ExponentialLR` 的 `base` 与 `gamma`、`CosineAnnealingLR` 的
  `t_max`）现在逐条断言「错误类型 + 消息原文」；既有的检查只看「是否抛错」，读不出是哪条
  校验在拦。
- `a gamma of one is accepted and leaves the rate alone`：`gamma = 1` 是消息里声明为合法的
  上边界，断言 `StepLR` 与 `ExponentialLR` 都接受它且速率全程不变——防止将来把 `<=` 写成 `<`。

### 覆盖率

- 全仓 76.23%（6173/8098）→ **76.28%（6177/8098）**；仅库包 90.28%（6147/6809）→
  **90.34%（6151/6809）**。

## [0.1.128]

### 修复

- `tensor.cat` 只校验了秩，没有校验第 1 维之后各维是否一致，于是 `cat([[2, 2], [1, 3]])`
  会返回一个形状合法、内容错误的 `[3, 2]` 张量：第二行被静默丢弃，第一行装的是错的列。
  现在逐维比对，不一致时抛 `@core.ShapeMismatch("cat requires equal trailing dimensions")`。
  这条路径此前没有任何测试，因此也从未被发现。

### 测试

- 新建 `tensor/shape_ops_wbtest.mbt`，7 条，测试 630 → 637。`unsqueeze`、`squeeze`、`cat`
  三个形状编辑函数此前一条测试都没有。
  - `unsqueeze inserts a unit axis wherever it is asked`：秩 2 上分别插到首、中、尾，得
    `[1, 2, 3]` / `[2, 1, 3]` / `[2, 3, 1]`，并逐个元素回读确认缓冲区顺序未被重排（三者是同一
    缓冲区的视图）。
  - `unsqueeze rejects an axis past the new rank`：`unsqueeze(3)` → `unsqueeze dimension out of
    range`。
  - `squeeze drops every unit axis and keeps the rest`：`[1, 3, 1]` → `[3]`；无单位维的
    `[2, 3]` 原样返回，而不是被折成标量。
  - `cat joins along the first axis in argument order`：`[2, 2]` 与 `[1, 2]` 拼成 `[3, 2]`，
    抽查跨边界的三处元素确认顺序。
  - 三条拒绝测试：空列表 → `cat expects at least one tensor`；秩不同 → `cat requires equal
    ranks`；尾维不同 → `cat requires equal trailing dimensions`（即上面的修复）。

### 文档

- `docs/ci.md` 新增「覆盖率报告报 `conflicting trace metadata`」小节：本地改文件行数后重跑
  覆盖率，`moon coverage clean` 不足以清干净 `_build` 里的旧 trace，必须先 `moon clean`；
  CI 全新检出不受影响。

### 覆盖率

- 全仓 75.84%（6139/8095）→ **76.23%（6173/8098）**；仅库包 89.82%（6113/6806）→
  **90.28%（6147/6809）**。分母 +3 行来自 `cat` 的新增校验。

## [0.1.127]

### 测试

- 新建 `tensor/reshape_wbtest.mbt`，7 条，测试 623 → 630。`reshape` 的 `-1` 推断有四条失败
  路径，此前全部未覆盖：推断只经训练循环需要的那条 happy path 走过。
  - `reshape infers the missing dimension from the element count`：`[2, 3]` 的 6 个元素分别
    按 `[-1, 2]` → `[3, 2]`、`[2, -1]` → `[2, 3]` 推断，并抽查首尾元素确认缓冲区的排布没被
    重排。
  - 四条拒绝测试断言「错误类型 + 消息原文」：两个 `-1` → `only one dimension can be
    inferred`；`[-1, 4]` → `cannot infer shape [-1, 4]`；`[0, -1]` → `cannot infer shape
    [0, -1]`（零维要先于取余判断，否则是除零而不是拒绝）；`[4]` → `cannot reshape [2, 3]
    into [4]`。
  - `flatten rejects a start axis past the last one`：秩 2 上 `flatten_from(2)` → `flatten
    start out of range`。
  - `a reshape passes the gradient straight through`：`x` 为 `requires_grad`，`reshape` 后
    直接 `backward()`，`x` 的梯度是六个 `1.0`。若视图退化成拷贝，梯度会静默停在 `reshape`，
    下游模型看起来「训练不动」却不报错。

### 覆盖率

- 全仓 75.79%（6135/8095）→ **75.84%（6139/8095）**；仅库包 89.76%（6109/6806）→
  **89.82%（6113/6806）**。`tensor/view.mbt` 的四个推断失败分支与 `flatten_from` 越界分支
  纳入覆盖。

## [0.1.126]

### 测试

- 新建 `ops/loss_wbtest.mbt`，10 条，测试 613 → 623。`nll_loss` 此前**一条测试都没有**：它是
  公开 API、被分类头与 transformer 头直接调用，前向与梯度都无人看守；`cross_entropy` 的三个
  拒绝分支同样未被覆盖。
  - `nll loss averages the negative log probability of the target`：夹具取 `-ln 2` 与 `-ln 0.75`
    两行，答案 `0.4904146265...` 可手算；断言的是闭式值而不是同一个函数再跑一遍。
  - `nll loss puts minus one over batch on the target and zero elsewhere`：反传后梯度在目标类
    为 `-1/n`、其余位置**恰为 0**；稠密梯度会立刻暴露 one-hot 被漏掉。
  - `cross entropy survives logits large enough to overflow the naive form`：`[1000, 0]` 一行、
    目标第 0 类，闭式损失为 0；朴素写法 `exp(1000)` 会溢出成 `Inf`/`NaN`，这里断言具体值与
    梯度都为 0（softmax 已精确为 `[1, 0]`）。
  - `cross entropy matches the log-sum-exp form on ordinary logits`：`[1, 2, 3]` → 损失
    `0.4076059644443805`。
  - `cross entropy gradient is the softmax minus the one-hot, over batch`：三个分量分别对
    `0.09003057317` / `0.24472847105` / `-0.33475908259`。
  - 六条拒绝测试断言「错误类型 + 消息原文」：`nll_loss expects [N, C] log-probabilities`、
    `target class 2 outside [0, 2)`、`cross_entropy expects [N, C] logits`、
    `cross_entropy expects one target per sample`、`target class 5 outside [0, 3)`。

### 覆盖率

- 全仓 75.58%（6118/8095）→ **75.79%（6135/8095）**；仅库包 89.51%（6092/6806）→
  **89.76%（6109/6806）**。`ops/loss.mbt` 的未覆盖行从 13 行降到 3 行。

## [0.1.125]

### 测试

- `nn/activation_wbtest.mbt` 补 5 条，测试 608 → 613。此前 `ReLU`、`Sigmoid`、`Tanh`、
  `SoftmaxLayer`、`Flatten` 五个包装层在 nn 包里一条测试都没有：核只经 `@ops` 被测过，没人
  检查包装层是否把张量原样交出去。
  - `relu, sigmoid and tanh hand the tensor over untouched`：三个包装层的 forward 与
    `@ops.relu` / `@ops.sigmoid` / `@ops.tanh` **逐位相等**（不是同量级），并要求 `name()` 精确
    与 `parameters()` 为空。经 `Double` 中转的实现能过容差比较，却会破坏 f32 存储契约。
  - `the softmax layer reduces along the dimension it was built with`：用 `[2, 3]` 矩形输入，
    `dim=1` 逐行和为 1、`dim=0` 逐列和为 1；`dim=-1`（默认）与 `dim=1` 逐位相等。方阵输入下
    `dim` 根本没传到核里也会「和为 1」，所以必须用矩形。
  - `the softmax layer name carries the dimension`：`Softmax(dim=-1)` / `Softmax(dim=0)`。
  - `flatten starts folding where it is told`：`[2, 3, 4, 5]` 默认折成 `2x60`、`start_dim=2`
    折成 `2x3x20`，`name()` 为 `Flatten`、零参数。
  - `a sigmoid stack differentiates through the wrapper`：`Linear → sigmoid → Linear` 经
    `mse_loss` 反传后两层权重的梯度摘要都非零，证明包装层在自动微分路径上而非旁边。

### 覆盖率

- 全仓 75.39%（6103/8095）→ **75.58%（6118/8095）**；仅库包 89.29%（6077/6806）→
  **89.51%（6092/6806）**。`nn/activation.mbt` 的 `Sigmoid::new`、`Tanh::new`、
  `SoftmaxLayer::new` 三个构造器由此纳入覆盖。

## [0.1.124]

### 变更

- `docs/usage.md` 第 12 节的「累积形态一览」表补上出处：新增一列「断言的测试」，每行写明
  断言这行相等性的测试文件与测试名（`accum_wbtest.mbt`、`fit_early_accum_wbtest.mbt`、
  `fit_plateau_accum_wbtest.mbt`、`accum_validated_wbtest.mbt`、`sweep_accum_wbtest.mbt`）。
  此前读者只能看到结论，找不到哪条测试在守它；现在可以直接按名字检索或整包复跑。
- 表后新增一段边界说明：该表只覆盖「逐样本作用」的层；训练模式归一化层是规则的**例外**而非
  反例，出处是 `accum_wbtest.mbt` 的两条（`batch norm makes slicing inexact, and the test
  says so` / `frozen batch norm makes slicing exact again`），裁剪的出处是
  `clip_accum_wbtest.mbt` 的两条。

### 说明

- 表原本已是 8 行（`train_epoch_mse` / `fit_regression` 两行在 0.1.116 已补），本轮没有增行，
  只补出处与边界说明。测试数与覆盖率不变：608 条；全仓 75.39%（6103/8095）、仅库包
  89.29%（6077/6806）。

## [0.1.123]

### 变更

- `examples/accum_norm_reg.mbt` 的 `probe_regression_norm_accumulation` 扩成两种视图：
  除 `BatchNorm1d` 走 `[N, C, L]` 外，同一批数值再按 `[N, C, 1, L]` 走 `BatchNorm2d`，
  两边同一个 `Flatten -> Linear`、同一个种子。`RegressionNormRun` 新增四个只读访问器
  （`image_live_gap` / `image_live_loss_gap` / `image_frozen_gap` / `image_frozen_loss_gap`）。
  - 四个数**与 1-D 路径逐位相同**：活跃参数差 1.098605990409851e-2、活跃 MSE 差
    2.814343571662903e-2、冻结参数差 0、冻结 MSE 差 3.725290298461914e-9。
  - 至此「归一化 × 切片」矩阵闭合：分类 2-D（4.86e-3 / 5.77e-2）、分类 1-D（同值）、
    回归 1-D（1.10e-2 / 2.81e-2）、回归 2-D（同值）。两种损失、两种视图，结论只有一条。

### 新增

- `examples/accum_norm_reg_wbtest.mbt` 增一条
  `the regression view does not matter: 1-D and 2-D agree bit for bit`：四个跨视图配对
  **完全相等**，且共享值 `>1e-3`，避免「两个零相等」式假通过。

### 说明

- 测试 607 → **608**；覆盖率：全仓 75.39%（6103/8095）、仅库包 89.29%（6077/6806）。
  门限不变（60 / 80）。

## [0.1.122]

### 新增

- `examples/accum_norm_reg.mbt`：`RegressionNormRun` 与
  `probe_regression_norm_accumulation`。把切片实验从分类任务扩到回归任务：
  `BatchNorm1d -> Flatten -> Linear(C*L -> 1)`，目标是一列实数，损失是 MSE，
  不再是交叉熵。
  - 统计量活跃时：整批一步与两片一步的参数差 **1.10e-2**、MSE 差 **2.81e-2**。
    比分类实验（4.86e-3 / 5.77e-2）的参数差更大、损失差更小，因为平方误差对同
    一参数误差的加权与对数似然不同——**但结论方向一致**。
  - 冻结统计后：参数差 **0**、MSE 差 **3.7e-9**（f32 存储尾位），与「普通回归累积」
    测试所用的 1e-8 界同源。
  - 活跃与冻结的 MSE 差之比 ≈ **7.5e6**，测试就此断言 `>1e5`。

### 变更

- `examples/accum_norm_reg_wbtest.mbt`（3 条）：活跃差距 `>1e-3`、冻结参数差 `==0`、
  冻结 MSE 差 `<1e-8`、活跃/冻结比 `>1e5`、两次调用逐位重复。
- `docs/usage.md` 与 `README.mbt.md` 补上回归侧实测数字，说明「冻结统计」这条建议
  不依赖损失函数是交叉熵还是 MSE。

### 说明

- 测试 604 → **607**；覆盖率：全仓 75.34%（6086/8078）、仅库包 89.26%（6060/6789）。
  门限不变（60 / 80）。

## [0.1.121]

### 新增

- `examples/accum_norm1d.mbt`：`SequenceNormRun` 与 `probe_sequence_norm_accumulation`。
  把同一批 `[8, 3, 4]` 数值分别喂给 `BatchNorm1d`（`[N, C, L]`）与 `BatchNorm2d`
  （`[N, C, 1, L]`，同一批数值的另一种视图），两边配同一个 `Flatten -> Linear` 头、
  同一初始化种子，各跑一次「整批一步」与「两片一步」，量参数差与损失差。
  - 统计量活跃时：两层参数差**都是 4.86e-3**、损失差**都是 5.77e-2**，且**逐位相同**。
    这正是「委托实现」的可检验含义——若 1-D 层真的另算了一套统计，两个数不可能一位不差。
  - 冻结统计后：两层**都是 0**。
  - 1-D 冻结与活跃的差距跨三个数量级，与 2-D 的实验结论一致。

### 变更

- `examples/accum_norm1d_wbtest.mbt`（3 条）：断言两层差距**完全相等**（不是同量级）、
  活跃差距 `>1e-4`（避免「两个零相等」这种假通过）、冻结差距 `== 0`、两次调用逐位重复。
- `docs/usage.md` 的累积一节把「含归一化层的模型先冻结统计」这条建议从图像侧扩展到序列侧，
  并附上实测数字；`README.mbt.md` 的 `examples` 行同步。

### 说明

- 测试 601 → **604**；覆盖率：全仓 75.20%（6040/8032）、仅库包 89.19%（6014/6743）。
  轮次门限不变（60 / 80）。

## [0.1.120]

### 新增

- `nn.BatchNorm1d`：接受 `[N, C]` 与 `[N, C, L]` 两种输入，内部把它们按
  `[N, C, 1, L]`（秩 2 时 `L = 1`）交给 `BatchNorm2d`，再把输出形状还原。因此
  统计量、running 状态、反向路径都只有一份实现，本层只增加形状往返。
  - 归一化范围是每通道的 `N × L` 个值，与 PyTorch 的 `BatchNorm1d` 一致；秩 2
    输入即「只看 batch 轴」的特例。
  - 与直接调用 `BatchNorm2d`（喂 `[N, C, 1, L]`）逐元素相等，实测差 <1e-7。
  - 拒绝两种形状错误，消息分别是
    `BatchNorm1d expects [N, C] or [N, C, L], got [3]` 与
    `BatchNorm1d expects C=3, got [2, 4]`。
  - `affine()`（gamma/beta）、`running_stats()`（running mean/var）、
    `num_features()`、`train(flag)`、`is_training()` 均可从外部检查；`Module`
    实现暴露 `forward`/`parameters`（2 个）/`set_training`/`name`，running 统计
    不进参数表。
- `nn/batchnorm1d_wbtest.mbt`：7 条测试。除形状与接口外，另有一份独立的慢速
  参考实现（按通道双趟求均值方差）逐元素比对；首批后 running 统计等于
  `momentum × batch`（均值）与 `(1-momentum) + momentum × batch_var`（方差）；
  eval 模式读 running 统计且不回写。

### 说明

- 测试 594 → **601**；覆盖率：全仓 74.98%（5976/7970）、仅库包 89.06%
  （5950/6681，新增 24 行实现代码全部覆盖）。门限仍是 60 / 80。
- `docs/usage.md` 的训练/推理切换一节补上 `BatchNorm1d` 的等价性说明；
  `docs/acceptance.md` 第 4 项的模块清单同步。

## [0.1.119]

### 变更

- 新增 48 条拒绝性与边界测试，把库包覆盖率从 86.93% 推到 **89.05%**（5928/6657），
  全仓 74.93%（5954/7946），测试总数 546 → **594**。全部断言落在具体的错误类型与
  消息文本上，而不是只断言「抛了异常」：
  - `core/dtype_wbtest.mbt`（6 条）：六种 dtype 的存储宽度与合计 21 字节、
    `is_float` 的三真三假、名字往返、`cast_value` 的 f32 单精度回环、f16 十一有效位
    与 bf16 八有效位的进位/退位、整数向零截断、bool 归一到 0/1。`core/dtype.mbt`
    至此 45/45。
  - `core/shape_wbtest.mbt`（8 条）：`numel` 的负维拒绝与消息、`contiguous_strides`
    的空形状与零维、`broadcast_shape` 的右对齐规则与 `cannot broadcast shapes A and B`
    消息、`unravel_index` 的三维行走、`reduce_grad_to_shape` 的等形状拷贝（并验证是
    拷贝而非同一缓冲区）与三条归约轴。`core/shape.mbt` 至此 62/63。
  - `core/device_wbtest.mbt`（4 条）：`to_str` 带序号、`is_host` 只对 CPU/WASM 为真、
    三种 `Layout` 名字、六个错误变体各自前缀且互不相同。`core/device.mbt` 至此 23/23。
  - `nn/conv_wbtest.mbt`（3 条）：无偏置卷积只有一个参数、`Conv2d(k=, s=, p=)` 的
    几何字符串、训练标志在无状态层上是惰性的（前后输出 allclose）。`nn/conv.mbt`
    至此 17/17。
  - `nn/linear_wbtest.mbt`（3 条）：无偏置线性层、末维不匹配的
    `Linear expects last dim 3, got [4, 5]`、前导维保持。
  - `nn/pool_wbtest.mbt`（4 条）：`MaxPool2d`/`AvgPool2d` 的正核与非负步长拒绝、
    零参数、`stride=0` 在名字里解析为核大小、4×4 → 2×2 与
    「最大池化的总和不少于平均池化」这条排序事实。
  - `tensor/format_wbtest.mbt`（10 条）：`describe` 的 `requires_grad` 尾缀、
    `to_string` 的十六值截断与整数值无小数点、序列化往返、非数字 checksum 重算、
    checksum 不符、缺字段（`dtype`/`checksum`）、非对象输入、五个字段各自的类型错误、
    shape/data 的非数字条目、未知 dtype/device。
  - `optim/stepper_wbtest.mbt`（4 条）：`Optimizer` trait 的 rate 读写对 SGD/Adam/
    RMSprop 三者一致、经 trait 走一步真的移动参数（1.0 → 0.9 → 0.85）、无梯度时
    步进是空操作。
  - `nn/embedding_wbtest.mbt`（5 条）：零尺寸拒绝、`load_table` 按值拷贝且拒绝形状
    不符（`Embedding table must be [4, 3], got [2, 3]`）、空索引拒绝、
    `Embedding(5, 2)` 几何与单参数。

### 说明

- 覆盖率门槛不变（`--min=60` / `--min-lib=80`）。本版只是把「被测代码自己」的成绩
  从 86.93% 抬到 89.05%，没有放宽任何门限。
- 仍然是 native 口径；`cmd/` 那 1289 行照旧不参与，理由见 `docs/acceptance.md`。

## [0.1.118]

### 变更

- `scripts/check_coverage.mjs` 改为双口径门槛（schema `coverage-gate@2`）：全仓 `--min=60`
  与仅库包 `--min-lib=80`，一次运行同时输出两个数与剔除部分，任一不达标即退出码 1。
  库包口径由全仓总数减去 `cmd/` 合计得出，两者之和恒等于全仓。
- `.github/workflows/ci.yml` 的覆盖率步骤改为
  `--min=60 --min-lib=80`；`docs/ci.md`、`docs/acceptance.md`、`README.mbt.md` 同步。

### 修复

- 覆盖率长期被 `cmd/` 拉低却无人说清：`cmd/bench`（296 行）、`cmd/main`（860 行）、
  `cmd/memcheck`（93 行）合计 1289 行恒为 0。实测 `moon run --enable-coverage cmd/main`
  在 8.2 s 内跑完却不产出覆盖率数据（`moon coverage report` 报
  `no coverage runtime data`），因此这不是「忘了跑」，而是该模式不采集。
  现在把两个分母并列公开：全仓 5813/7946 = 73.16%，仅库包 5787/6657 = **86.93%**。
- 顺手修掉脚本头部注释里 2026-12-14 的过期基线（`1710/2760 = 61.96%`）。

### 说明

- 覆盖率数字本身未变，变的是它被怎么记账；测试数保持 546。

## [0.1.117]

### 新增

- `train/clip_accum_wbtest.mbt`：把「裁剪是整批的一个决定」变成可判定的事实。
  - `the clip is applied once to the whole batch`：先用不带裁剪的一步读出真实范数
    （0.462），取十分之一作阈值（0.046），再对比三条路径。整批裁剪与切片裁剪的参数差
    **<1e-9**；而「每片裁一次」的参考实现相差 **4.4e-4**——同一个阈值被花掉两次，方向被后一片
    主导，是另一个算法。
  - `the reported norm is the batch norm, not a slice norm`：`grad_norm` 在累积完成后测一次，
    整批与切片报同一个数（差 <1e-9），且不设阈值时也照报。
- `train/accum.mbt` 模块文档新增一段：裁剪与归一化层相反，站在「整批」一侧；给出 4.4e-4 与
  1e-9 这组对照数字。`docs/usage.md` 累积小节同步。

### 说明

- 覆盖率不随本条变化（5813/7946）：新增的是测试文件，不计入覆盖统计。测试数 544 -> 546。

## [0.1.116]

### 新增

- `train/sweep_accum.mbt`：`sweep_rate_accum`，学习率搜索 + 切片训练。每个候选仍是
  `fit_validated_accum` 的一次完整试跑，试跑前把 `anchor` 的初值写回，所以行与行之间只有
  学习率不同；返回同一个 `RateSweep`，调用点只多一个 `micro_batch~`。
- 一条更强的断言：`the winner survives narrower slices`。因为切片一步与整批一步落在同一组
  参数上，候选的*排名*不该依赖切片宽度——5 片与 2 片必须选出同一个胜者，且每个候选的验证
  损失差 <1e-5（不只是名次一致）。另两条测试覆盖「`micro_batch == batch_size` 时与
  `sweep_rate` 逐行全等」与「空候选列表被拒」。

### 文档

- `docs/usage.md` 新增「累积形态一览」表：8 行把整批驱动、切片形态、报告类型与相等性断言
  并排列出，申报与评审可以直接按行核对，不必在各节里找。同时修掉该节一处断句与错位
  括号的排版问题。

测试 541 -> 544，覆盖率 73.16%（5813/7946）。

## [0.1.115]

### 新增

- `train/fit_early_accum.mbt`：`fit_early_accum`，早停 + 切片训练。判停读训练损失、快照在
  轮间隙取，都发生在轮粒度上，所以切片只改变「一轮怎么算」，不改变停止器看到的东西。
  返回同一个 `EarlyFitReport`，调用点只多一个 `micro_batch~`。
- 三条测试：`early stopping fires at the same epoch however the batch was cut`
  逐项对比整批与切片的停轮、是否停、最优轮、最优损失、是否回滚、整条曲线，并断言参数差为 0；
  `a sliced run still stops itself` 用 1e-8 的速率把「不再改进」做成确定事件，断言确实提前
  停下（`epochs_run < 30`）且快照被写回；`restore_best can be turned off under slicing`
  断言 `restore_best=false` 时不做回滚——标志在切片驱动里也要名副其实。

### 说明

- 至此每个驱动都有累积形态：`train_epoch_accum`、`fit_accum`、`fit_early_accum`、
  `fit_plateau_accum`、`fit_validated_accum`、`train_epoch_mse_accum`、`fit_regression_accum`。

测试 538 -> 541，覆盖率 73.06%（5791/7926）。

## [0.1.114]

### 新增

- `train/fit_plateau_accum.mbt`：`fit_plateau_accum`，把「损失停涨即降学习率」与切片训练
  合到一处。调度读的是轮损失，而轮损失本来就是逻辑批上的加权均值，因此切片方式不进入
  决策——`micro_batch == batch_size` 时，逐轮速率、降速次数、最优损失、整条曲线与
  `fit_plateau` 完全相等（测试逐项断言，参数差为 0）。返回同一个 `PlateauFitReport`，
  调用点只多一个 `micro_batch~`。
- 两条配套测试：`slices do not turn one learning rate into several` 用 1e-8 的速率把
  平台期做成确定事件，断言 `rates()` 等于轮数（一轮一条速率，不是一片一条）、速率单调不增、
  且确实发生降速；`fit_plateau_accum refuses an impossible slice` 断言超批与零片都被拒，
  而不是悄悄退化。

### 说明

- 学习率调度保持轮粒度，这是刻意的：切片是内存细节，不改变正在优化的目标。如果调度对切片
  作出反应，得到的是另一个算法。

测试 535 -> 538，覆盖率 73.01%（5763/7893）。

## [0.1.113]

### 新增

- `examples/accum_norm.mbt`：把 0.1.112 的条件变成可执行的数字。同一个
  `BatchNorm2d -> Flatten -> Linear` 栈、同一批 8 张 3x4x4 图像，整批一步对比两片一步，
  在统计量活跃与冻结两种状态下各量一次。
  - 活跃：参数差 **6.80e-4**、损失差 **2.13e-3**——切片确实走到了另一组参数上。
  - 冻结（`set_training(false)`）：参数差 **0**（逐位相同）、损失差 **3.0e-8**。
  实现为 `probe_norm_accumulation()` 与 `NormAccumRun`（`training_gap` / `training_loss_gap` /
  `frozen_gap` / `frozen_loss_gap`）。
- `cmd/main` 新演示 `slicing past a normalising layer`，把四个数按「参数差 / 损失差 x 两种状态」
  印出来，让文档里的判定可以被一条命令复现。

### 复核

- 新增两条测试：`a normalising layer prices slicing` 断言活跃态差 **> 1e-4**、冻结态差
  **< 1e-6**；`the norm probe repeats` 断言两次调用的数字逐位相同——报告里的数字要能被
  文档引用，就不能每次不一样。

测试 533 -> 535，覆盖率 72.95%（5741/7870）。

## [0.1.112]

### 新增

- 梯度累积的适用条件写进代码与文档，并由两条测试从两个方向钉住。`train/accum.mbt`
  的模块文档新增一段：等价性成立的前提是层逐样本作用，`BatchNorm2d` 在训练模式下对
  收到的这一批求均值方差，因此切片改变了它归一化的对象。
- `batch norm makes slicing inexact, and the test says so`：四张 3x4x4 图像、
  `BatchNorm2d -> Flatten -> Linear`，整批 4 与两片 2 各走一步，参数差断言 **> 1e-4**。
  断言失败而不是断言成功，是这条测试的全部价值——它把「悄悄不等价」变成一条会被 CI
  抓住的事实。
- `frozen batch norm makes slicing exact again`：同一模型 `set_training(false)`
  （运行统计冻结，即推理形态）后，两条路径的损失与参数重新对齐到 **1e-6**。

### 修复

- `CHANGELOG.md` 的「版本与兼容性 / IR 词汇表」仍写着 wasm 后端声明 32 个、排除 8 个，
  与 0.1.110 起的 33 / 7 不符，已改正。

测试 531 -> 533（四个目标各 533 通过），覆盖率 72.87%（5696/7817）。

## [0.1.111]

### 新增

- `cmd/bench` 加两项度量：`MLP 784-128-10 epoch, batch 64` 与同批分 4 片（`train_epoch_accum`）。
  前者是整批一步，后者是四次前向累积后一步，两者相除就是切片的价格。
- `scripts/check_bench.mjs` 的 `REQUIRED` 加 `epoch, batch 64`，指标消失即门禁失败；
  基准度量数 29 → 31。

### 实测

- wasm（默认目标）15.96 / 24.98 ms，native 13.37 / 19.94 ms：切片贵 1.57×（wasm）/ 1.49×（native），
  不是 4×——多出来的是三次额外前向与逐片损失，优化器步数不变。

### 文档

- `docs/benchmarks.md` 补两行工作量说明与两行实测，并说明倍数的来由。
- `docs/acceptance.md` 修正两处过期数字：覆盖率行从 `1710/2760 = 61.96%` 改为实测
  `5690/7801 = 72.94%`，基准度量数 29 → 31，发布一致性行改用当前版本标签。

531 测试，覆盖率 72.94%（5690/7801）。

## [0.1.110]

### 变更

- `WasmBackend` 子集 32 → 33：`layer_norm` 进声明，`unsupported_reason` 里只剩 `batch_norm` 一条
  归一化理由。判据与 `softmax` 当初进集合时相同——逐行的均值、方差、rsqrt 与 affine 都在已声明的
  原语里，缺的是组合而不是 kernel；`batch_norm` 仍排除，因为它跨批归一化并携带运行统计。

### 测试

- `ir_wasm_subset_wbtest.mbt` 计数改为 33 / 7，`layer_norm` 加入「被声明」清单；新增
  `layer_norm → softmax` 图在 wasm-only 下切成 **1 段、0 次搬运**，且与 `cpu-ref` 输出逐位相同。

531 测试，覆盖率 72.87%（5690/7801）。

## [0.1.109]

### 新增

- `train.fit_validated_accum`：留出验证集判停 + 切片训练。报告沿用 `ValidatedFitReport`，
  因此 `fit_validated` 的调用点只需加一个 `micro_batch~` 就能换成切片版，打印、CSV、最优轮语义都不变。

### 测试

- `train_accum_validated_wbtest.mbt` 三条：`micro_batch == batch_size` 时与 `fit_validated`
  的轮数、是否早停、最优轮、`restored`、两侧准确率、逐轮 train/val 损失全部一致；
  真切片（15 行拆 4）下仍能按验证损失停下、回滚最优并导出 `epochs_run + 1` 行 CSV；
  零片与超批切片在训练前即被拒。
- 演示 `hold out, then slice`：40 轮未早停（best 36）、val loss 0.13064426183700562、
  训练准确率 0.9333、验证准确率 1、CSV 41 行。

530 测试，覆盖率 72.87%（5690/7801）。

## [0.1.108]

### 新增

- `train.train_epoch_mse_accum` / `train.fit_regression_accum` / `RegressionAccumEpoch`：
  回归路径的梯度累积。均方误差本身也是「按元素平均」，所以同一套 `切片行数/逻辑批行数`
  缩放就能把累积梯度还原成整批的梯度；`to_regression_epoch()` 供现有报告路径复用。

### 测试

- `train_accum_wbtest.mbt` 再加三条：两进两出的线性目标上，10 行拆 4+4+2 与整批一步的
  参数差与 mse 差都在 1e-6 内、`slices` 为 3；`micro_batch == batch_size` 时 mse 与参数逐位相同；
  `fit_regression_accum` 五轮曲线与 `fit_regression` 逐轮一致且仍在下降。
- 演示 `a regression step in slices`：整批 mse 0.5855973362922668、切片 0.585597338527441，
  参数差 0；再 40 轮 0.5181377929635346 → 0.000859296429916867、r2 0.9978128660119331。

527 测试，覆盖率 73.1%（5639/7714）。

## [0.1.107]

### 新增

- `examples.train_accumulated_mlp` / `AccumRun`：把累积放到真正需要它的形状上——16 维输入、
  32 行逻辑批拆成 4 次前向、12 轮训练。报告三件事：整批与切片的一步损失、两者的最大参数差、
  以及 eval 模式下的准确率；只有同时「落到同一处」和「真的学到」才算过。

### 测试

- `examples_accum_wbtest.mbt` 两条：64 行 / 12 轮下参数差 <1e-6 且 loss 下降、准确率 ≥0.75；
  `micro_batch == batch_size` 时损失与参数**逐位**相同。
- 演示 `an effective batch, assembled`：整批 loss 1.3993112246195476、切片 1.399311234553655，
  参数差 0，12 轮 1.3575835227966309 → 0.5865113337834676，准确率 1。

524 测试，覆盖率 73.4%（5592/7621）。

## [0.1.106]

### 新增

- `train.train_epoch_accum` / `train.fit_accum`：梯度累积。逻辑批按 `micro_batch` 切片前向，
  每片损失先乘 `片行数 / 逻辑批行数` 再反传，因此累积梯度等于整批一次前向的梯度，
  尾部短切片不会因「均值的均值」被高估权重；每个逻辑批只走一步优化器，`clip_norm~`
  作用在累积后的梯度上（不是每片一次）。
- `AccumEpochReport`：`loss`/`accuracy`/`batches`(步数)/`slices`(实际前向次数)/`samples`/
  `epoch`/`grad_norm`，`to_epoch_report()` 可直接喂给现有报告路径。

### 测试

- `train_accum_wbtest.mbt` 五条：10 行拆 4+4+2 与一次前向落在同一组参数上（损失差 <1e-6，
  参数差实测 0）、`micro_batch == batch_size` 与 `train_epoch` 逐位相同、`fit_accum` 五轮曲线与
  `fit` 逐轮一致且能续写到第 7 行、`clip_norm` 只按逻辑批生效一次、零片与超批切片与 rank-1
  输入都被拒。
- 演示 `one batch, several forward passes`：同一批十行，一次前向 loss 0.7034916877746582 / 三步
  切片 loss 0.7034916996955871，步数同为 1，最大参数差 0。

522 测试，覆盖率 73.3%（5545/7561）。

## [0.1.105]

### 测试

- 新增 `train/regress_parity_wbtest.mbt` 两条，把回归路径钉在具体数字上：
  - **同种子两次运行逐位相同**：五个 epoch 的损失数组两两相等，且每轮都在下降。驱动不读时钟、
    不用全局 RNG、不依赖哈希表的遍历顺序，因此这条断言成立。
  - **五个损失值落在记录值上**（`1.1265908479690552` / `0.9943812489509583` / `0.8974871635437012` /
    `0.8237684965133667` / `0.7654313445091248`，容差 `1e-6`），收尾 `evaluate_regression` 的
    `mse = 0.7174630918653166` 且 `r2 < 0`（五轮还不算拟合，仍不如均值）。
- 这两条在 `moon test --target all` 下同时跑在 native / wasm / wasm-gc / js 上，所以「记录值」本身就是
  跨后端一致性检查：哪个后端改了求和顺序或舍入，数字就会移动，这里先失败。

## [0.1.104]

### 文档

- `docs/usage.md` 补到 12 节：新增「训练驱动（分类与回归）」，把 `fit`/`fit_early`/`fit_validated`/
  `fit_plateau`/`sweep_rate`/`evaluate` 与 `fit_regression`/`fit_regression_validated`/
  `evaluate_regression`/`train_epoch_mse` 两组按「何时用／返回什么」列成表，附最小代码与三条数字约定
  （`r2` 不裁剪、回归 CSV 无准确率列、`fit_*` 都吃 `schedule?` 与 `clip_norm~`），并指向 `cmd/main`
  里对应的三段实测输出。
- `docs/usage.md` 的版本号从 `0.1.43` 更到当前版本（此前一路停在 0.1.43，读者按文档装到的版本与
  文档描述的 API 不是同一份）；`docs/acceptance.md` 的「已发布」一行同步到当前版本，并把 0.1.0/0.1.1/
  0.1.2 的由来改成版本演进说明而非当下状态。

### 工具

- `scripts/check_release_ready.mjs` 新增文档版本一致性检查：`docs/*.md` 里任何「版本：`x.y.z`」都必须
  等于 `moon.mod` 的版本，否则发布门直接失败（`docVersions` 字段给出各处实际标注）。此前只有 README
  被检查，因此 usage.md 陈旧了两百多个版本都没被发现。校验方式：把 usage.md 改成 `0.1.42` 时门失败并
  报 `docs/usage.md 标注版本 0.1.42 与 moon.mod 0.1.103 不一致`。

## [0.1.103]

### 新增

- `examples.train_linear_regression(...)` / `RegressionRun`：两进两出回归的端到端示例。与前面所有示例的
  区别在于目标形状——不是 `[N]` 的类号而是 `[N, 2]` 的实数，损失在两列上一起平均，所以「第一列拟合好了、
  第二列没拟合」会被如实记成一半的错，而不是被 argmax 藏起来。数据取自固定矩阵 `y = A x + b` 且无噪声，
  因此这个示例同时是一条断言：验证 `r2` 上不到 1，错的是驱动的算术而不是模型的运气。
- 报表给出训练前/后的对照，其中「训练前」用与驱动相同的留出划分测量，否则末态数字没有可比的基线。

### 文档

- `cmd/main` 新增 `two outputs at once` 演示：128 行、2 进 2 出，Adam `lr=0.05`，77 轮自停（最优 56），
  训练前 mse 4.749 / r2 -0.393，之后 train mse 5.88e-14、val mse 5.64e-14、val r2 0.9999999999999835。

### 测试

- 新增 2 条：128 行两输出线性映射上，末态 train/val MSE 均 `<1e-6`、`val_r2 > 0.999999`、最优轮早于
  运行轮数、训练前 mse 大于末态；`samples=4` 时因划分会空掉一侧而被拒。

## [0.1.102]

### 新增

- `train.fit_regression_validated(...)` / `RegressionValidatedReport`：回归版的验证驱动。`fit_regression`
  只会把曲线记下来，没有意见说这个拟合对训练行以外的人是否也在变好——而这正是验证集存在的理由。
  划分规则与 `fit_validated` 逐行一致（`i % every == 0` 为验证），所以两个驱动可以在同一份数据上对比；
  判停与留最优都读验证 MSE，训练曲线只作记录。报表给出两条曲线、最优轮、收尾的 train/val MSE 与
  验证侧 `r2`（含 `val_r2_defined`），`to_csv()` 只导出 `epoch,train_mse,val_mse` 两列——分类报告里
  的准确率列在这里没有意义，留个空列只会邀请人去填。

### 文档

- `cmd/main` 新增 `a regression that stops itself` 演示：96 行带纹波的线性目标，`lr=0.05`、`patience=8`，
  18 轮自停（最优在 9 轮），train MSE 0.0290 / val MSE 0.0293 / 验证 `r2` 0.9986，导出表 19 行。

### 测试

- 新增 4 条：40 轮无早停的线性拟合里两条曲线各 40 行、最优轮早于末轮、收尾 `val_mse` 等于
  `best_val_mse` 且 `< 1e-6`、`r2 > 0.999`；把 `min_delta` 设成不可能的 1e9 时 3 轮即停且曲线确实
  在下降（说明停的是判停规则，不是没在训练）；导出表头与行数为 `epoch,train_mse,val_mse` + N；
  `every=1` 与目标行数不符两处均拒。

## [0.1.101]

### 新增

- `train.row_topk(...)` / `top_k_accuracy(...)` / `top_k_accuracy_of_logits(...)`：每行取前 k 个类，
  按分值降序，同分保低位索引（不 `sort` 而是逐位挑选，所以排名与遍历顺序无关）。`k` 为 0 或超过类数
  直接拒：十类却问 top-32，多半是把两个数据集弄混了，悄悄退化成「全部」会用一个满分把错误盖住。
  `top_k_accuracy_of_logits` 默认为 `k=5`，因为这是十类结果旁边通常该有的那个数。

### 修复

- `fit_validated` 现在也透传 `drop_last~`。此前 `fit`/`fit_early`/`train_epoch` 都有、只有它没有，
  于是同一个 `batch_size` 在两条路径上给出不同的批布局；本轮把它补齐，并覆盖到训练批、每次验证批与
  收尾的两侧度量。

### 文档

- `cmd/main` 新增 `top-5 next to top-1` 演示：特征只编码标签奇偶，五类共享同一个输入模式，于是
  top-1 上不去（0.2，正好是五分之一）而 top-5 满分（1.0）——这两个数的差就是「学到一半」的形状。

### 测试

- 新增 6 条：排名按分值降序且 top-1 与 `row_argmax` 逐位一致；目标排在第二时 k=1 记 0.5、k=2 记 1.0；
  同分保低位索引；`k=0`／`k>` 类数／目标数不符三处均拒；十类模型上 top-5 不低于 top-1；`fit_validated`
  在 `batch_size=5`、47 行、`drop_last=true` 下跑满 6 轮且验证损失有限。

## [0.1.100]

### 新增

- `train.evaluate_regression(...)` / `RegressionEval`：实数目标的度量。`mse` 是训练真正最小化的量，
  `rmse`/`mae` 回到目标自身量纲所以读得出来，`r2` 是 1 减残差方差占总方差的比例——不裁剪，
  小于 0 就照实说「还不如直接预测均值」。常量目标上没有方差可解释，`r2_defined` 为假、`r2` 记 0，
  而不是编一个满分或放一个 NaN 让它污染后续算术。
- `train.train_epoch_mse(...)` / `RegressionEpoch`：回归版的一个 epoch，前向 + 均方误差 + 反向 +
  可选 `clip_norm~` + 走一步，loss 按批大小加权，与 `train_epoch` 同一约定。
- `train.fit_regression(...)`：一次跑完 N 轮，逐轮 MSE 写进 `History` 的 `loss` 列，`metric` 列留空。
  准确率对实数目标没有意义，借一个数字过来只会让两类运行在 CSV 里长得一样。可选 `schedule~` 与
  `fit` 完全一致：索引取历史长度，续跑接着走调度。
- 形状不等即拒：`[N, 1]` 的预测对 `[N, 3]` 的目标会抛错，而不是让广播把同一个数按三份记分。

### 文档

- `cmd/main` 新增 `a line fitted by regression` 演示：64 点、`y = 2x - 1`，训练前 mse 9.571 / mae 2.672 /
  r2 -0.795（比均值差），60 轮后 mse 7.1e-15 / mae 5.96e-8 / r2 0.9999999999999987。

### 测试

- 新增 5 条：常量 0 模型对目标 1/2/3 给出 mse 14/3、mae 2、r2 -6（手算可核）；常量目标上 `r2_defined`
  为假而 mse/mae 照常给出；一条直线 60 轮后 mse < 0.02、r2 > 0.98 且 `History` 的 metric 列保持空；
  `[N, 1]` 对 `[N, 2]` 在 `evaluate_regression` 与 `fit_regression` 两处都抛错；`StepLR` 经
  `fit_regression` 生效后 `learning_rate()` 等于 `plan.lr(4)`。

## [0.1.99]

### 新增

- `train.confusion_matrix(...)` / `Confusion`：按「真实类 × 预测类」逐对计数，`count` / `total` /
  `accuracy` / `precision` / `recall` / `f1` / `macro_f1` / `to_csv`。准确率只回答「对了多少」，
  把错误的形状藏了起来：一个因为某一类好分而到 90% 的模型，与一个各类都还行的 90% 模型，在准确率上
  长得一模一样。`macro_f1` 对每类同权，漏掉少数类会被它压下去；空类（无样本）报 0 而不是编一个满分。
- `Confusion::to_csv`：角标 `truth\predicted` 加每类一列，方便直接贴进报告。

### 文档

- `cmd/main` 新增 `what the model confuses` 演示：96 样本（每 11 条翻一条标签）训练 40 轮后矩阵为
  `45/3`（真 0）与 `17/31`（真 1），准确率 0.7917，macro F1 0.7871，两类召回 0.9375 / 0.6458——
  准确率看不出这个偏斜，矩阵和召回率看得出来。

### 测试

- 新增 3 条：常量预测类 0 的模型给出 `2/0`、`2/0` 的矩阵且 `recall(1)=0`、`f1(1)=0`、`macro_f1<0.34`；
  训练后的模型上，矩阵准确率与 `evaluate` 逐位相同、非对角格之和恰好等于 `48 - 准确率×48`
  （两条独立计数路径互相校验）；导出表头与两行内容逐字符匹配，越界 `count` 返回 0。

## [0.1.98]

### 新增

- `train_epoch(..., clip_norm~)`：每批在优化器走步前按全局梯度范数裁剪一次，`<= 0` 表示不裁（默认）。
  `clip_grad_norm` 早已存在，但驱动层没有接入口，所以「要裁剪」的模型只能退出驱动回去手写循环。
- `EpochReport::grad_norm()`：该轮各批**裁剪前**梯度范数的加权平均。裁剪后报数等于报自己设的上限，
  会把正在发散的跑法藏起来；这里报真实值。
- `fit` / `fit_early` / `fit_validated` / `fit_plateau` 同步获得 `clip_norm~`（默认 0.0 不裁剪），
  五个驱动对裁剪的语义一致。

### 文档

- `cmd/main` 新增 `clipping inside the loop` 演示：同一初值、同一学习率 0.8 跑 6 轮，不裁剪的步长随
  梯度在 0.46–1.15 间摆动，`clip_norm=0.05` 的步长被摁在 0.17–0.27 之间，loss 曲线也随之更平缓。

### 测试

- 新增 3 条：单批双跑（同初值同种子）时裁剪与不裁剪报出**同一个**裁剪前范数，而裁剪跑的参数位移更小；
  `fit` 的 `clip_norm~` 确实到达 `train_epoch`（一轮后位移更小）；`clip_norm=0.0` 与不传完全等价
  （范数与位移逐位相同），不是「裁到 0」。

## [0.1.97]

### 变更

- `train_epoch` / `evaluate` / `fit_validated` 的输入不再要求恰好二维：只把首轴当 batch，
  `[N, features]` 与 `[N, C, H, W]` 走同一条路径（`rank < 2` 仍拒，因为那时没有 batch 轴）。
  因此 `fit` / `fit_early` / `fit_validated` / `fit_plateau` / `sweep_rate` / `evaluate` 全部可以驱动
  卷积模型——前提是分类头把 `[N, C, H, W]` 收成 `[N, classes]`，也就是在 `Linear` 前接一个现成的
  `nn.Flatten`。此前这类模型只能回到手写循环，这正是 0.1.86 起在二维上消除掉的那类重复劳动。

### 文档

- `README.mbt.md` 的 `train` 行补齐 `fit_plateau` / `sweep_rate` / `anchor` 与「输入只把首轴当 batch」，
  避免读者以为驱动层只支持向量输入。
- `cmd/main` 新增 `cnn training in one call` 演示：`[8, 1, 4, 4]` 输入、`Conv2d → ReLU → Flatten →
  Linear`，`fit` 30 轮 loss 0.6583 → 0.1210，`evaluate` 得 loss 0.1176 / 准确率 1。

### 测试

- 新增 2 条：四维批次经 `fit` 30 轮后 loss 收敛（< 0.2）且末轮准确率为 1；`evaluate` 在同一四维批次上
  报 8 个样本与非零 loss，而一维输入（无 batch 轴）仍被拒。

## [0.1.96]

### 新增

- `train.fit_plateau(...)` / `PlateauFitReport`：由损失曲线决定学习率的训练驱动。`LrSchedule` 回答
  「第 12 步该用多大速率」，前提是总步数已知；总步数未知时这个前提不成立——余弦曲线铺在 40 轮上会
  截断 12 轮就收敛的跑法，也会拖长本该跑 80 轮的跑法。`fit_plateau` 用 `ReduceLROnPlateau` 盯训练损失，
  一旦不再改进就降速，是把两半接起来的那个循环，指标驱动不必再手写。参数：`base_rate~`（覆盖优化器
  当前速率，保证报表里的速率就是真正跑的速率）、`factor~`、`patience~`、`min_lr~`、`cooldown~`、
  `drop_last~`、`seed?`。
- `PlateauFitReport`：`history` / `epochs_run` / `reductions` / `final_rate` / `best_loss` /
  `rates` / `rate_at` / `to_csv`（表头 `epoch,loss,accuracy,rate`——速率紧挨它反应的那个损失）。
  语义上「第 k 轮产生证据、第 k+1 轮才换速率」，所以 `final_rate` 可能是还没生效的下一次降速。

### 文档

- `cmd/main` 新增 `a plateau that lowers the rate` 演示：`base_rate=0.8`、`factor=0.5`、`patience=1`
  跑 40 轮，速率阶梯 0.8 → 0.4 → 0.2 → … → 0.0015625（10 次降速），准确率 0.90625，最好损失 0.3659。

### 测试

- 新增 3 条：用「零权重 + 每行同值 + 标签均衡」制造梯度精确为零的停摆（损失恒为 `ln 2`），断言第 2 轮
  的证据让第 3 轮改用 0.2、第 4 轮的降速仍待生效（`final_rate=0.1`）、优化器最终持有 0.1；表格 4 列
  5 行且速率列随轮次下降；0 轮是合法空报表，负轮数与 `base_rate=0.0` 被拒。

## [0.1.95]

### 新增

- `train.anchor(params)` / `ParameterAnchor`：把一组参数的当前值拍成扁平快照，`restore` 写回前先校验
  形状（与 `BestWeights` 同一条形状红线），`matches` / `numel` 供调用方自查。训练是原地改参数、从不
  回卷，任何「同一批权重上跑两次」的需求都得自己握住初值。
- `train.sweep_rate(model, inputs, targets, rates, epochs~, ...)` / `RateSweep`：按给定顺序对每个学习率
  跑一次 `fit_validated`，逐行记 `rate / epochs_run / train_loss / val_loss / val_accuracy`，并提供
  `length` / `trial_at` / `best_index` / `best` / `best_rate` / `to_csv`。每次试跑开头都把初值写回，
  所以行间的差别只有学习率这一个变量；全部跑完再把参数复原，模型交回时仍是起点的样子、且处于推理模式。
  判优依据是验证损失（并列时保留先列出的学习率）。只对 SGD 扫速率的限制写进了文档：换 Adam 的扫描要
  自己用 `anchor` + `restore` 组合。

### 文档

- `cmd/main` 新增 `pick the rate by trial` 演示：`[0.02, 0.2, 0.8, 2.0]` 各跑 40 轮（验证占比 1/4、
  `patience=6`），实测 0.02 慢爬（val 0.540 / 40 轮）、0.2 最优（val 0.420 / 24 轮）、0.8 略差并提前停
  （val 0.426 / 10 轮）、2.0 已经发散（val 0.533 / 准确率 0.75 / 9 轮），结论「最低验证损失在 0.2」。

### 测试

- 新增 3 条：两次扫描从同一初值出发结果逐位相同（证明复原生效）、胜者确为验证损失最低者且 CSV 保留
  调用方顺序（`rate,epochs_run,train_loss,val_loss,val_accuracy` 表头 + 4 行）、空速率表被拒而单速率
  仍是合法扫描（`best_index == 0`、`best_rate == 0.2`）。

## [0.1.94]

### 新增

- `train.fit_early(..., schedule~)`：预算驱动的早停现在同样接受 `&optim.LrSchedule`，逐轮写入速率。
  关键在「只为自己真正跑过的轮次推进」——提前停下后优化器留在最后一轮的速率上，而不是下一轮的速率；
  这正是手写循环里最容易错位的地方，测试专门锁住（`epochs_run == 3` 时速率等于 `plan.lr(2)`）。
- `train.fit_validated(..., schedule~)`：验证驱动的跑法同理，速率与轮次严格同步（`StepLR(0.5,
  step_size=2, gamma=0.5)` 跑满 5 轮后速率为 `plan.lr(4) == 0.125`）。至此 `fit` / `fit_early` /
  `fit_validated` 三个训练驱动对调度的语义完全一致：行号即步号、续跑不复放、早停不越位。

### 测试

- 新增 2 条：早停跑 3 轮后速率等于 `ExponentialLR(0.5, gamma=0.9).lr(2)`；验证驱动跑满 5 轮后
  速率等于 `StepLR(0.5, step_size=2, gamma=0.5).lr(4)` 且严格小于初值。

## [0.1.93]

### 新增

- `optim.LrSchedule` trait（`rate_at(step)`），`StepLR`/`ExponentialLR`/`CosineAnnealingLR`/
  `LinearWarmup`/`WarmupCosineLR` 全部实现；`optim.Optimizer` trait 增加 `learning_rate` 与
  `set_learning_rate`（SGD/Adam/RMSprop 直接读写 `lr`）。
- `train.fit(..., schedule~)`：逐轮把 `schedule.rate_at(行号)` 写进优化器再跑该轮。调度是 step 的
  纯函数，所以「行号」天然等于「epoch 序号」：续跑从第 12 行接着走，拿到的就是第 12 步的速率，
  而不是把 warmup 重放一遍。此前想用余弦退火就只能回到手写循环。

### 文档

- `cmd/main` 新增 `fit with a cosine schedule` 演示：`t_max=40`、`min_lr=0.01`，实测速率
  0.6 → 0.0109（末轮实际写入值一致），loss 0.690 → 0.132。

### 测试

- 新增 2 条：12 轮余弦调度后优化器速率为 `plan.lr(11)` 且不再是初值、不传调度时速率保持不变；
  前 4 轮 warmup 后速率等于 `plan.lr(3)`，续跑 2 轮后等于 `plan.lr(5)`（不复放 warmup）。

## [0.1.92]

### 新增

- `ValidatedFitReport::to_csv()`：把训练损失与验证损失并排导出为
  `epoch,train_loss,val_loss,train_accuracy`。`History::to_csv` 只能「一个损失配一个指标」，而这里
  第二个要看的数也是损失，所以验证驱动的跑法需要自己的表；列名写全，避免把训练准确率误读成验证准确率。

### 文档

- `validation decides when to stop` 演示追加表格输出：表头 + 17 行，末行
  `16,0.359,0.540,0.875`。

### 测试

- 新增 1 条：表头 1 行 + 6 轮 6 行；第 5 行解出 4 个字段，epoch 为 `4`（表头占第 0 行）、
  两列损失与该轮记录逐字符相同、准确率列非空。

## [0.1.91]

### 新增

- `train.fit_validated(model, optimizer, inputs, targets, epochs~, every~, patience~,
  min_delta~, batch_size~, seed?, restore_best~)`：按行号划出验证集（`i % every == 0`），
  **用验证损失**判停和选最优轮，返回 `ValidatedFitReport`：训练曲线（`History`）、逐轮验证损失
  （`val_loss_at`/`val_losses`）、实际轮数、是否早停、最优轮与最优验证损失、回滚后的训练/验证准确率。
- 与 `fit_early` 的差别是方法学上的：`fit_early` 盯训练损失——那正是模型被优化的目标，通常会在泛化
  停止后继续下降；`fit_validated` 盯留出损失，训练损失只作为对照曲线记录下来。验证一律走
  `evaluate` + `no_grad` + 推理模式，否则测的是另一个函数。返回时模型留在推理模式。

### 文档

- `cmd/main` 新增 `validation decides when to stop` 演示：96 样本、`every=4`、`patience=5`，
  实测 17/120 轮停住、保留第 11 轮（验证 loss 0.460），训练准确率 0.847 对验证 0.875，
  训练 loss 0.631→0.359、验证 loss 0.722→0.540。

### 测试

- 新增 3 条：40 轮全跑时验证损失逐轮记录、保留轮恰为验证曲线最低点、两侧准确率下限（0.8/0.7）；
  不可达的 `min_delta` 在验证曲线上 3 轮停住且只记录 3 行；`every=1` 与标签数不符被拒，
  `epochs=0` 为空跑且越界取验证行报错。

## [0.1.90]

### 新增

- `train.fit_early(model, optimizer, inputs, targets, epochs~, patience~, min_delta~,
  batch_size~, seed?, drop_last~, restore_best~, history?)`：带预算的 fit。跑满 `epochs` 或连续
  `patience` 轮没有超过 `min_delta` 的改进即停，返回 `EarlyFitReport`（曲线 / 实际轮数 / 是否早停 /
  最优 loss / 最优轮 / 是否回滚）。默认把最优快照写回参数——跑过最优点之后继续下去只会让模型变差；
  想要「末轮权重 + 只是想早点停」的调用方传 `restore_best=false`，用 `restored()` 判断是否发生回滚。
- 一个刻意的分工：`EarlyStopping` 判停（受 `min_delta` 约束），`BestWeights` 留最优（不受约束）。
  于是「停」和「取哪一轮」是两个独立决定，测试里用巨大的 `min_delta` 把两者分开验证。

### 文档

- `cmd/main` 新增 `a budget that stops itself` 演示：64 样本、批 8、`patience=6`、`min_delta=1e-4`，
  实测 109/200 轮停住、最优轮 102（loss 0.404）、loss 0.741 → 0.404、权重已回滚。

### 测试

- 新增 4 条：`min_delta` 大到无人能改进时恰好在 `patience+1` 轮停住且曲线只有这些行、最优轮仍取真实最低点；
  预算未用完时跑满 12 轮且 `stopped=false`；`restore_best=false` 时不回滚并如实报告；
  `epochs=0` 为空跑、`patience=0` 报错。

## [0.1.89]

### 新增

- `examples.heldout_split(epochs~)`：96 个样本按行号 3:1 划分（`i % 4 == 0` 留出），标签每 11 条翻转
  一条，使规则保持线性但天花板不到 100%。训练用 `fit`，两侧都用 `evaluate` 在推理模式下测，
  返回 `HeldOutReport` 的六个数字（两侧准确率/损失/样本数）。实测训练 0.861 / 留出 0.833，
  loss 0.355 / 0.533 —— 这是本框架在没有真实数据集时能给出的泛化证据。

### 文档

- `cmd/main` 新增 `held-out split` 演示。

### 测试

- 新增 2 条：划分互斥且覆盖（72 + 24）、两侧准确率下限（0.8 / 0.75）；同一调用两次六个数字完全相同。

## [0.1.88]

### 新增

- `train.evaluate(model, inputs, targets, batch_size~, drop_last~)`：把模型在数据集上量一遍，
  返回 `EvalReport`（加权交叉熵 / 行准确率 / 样本数 / 批数）。与 `train_epoch` 的三处差别正是
  「测量」与「训练」的差别：不打乱（两次调用逐位相同）、不建图（整段跑在 `core.no_grad` 里）、
  不走优化器（参数与已有梯度都不动，测试用参数快照与梯度指纹两面锁住）。
  模式由调用方决定：本函数不切 `training`，也不在返回时还原——静默改模式会让验证数字失去可解释性。

### 改进

- `core.no_grad` 的错误类型从默认 `Error` 泛化为 `fn[T, E : Error]`，于是 `raise TorchError`
  的函数体可以直接放进去，不必先拓宽成 `Error` 再想办法窄回来。

### 文档

- `cmd/main` 新增 `measure in eval mode` 演示：带 `Dropout(0.2)` 的 MLP 训练后 `set_training(false)`
  再测量，末轮训练行 loss 0.108/准确率 0.917，eval 模式 loss 0.0426/准确率 1.0（24 样本、4 批）。

### 测试

- 新增 4 条：训练后 eval 准确率 1.0、loss < 0.2、两次调用逐位相同且参数快照不变；
  尾批不丢（11 样本/批 4 → 3 批 11 样本，`drop_last` → 2 批 8 样本）；
  `evaluate` 前后每个参数的梯度指纹一致；一维输入、标签个数不符、`batch_size=0` 均报错。

## [0.1.87]

### 新增

- `train.fit(model, optimizer, inputs, targets, epochs~, batch_size~, seed?, drop_last~,
  history?)`：把「一个 epoch」升级为「一次训练跑完」，返回逐轮曲线。手写这个循环有两处容易错：
  每轮都用同一个打乱种子（等于没有打乱）、曲线行号与真实 epoch 逐渐错开。现在种子随行号推进，
  且 `History` 的第 `i` 行恒为 epoch `i`。传入 `history` 即在已有曲线上续写——正是 `resume_run`
  恢复出来的那条，于是中断续训可以接着记，而不是从 0 重新编号。

### 文档

- `cmd/main` 新增 `fit a curve in one call` 演示：24 样本、批 6、60 轮，实测 loss
  0.691 → 0.0596，最优轮 52（0.0450），末轮准确率 1.0。

### 测试

- 新增 4 条：60 轮写入 30 行且行号等于 epoch、loss 下降、metric 落在 [0,1]；
  续训把 5 轮与 4 轮拼成 9 行且共享同一对象；同种子两次 fit 的 CSV 逐字节相同；
  `epochs=0` 返回空曲线、`epochs=-1` 报错。

## [0.1.86]

### 新增

- `train.train_epoch(model, optimizer, inputs, targets, batch_size~, seed?, drop_last~,
  epoch~)`：一次调用跑完一个 epoch，返回 `EpochReport`（`loss` / `accuracy` / `batches` /
  `samples` / `epoch`，各有同名访问器）。此前每个示例都手抄同一段训练循环，三处最容易写错：
  `backward` 之前漏 `zero_grads`、loss 未按实际样本数加权、`step` 按样本而不是按批计数。
  现在这三件事由同一份实现保证：每批 `take_rows` 切数据 → 清梯度 → 前向 → 交叉熵 →
  反向 → 优化器走一步，loss 以样本数加权后求均值，准确率按行取 argmax 计命中。
  `EpochReport` 里报的是真正访问过的批数与样本数，`drop_last~` 时两者都比入参少。
- `optim.Optimizer` trait（`step`）：让只写一遍的训练循环能在不认识具体类型的情况下推进优化器，
  SGD / Adam / RMSprop 都实现它。与 `OptimizerState` 刻意分开——能走一步和「有状态可存」是两件事。

### 文档

- `cmd/main` 新增 `one-call epoch loop` 演示：24 个样本、批 6，实测 loss
  0.691 → 0.052、准确率 1.0。

### 测试

- 新增 4 条：可分离数据上 80 轮 loss 单调下降到 0.0266 且准确率到 1.0（批数 4、样本 20、
  `epoch` 回传正确）；`drop_last` 与批大小对批数/样本数的影响（3/10、2/8、1/10）；
  同种子两次 epoch 的 loss 与准确率逐位相同；输入不是二维或标签个数不符在动参数之前就报错。

## [0.1.85]

### 测试

- 新增 1 条：小 CNN（`Conv2d(1,2,3,padding=1)` → `ReLU` → `MaxPool2d(2)` → `Flatten` →
  `Linear(8,3)`）的 4 个参数张量在中心差分下全部通过。卷积权重是 `[out,in,kh,kw]`、全连接是
  `[out,in]`，混用时最容易漏一次转置；这一层检查确认的是前向实际用的布局。

## [0.1.84]

### 新增

- `tensor.Tensor::max_abs_diff(other)` / `Tensor::allclose(other, atol~, rtol~)`：
  仓库里此前散落着 `gap_between`、`max_relative_error` 与手写循环，这类比较现在有统一入口。
  形状或 dtype 不一致直接报错（广播/转型会回答另一个问题）；NaN 与任何值都不相等（包括自身），
  避免「已经发散的结果被当作参考」。
- `nn.same_parameters(a, b, atol~, rtol~)`：按 `parameters()` 顺序比较两个模块；张量个数或形状
  不同返回 `false`（不是报错——不同架构就是「不是同一模型」）。
- 7 条测试：最大元素差与自比为 0；绝对/相对双门槛（1000 与 0.5 两种尺度）；NaN 永不相等；
  形状与 dtype 不符即报错；存档—载入往返相等；不同宽度/无 bias 结构不等；容差控制漂移是否算相等。

## [0.1.83]

### 变更

- `examples.plateau_resume` 的中断续训改用 `train.resume_run` 一次完成权重、动量、调度器与曲线
  恢复，替代原先 `load` + `load_plateau` + `load_history` 三连调用；实测输出不变
  （`12 epochs, cut at 5: loss 0.28740689158439636 vs 0.28740689158439636`、`gap 0`、
  `reductions 1 vs 1`、`rate matched: true`、`curve rows 12`）。

## [0.1.82]

### 新增

- `train.resume_run(model, optimizer, payload, schedule?=…, history?=…)`：一次调用恢复权重、
  优化器动量、`ReduceLROnPlateau` 状态与训练曲线，返回 `TrainingState`。此前需要 `load` +
  `load_plateau` + `load_history` 三次调用，少一次就会出现「续训但回到基准学习率」或「曲线从第二批
  重新开始」这类静默错误。可选段按调用方要求恢复，文档里没有该段即报错（不是静默 no-op）。
- 曲线恢复先 `reset()` 再逐行 `append`，调用方原有的旧行不会混进去。
- 3 条测试：四项一次恢复（权重逐位相等、调度器速率与降速次数一致、曲线 CSV 与存档一致、步/轮
  元数据一致）；可选段缺省可用、缺段即报错且失败后调度器未被半恢复；曲线被完整替换。

## [0.1.81]

### 新增

- `gradcheck.check_module` / `assert_module_check`：模块级数值复核。逐参数张量、逐元素做
  ±eps 扰动，经模块自身 `forward` 重算 loss 求中心差分，与 `backward` 累积的梯度比较；
  每行是 `param <下标> <形状>`。算子级检查看不见「接线」错误（层序错、权重未转置、分支读错
  张量），这一层能看见。
- 约束与边界：loss 必须标量；参数必须 `requires_grad`；检查前后都 `zero_grads`，模块状态不被
  留下污染；训练态会改变内部状态的分支（`BatchNorm2d` 的滑动统计、`Dropout` 的采样）不适合
  这一层，已在文档中说明。
- 未被 loss 触及的参数按全零梯度参与比较（而不是跳过），否则「模块没接进 loss」会被静默判为通过。
- 4 条测试：3-4-2 MLP 四个张量全部通过且行名带下标与形状、检查后 `grad` 被清空、零容差被判为
  失败、无参数模块与非标量 loss 被拒。
- `cmd/main` 的 `gradient check` demo 追加模块级结果（实测 4 个张量通过）。

## [0.1.80]

### 变更

- `gradcheck.ops_check` 里 7 行（relu / leaky_relu / gelu / softmax / log_softmax /
  layer_norm / batch_norm）改为经 `check_vjp` 表达收缩，不再手写 `sum(mul(f(x), probe))`：
  余切形状先与算子真实输出比对，探针形状写错会立刻报错而不是被广播吞掉。
- 数值不变：`gradient check` demo 输出的最差相对误差仍是 `0.0005635719279126761`（layer_norm）。

### 测试

- 新增 1 条：softmax 同一探针下 `check_vjp` 与手写包装逐位一致（`max_abs_error` 与点数均相等）。

## [0.1.79]

### 新增

- `gradcheck.check_vjp(f, x, cotangent)`：张量输出算子的数值复核。`check` 只接受标量输出
  （多元素输出没有唯一上游梯度，静默取 `data[0]` 会漏掉其余元素），此前调用方只能手写
  `sum(mul(f(x), w))`；而 `w = ones` 只看到 Jacobian 的行和，反向把两个输出坐标写反也照样通过。
  现在余切由调用方显式给出，按形状与一次探测运行比对，不符即 `ShapeMismatch` 并同时打印两个形状。
- 4 条测试：非对称余切下 softmax 通过（6 个点）；`ones` 余切与 `check(sum . f)` 逐位一致；
  形状不符被拒；`check_vjp` 继承 `check` 的输入守卫（非叶/空输入）。

### 说明

- 余切形状校验放在 `check` 之前：一次探测运行拿到算子真实输出形状，避免广播把不匹配的
  余切悄悄截断。

## [0.1.78]

### 新增

- `gradcheck.ops_check` / `assert_ops_check`：把数值复核从 5 个激活/损失算子扩到 20 个，
  覆盖 matmul、linear、conv2d（带 padding）、relu/leaky_relu/gelu、softmax/log_softmax、
  layer_norm/batch_norm、mean_dim、exp/log/sqrt/pow/div、cross_entropy/bce_with_logits、
  scaled_dot_product_attention、embedding_gather。每行是 `OpCheck{name, report, note}`。
- `cmd/main` 的 `gradient check` demo 同时打印两组结果与最差相对误差（实测 20 行全过，
  最差 5.6e-4，出现在 layer_norm）。

### 设计说明

- 加权探针而非 `sum`：`sum(softmax(x))` 是常数，任何返回零的反向都能通过；先乘一个固定
  非均匀张量，输出才依赖每个输入元素。
- 某一行抛错只把该行标记为失败（`note` 带错误串），不让整张表中断——重构把某个算子形状
  写错时，后面几行正是需要看到的。

## [0.1.77]

### 新增

- 示例 `examples.plateau_resume`（`PlateauResumeReport` + `cmd/main` 的 `resume a plateau run`
  demo）：动量 SGD + `ReduceLROnPlateau` 跑到第 5 轮存档，用全新对象（不同种子）重建后续跑，
  末轮 loss 与不中断跑逐位相等（gap = 0）、降速次数与当前速率一致、曲线行数 12。

### 修复

- 示例初版用单个 `Linear` 作为 `save`/`load` 的模块，第二层参数没有进文档，续训在「成功」
  的表象下训了另一个模型（末轮 loss 差 0.087）。改为以 `Sequential` 整体作为模块，测试用
  末轮 loss 逐位相等锁住这个前提。

## [0.1.76]

### 新增

- `train.save` 增加可选 `plateau~`，`train.load_plateau` 就地恢复调度器：中断续训要带走三样
  东西——权重、优化器矩、以及决定这些学习率的调度状态。前两样一直在文档里，第三样重建后
  会从基准速率重来，看起来正常却把前半程的降速全部撤销。`load_plateau` 写入调用方手上那个
  对象（而不是返回新的），文档没记调度器时明确报错且不动对象。

## [0.1.75]

### 新增

- `optim.ReduceLROnPlateau::state_json` / `load_state_json`：权重与优化器能续上，调度器却
  从基准速率重来，等于把前半程的降速全部撤销。文档带上当前速率、最优指标、连续未改进轮数、
  冷却与降速次数，也带上超参并要求与目标对象一致——换了 `factor` 的续训不是同一个调度，
  静默接受会让前后两半不可比却看不出问题。

## [0.1.74]

### 新增

- `optim.ReduceLROnPlateau`：其余调度都是纯 `epoch -> lr` 函数，这一个必须按运行时指标降速，
  因此是显式状态机——最优指标、连续未改进轮数、已降速次数都可读。首轮作基线（否则 `patience=0`
  会在毫无证据时先降一次）、新最优提前结束 `cooldown`、`min_lr` 为地板且在地板处不再虚报降速。

## [0.1.73]

### 新增

- `train.save` 增加可选 `history~`，`train.load_history` 从同一文档取回曲线：一次训练产出的
  权重、优化器状态和逐轮数字放在一个文件里，而不是两个都要记得存。`load` 不依赖曲线是否
  记录，`load_history` 在文档没记曲线时明确报错——给一条空记录会让调用方把「没记」误当成
  「没训练」。

## [0.1.72]

### 新增

- `train.History::to_json_string` / `from_json_string`：曲线可以和它描述的模型存在一起。
  文档带 `mtorch-history/1` 标签，每行仍写自己的 epoch；装载时要求行号等于 epoch，缺标签、
  错标签、跳号、非数字 metric 一律拒绝——把别的文档当曲线读进来，会让 `best_epoch` 指向
  一个并非该轮的行。

## [0.1.71]

### 新增

- 示例 `examples.training_curve`（`CurveReport` + `cmd/main` 的 `training curve and best weights`
  demo）：把 `History`、`BestWeights`、`EarlyStopping` 放进同一个循环，余弦退火到 0 使曲线
  在尾段必然变平。实测 40 轮里第 35 轮早停、最优轮 34、回滚后 loss 与 `best_loss` 逐位相等、
  CSV 行为 35+1。

### 修复

- 快照必须取在「测到该 loss 的那一刻」：示例初版把 `BestWeights.update` 放在 `step()` 之后，
  记下的是下一步的权重，回滚后复算与 `best_loss` 不等。测试以「回滚后 loss 必须逐位等于
  `best_loss`」锁住这个顺序。

## [0.1.70]

### 新增

- `train.History`：逐轮记录 loss 与可选 metric，行号即 epoch 编号，因此「loss 最好的那一轮」
  由记录本身回答，不必从日志里再算一遍。提供最优轮（并列取最早）、改进次数、尾窗均值与
  CSV 导出（无 metric 的行留空字段而不是错列）。非有限值在入口即拒：一条 NaN 会让之后所有
  比较失效，早停也再不会触发。

## [0.1.69]

### 新增

- `train.BestWeights`：早停只解决「什么时候停」，收尾那一轮往往比历史最优更差。该对象在
  损失改善时快照参数、可 `restore` 回滚到最优轮，`best_epoch` 可追溯；回滚前校验张量数量与
  元素数，避免把另一模型的快照写进当前参数。与 `EarlyStopping` 组合的端到端路径已有测试。

## [0.1.68]

### 新增

- `train.EarlyStopping`：训练循环自写的项目需要一个能每轮询问的停止判据。首轮损失作为
  基线（不自我记一次未改善）、严格优于历史最优超过 `min_delta` 才算进步、连续 `patience`
  轮未改善即停，停止后持续返回「停」以防循环误训一轮；`reset` 让同一策略驱动第二次运行。

## [0.1.67]

### 新增

- 示例 `finetune_lr_scale`：同一批预训练权重分别按「主干冻结 / 主干 0.1 倍 / 统一速率」
  微调同一份改标签数据，实测主干位移 frozen=0、scaled=0.958、uniform=5.64，头部全速位移
  2.83，准确率 0.771 → 0.802；`cmd/main` 增加对应演示。

## [0.1.66]

### 修复

- 优化器状态文档漏掉了 `lr_scale`：带倍率的运行断点续训后会静默退回全 1 倍，而倍率
  无法从权重反推。现在三份 `state_json` 都会写入倍率（全 1 时省略字段，因此未使用倍率
  的旧档逐字节不变、仍可装载）；装载时倍率不符或缺字段而优化器实际带倍率，都会抛
  `InvalidArgument` 而不是继续按错误速率训练。

## [0.1.65]

### 新增

- 逐参数学习率乘子 `lr_scale`：`SGD`/`Adam`/`AdamW`/`RMSprop` 均接受一个「每参数一个倍率」
  的数组（空数组表示全 1，且不引入额外乘法，历史结果逐位不变），由 `lr_scale_or_ones`、
  `uniform_lr_scale`、`grouped_lr_scale` 构造。微调时主干可以走 0.1 倍、新头部走 1 倍，而
  学习率调度只改写基准 `lr`，组间比例保持不变；AdamW 的解耦衰减同样按倍率缩放。

## [0.1.64]

### 新增

- `CHANGELOG.md`：按版本记录用户可见变更，并说明图、模型、检查点三种文档格式的
  兼容策略。
- `scripts/check_release_ready.mjs` 增加变更日志门槛：`CHANGELOG.md` 缺少当前版本
  章节时发布预检直接失败，避免版本发出去而日志停在旧版本。

## [0.1.63]

### 新增

- `nn.Identity`：零参数、值直通的占位模块，让「可选分支关闭」与「真的接一个空层」
  在描述、参数计数与检查点上等价。
- `nn.ModuleList`：保留下标的模块栈，`apply_at` 只跑一块，`get`/`set_at` 在构造后仍可
  定位与替换；越界下标抛 `InvalidArgument`，参数、训练态与冻结广播到子模块。

## [0.1.62]

### 新增

- IR 算子 `take_rows`：按行号列表整行取行，行列表替换首轴、尾部形状保留，与要求
  索引同秩的 `gather` 互补。解释器从张量操作数读取索引并拒绝非整数值，避免手写图
  悄悄读到别的行；该算子不做算术，wasm 后端精确声明它（声称 32 / 排除 8）。

## [0.1.61]

### 变更

- 行级指标下沉到 `train`：`row_argmax`、`accuracy`、`accuracy_of_logits`；两个训练
  示例删除各自的本地实现，改为共用同一份语义。

## [0.1.60]

### 新增

- `release.yml` 增加 `consumer` 作业：发布完成后在 `$RUNNER_TEMP` 建一个空模块，
  `moon add walkzzz/torch@<版本>` 后跑张量求和与 `Linear`，断言输出。注册表可安装性
  由流水线自己证明，缺凭据时只打 notice。

## [0.1.59]

### 新增

- 示例 `cnn_training`：`conv2d → relu → max_pool2d → reshape → linear` 的端到端训练，
  AdamW 收敛（loss 0.76 → 0.12，准确率 45% → 97%），并校验同参数两次运行逐位一致。

## [0.1.58]

### 新增

- 示例 `minibatch_training`：打乱 + 分批的训练循环，实测 loss 1.01 → 0.27、准确率
  49% → 95%，并断言相邻轮次首批样本不同。

## [0.1.57]

### 新增

- `ops.take_rows`：按行号列表取行，支持重复索引（反向 scatter-add 累加）、空索引得
  空批，越界/负索引/标量索引抛 `InvalidArgument`。

## [0.1.56]

### 新增

- `optim.decay_skip_mask` 与四个优化器的 `exempt_rank~` 参数：让 weight decay 跳过
  不应被衰减的参数（如秩不超过给定值的偏置），不再需要在外部手工拆分参数组。

## [0.1.55]

### 新增

- `train.shuffled_indices` / `epoch_batches` / `batches_per_epoch`：整数 LCG 加
  Fisher-Yates 的分批工具，四后端逐位一致，同种子可复现。

## [0.1.54]

### 新增

- `ops.leaky_relu` 与 `nn.GELU` / `nn.SiLU` / `nn.LeakyReLU`：激活层族补齐，负斜率
  参数拒绝非法值。

## [0.1.53]

### 新增

- 示例 `cnn_backend_parity`：在规划器**必须**切段的图上验证 CPU 参考后端与 WASM 的
  逐位一致，并断言 6 段、5 次边界搬运与仅 wasm 侧的 `BackendUnsupported`。

## [0.1.52] 及更早

按主线能力归纳（每条都对应当时的独立提交，完整历史见 `git log`）：

- **张量与自动微分**：`Tensor`（shape/dtype/strides/device/requires_grad）、25 个 MVP
  算子与扩展算子（`gather`/`scatter_add`/`einsum`/`topk`/`select`/`pad`/`concat`/
  `silu`/`batched matmul`/`scaled_dot_product_attention`）、前向记录、`backward`、
  梯度累加、`no_grad`、`gradcheck` 数值校验。
- **nn**：`Linear`/`Conv2d`/池化/归一化/`Dropout`/`Embedding`/`MultiheadAttention`/
  `TransformerBlock`/`GRUCell`/`LSTMCell`/`Sequential`，参数初始化策略（`Init`）、
  整模型检查点与冻结/解冻。
- **optim**：`SGD`（momentum/Nesterov）、`Adam`、`AdamW`、`RMSprop`、四种学习率
  调度与 warmup、梯度裁剪三式、优化器状态 JSON 往返。
- **IR 与多后端**：`OpKind` 词汇表、静态形状推断与校验、`Backend` trait 与
  CPU 参考/WASM 两个后端、带切换代价的动态规划分段、`execute_with_plan`、图文档
  （含符号属性文本字段）、图 + 权重的模型文档、死节点消除与计划审计。
- **训练支撑**：可续训状态文档、打乱分批、行级指标、二分类交叉熵。
- **工程与交付**：三 OS CI（quality/test/test-release/coverage/bench）、发布流水线
  （verify → release → publish）、覆盖率门槛、基准结构门槛、使用文档与验收对照表、
  Apache-2.0 许可证与 NOTICE。

