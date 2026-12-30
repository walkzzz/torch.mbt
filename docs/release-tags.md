# 发版号申报

两条执行线共用这一个版本号空间。号不是被「谁先发布」抢走的，是被「谁先跑完门禁」丢掉的：
两边各自跑几分钟门禁，然后在同一秒上传，先跑完的那条反而可能落在后面，改号就得把全部门禁重跑一遍。

所以占号发生在**跑门禁之前**，且占号提交只改本文件、不动 `moon.mod` —— 已发布版本号没变，
门禁在这段窗口里照常绿。

```text
1. node scripts/claim_version.mjs claim <next>     # 自动 git fetch 并核 origin/main 那份，撞号当场拒
2. 单独提交本文件并 push（不 bump）
3. 跑门禁 → bump_version.mjs <claimed> → node scripts/claim_version.mjs release <claimed> <新 next> --row "| … |"
4. git push --atomic origin main refs/tags/v<claimed>
```

`claim` 拿不到远端时必须显式加 `--offline`，输出里会写「本次未核远端」——本地这份表只有一个
`claimed` 槽，两条线各自看到的都是 `—`，结构上核不出撞号，能核的只有 `origin/main` 那份。

规则三条：不许降到没占的号；一条线同时只占一个号；占了一天没用掉的号，在下一次发布里清回 `—`。

## 当前

| 字段 | 值 |
|---|---|
| claimed | 0.1.452 |
| line | src |
| at | 2026-12-30T14:54:11Z |
| next | 0.1.452 |

## 已用

| 版本 | 线 | 内容 |
|---|---|---|
| 0.1.451 | src | repeat 里程表构建源偏移：ops/repeat.mbt 用输出坐标 odometer 增量维护源偏移 s，替代逐元素逐轴除法取模，src 映射与输出值逐槽一致、反向升序累加不变、拒绝文案不变；新增5条对拍（rank1/2/3/5与前置轴、F32/F64/F16/BF16/I32前向逐位、三种repeats反向梯度逐位、0重复/空维、NaN/±Inf/±0、负/短repeats文案），全仓 native 1786->1791；cmd/repeatbench 6配置连续3次多维1.22-3.21x、1D无显著增益0.83-1.04x、0位差；docs limits、benchmarks、roadmap Phase101、evidence s296；S296 |
| 0.1.450 | src | MultiheadAttention 推理不再展开 KV 头：apply/apply_cached 仅在需建图时保留 expand_kv_heads 的 repeat 展开，无梯度推理直接把未展开 [B,kv_heads,S,Dh] K/V 交给支持 GQA 索引的 scaled_dot_product_attention_4d，缓存仍只存 kv_heads 行；新增5条逐位对拍（apply 无掩码/causal/BOOL/浮点掩码、apply_cached prefill+decode 多步与 keep 掩码、缓存形状、apply/apply_cached 梯度与全部参数梯度），全仓 native 1781->1786；cmd/gqabench 5配置连续3次1.33-50.66x 0位差；docs limits、benchmarks、roadmap Phase100、evidence s295；S295 |
| 0.1.449 | src | mse_loss no-grad 融合快路：新增 ops/mse_loss_fused.mbt 一趟重算 cast(pred-target) 与 cast(diff*diff) 写输出或同时累加（sum/mean），仅对无梯度需求、浮点、同形状、同 dtype/device 且非空输入分流，其余回退组合保留错误文案与梯度；新增5条逐位对拍（F32标量/1D/2D/3D 与 F64/F16/BF16 三种归约、NaN/±Inf/±0、广播与空张量、DTypeMismatch、I32、梯度与 no_grad 叶子），全仓 native 1776->1781；cmd/mselossbench 5配置连续3次2.68-4.16x 0位差；docs limits、benchmarks、roadmap Phase99、evidence s294；S294 |
| 0.1.448 | src | bmm 直接交给批量 matmul 内核：保留 bmm 自身四条检查（秩/批维/内维/空批，文案与顺序不变）后 return matmul(a,b)，每批复用同一组内核（matvec_into 与 M>64 转置暂存 matmul_kernel_into）写入同一缓冲，去掉逐批 narrow/reshape/stack 拷贝，反向走 matmul 批量反向；新增5条逐位对拍（M==1/M<=64/M>64/M=64&65 分界、F32/F64/F16/BF16、K=1/N=1/批1、批量梯度、no_grad 叶子、NaN/±0、全部拒绝文案），全仓 native 1771->1776；cmd/bmmbench 4配置连续3次2.66-45.3x 0位差；docs limits、benchmarks、roadmap Phase98、evidence s293；S293 |
| 0.1.447 | src | apply_rope no-grad 融合快路：新增 nn/rope_fused.mbt 的 apply_rope_fused，用与 rope_table 相同角度表达式与 F32 取整构建平铺 cos/sin 表后逐元素一趟写输出，逐取整点复刻 mul/narrow/mul_scalar/concat/mul/add 组合路径；入口仅对无梯度需求且 F32 输入分流，其余回退组合保留 DTypeMismatch 与拒绝文案、保持梯度建图；新增6条逐位对拍（F32 多 shape/base/offset、rank2/4、解码T=1、dim=2、NaN/±0、T=0 空序列、梯度、秩/奇数dim/负offset/DTypeMismatch），全仓 native 1765->1771；cmd/ropebench 4配置连续3次7.01-13.4x 0位差；docs limits、benchmarks、roadmap Phase97、evidence s292；S292 |
| 0.1.446 | src | RMSNorm no-grad 融合快路：新增 nn/rmsnorm_fused.mbt 的 rmsnorm_fused，按 (row,j) 一趟写最终缓冲并逐位复刻组合路径 mul/mean_dim/add_scalar/sqrt/div/mul 的取整点与列升序累加；入口仅对无梯度需求、浮点输入、weight 同 dtype/device 且形状恰为 [dim] 分流，其余回退组合保留错误/广播语义；新增6条逐位对拍（F32 两 eps/F64/F16/BF16/秩1与解码768/d=1/全零行NaN/梯度建图/[1,d]回退/DTypeMismatch/ShapeMismatch），全仓 native 1759->1765；cmd/rmsnormbench 4形状连续3次16.6-22.9x 0位差；docs limits、benchmarks、roadmap Phase96、evidence s291；S291 |
| 0.1.445 | src | BatchNorm2d eval no-grad 融合快路，逐位复刻组合路径（S290） |
| 0.1.444 | src | group_norm no-grad 融合快路：新增 ops/group_norm_fused.mbt 的 group_norm_fused，按归一化行逐行一趟写最终缓冲并逐位复刻组合取整点与升序累加，可选gamma/beta按通道映射直接读取；入口仅对无梯度需求、浮点输入、affine同dtype/device分流，其余回退组合保留错误/广播语义；新增6条逐位对拍（F32四affine组合/rank3/4/F64/单元素/空批/梯度/dtype拒绝）ops534->540、native1747->1753；cmd/groupnormbench 4形状连续3次24.0-34.9x 0位差；docs limits、benchmarks、roadmap Phase94、evidence s289；S289 |
| 0.1.443 | src | layer_norm no-grad 融合快路：新增 ops/norm_fused.mbt 的 layer_norm_fused，逐行一趟写最终缓冲并逐位复刻组合路径取整点与升序累加；入口仅对 d>0、无梯度需求、浮点输入、gamma/beta 同 dtype/device 且形状[d]或[1,d]分流，其余回退组合保留错误/广播语义；新增7条逐位对拍（F32/F64/F16/BF16/解码768/空批/梯度/回退）ops534、native1740->1747；cmd/layernormbench 4形状连续3次20.9-34.9x 0位差；docs limits、benchmarks、roadmap Phase93、evidence s288；S288 |
| 0.1.442 | src | 3-D scaled_dot_product_attention no-grad 融合快路：attention_prefill_fused 抽出共享 sdpa_fused_core，新增 sdpa_3d_fused 以单头无mask无causal复用行/tiled内核直写[B,T,D]；入口仅对 T>0/S>0/无需梯度/浮点dtype分流并保持dtype/device错误顺序，非浮点回退softmax拒绝、T=0/S=0/需梯度保持组合路径；7用例逐位覆盖行/tiled/F32/F64/单点/空形状/拒绝文案/梯度回退，ops457->464、native1733->1740；cmd/attnbench attn3d 4形状连续3次1.41-27.6x 0位差；docs/limits、benchmarks、roadmap Phase92、evidence s287；S287 |
| 0.1.441 | src | prefill T>1 no-grad 4-D attention 融合快路 sdpa_4d_prefill_fused：直接读Q/K/V写最终输出免逐头copy/中间张量/concat；T<=64行内核8项块+matvec_into，T>64直读K走matmul_kernel_into且每KV头只转置一次V；rank2/4浮点加性、BOOL/causal、softmax与cast逐位一致；新增8用例覆盖GQA/错误行号/梯度回退，ops449->457、全仓native1725->1733；cmd/attnbench prefill 4形状连续3次1.87-2.87x 0位差；docs/limits、benchmarks、roadmap Phase 91、evidence s286；S286 |
| 0.1.440 | src | T=1 no-grad 4-D 注意力融合解码快路 sdpa_4d_decode_fused：直接按头扫 Q/K/V 原始缓冲，单趟完成 QK 8项块点积、两次cast写回取整、float加性/BOOL掩码与causal、同序softmax、P@V 8行块并写入输出，免逐头copy/转置/中间张量/concat；训练或任一输入/浮点mask需梯度、T!=1/S==0/空BH回退原组合路径；新用例5条逐位对拍F64/F32/GQA/causal/rank2&4 BOOL/float mask与错误文案，ops 444->449、全仓 native 1720->1725；cmd/attnbench 同进程4形状连续3次22-38x 0位差；docs/limits、benchmarks、roadmap Phase 90、.csiv/evidence/s285-decode-attention-fused.md；S285 |
| 0.1.439 | src | 修复 4-D 注意力浮点掩码：rank-2 共享浮点掩码改按 add 处理（修此前被 combined_block 当 BOOL 开关误读：0 偏置被屏蔽、非零只保留不加权），rank-4 逐头浮点掩码补套 causal_only（修 causal=true 时跳过因果 blocker）；BOOL keep/block 与空行守卫、GQA 不变；新用例 4 条（ops/attention_additive_mask_sprint284_wbtest.mbt）修前 4/4 失败修后 4/4 通过，ops 440->444、全仓 native 1716->1720；docs/limits、roadmap Phase 89、.csiv/evidence/s284-attention-additive-mask.md；S284 |
| 0.1.438 | src | linear_transposed 记录路径成独立图节点：rows<=32 与 >=65 不再回退 matmul(x,w.t())，tracked_output 以 [x,weight] 为父节点，VJP 直接按 [out,in] 权重算 dX=G@W（四行共享 W 行扫描，j 递增单链逐位闭式）与 dW=Gᵀ@X（只转置输入大小 G/X 并复用 matmul_kernel 4x4 tile，非 tile 对齐按 1e-12 相对容差核对）；前向仍与旧路逐位相同；no_grad 仍是叶子，33..64 与 rows=0 保持回退；新增 5 条用例（ops 435->440、全仓 native 1711->1716）；cmd/linearbench 同进程 A/B 768x768 3 次运行：fwd+bwd rows1 2.6-3.0x、rows8 1.67-1.81x、rows32 1.10-1.17x、rows80 0.96-1.06x 大致打平，fwd rows80 1.04-1.28x；docs/benchmarks、limits、roadmap Phase 88、evidence/s283；S283 |
| 0.1.437 | src | concat 改连续块拷贝：前向与反向按 outer/inner 整块搬连续 double，四路展开块循环；与旧逐元素 coords_of+strides 实现逐位相同（mismatch 0）；新用例 4 条（ops/concat_block_copy_sprint282_wbtest.mbt），ops 431->435、全仓 native 1707->1711；cmd/concatbench 同进程 A/B hd=96,S=22 0.959-2.648->0.029-0.061 ms/call（26-44x），hd=64,S=12 0.408-0.943->0.009-0.022 ms/call（18.7-67x）；docs/benchmarks、limits、roadmap Phase 87、.csiv/evidence/s282-concat-block-copy.md；S282 |
| 0.1.436 | src | 4-D 注意力原生支持 GQA/MQA（issue #10）：scaled_dot_product_attention_4d 允许 H_kv 整除 H，第 qh 个 query 头共享第 qh/(H/H_kv) 个 KV 头（连续分组，对齐 enable_gqa）；H_kv==H 原路径不变；causal/BOOL blocker 跟随 query dtype，修 F64 query 报 DTypeMismatch f64 vs f32；新用例 3 条（与显式复制 K/V 4 头逐位相同含 causal+per-head mask、共享 KV 梯度按组累加、不整除或头数不一致拒绝与空批），全仓 native 1704->1707；docs/limits、usage 8.11、errors、roadmap Phase 86、.csiv/evidence/s281-attention-gqa.md；S281 |
| 0.1.435 | src | 大批量 prefill 免转置：linear_transposed 在无记录且 rows >= 65 时直接对 [n,k] 权重调 4x4 tiled 内核（权重行主序即 btd 布局），跳过 weight.t() 副本；1..32 仍走八输出行内核，33..64 或需记录回退（matvec 8 项重组差 1 ulp 且 wasm 64 行 0.84x）。同会话 768x768 no_grad 对 add(matmul(x,w.t()),b) 6 轮最快：native 65/96/128/256 行 1.31x/1.25x/1.13x/1.07x，wasm 1.34x/1.14x/1.09x/1.16x，max diff 0。新用例 4 条（ops/linear_tiled_rows_sprint280_wbtest.mbt）；ops 487->491、全仓 native 1700->1704；docs/limits.md、architecture、benchmarks、roadmap Phase 85、.csiv/evidence/s280-linear-tiled-rows.md；S280 |
| 0.1.434 | src | 修复 issue #6（N-G12）：`Tensor::contiguous()` 改为复用 `Tensor::copy()`，不再裸 `from_data(self.data.copy())`；保留 `requires_grad`、登记 parent、`grad_fn` 把上游梯度累加回源、保留独立缓冲，`no_grad` 下不记录。修复 `matmul(w, x.t()).transpose(0,1).contiguous()` 断图（结果从 `requires_grad=false` 恢复 true）。新用例 4 条（`ops/contiguous_grad_sprint279_wbtest.mbt`：issue #6 探针链含 `w.grad=[6,8,10,12]×3` 与 `graph_size=5`、矩形转置视图非 1 权重 `dX=[10,30,50,20,40,60]`、`no_grad` 下不记录、副本独立缓冲），ops 483 → 487、全仓 native 1696 → 1700；`docs/limits.md` 副本与链路行、`docs/roadmap.md` Phase 84、`.csiv/evidence/s279-contiguous-grad.md`；S279 |
| 0.1.433 | src | 多行解码也免转置：`linear_row_into` 改为一次八个输出行、八个独立累加器（`p` 升序单链不变，输出与 `matmul(x, w.t())` 逐位相同，最大绝对差 0），`ops.linear_transposed` 的无记录快路从仅 `rows == 1` 扩到 `1 <= rows <= 32`（`rows >= 33`、`rows == 0` 或需记录时回退保留 tape；阈值 32 因 wasm 64 行仅 0.84×、native 64 行 1.26×）。768x768 同会话探针对旧内联 `matmul(x, w.t())`：native `m=1/2/4/8/16/32` 13.7×/15.1×/5.2×/4.6×/2.2×/1.37×，wasm 4.8×/2.5×/5.6×/3.5×/1.6×/1.57×。新用例 4 条（`ops/linear_transposed_rows_sprint278_wbtest.mbt`：多行带 bias 逐位、1/32/33/64 阈值两侧逐位、`rows=4` 双操作数需梯度时 `dX`/`dW` 闭式逐位、rank-3 `[2,3,7]` 多行形状与值逐位），ops 479 → 483、全仓 native 1692 → 1696；`docs/limits.md` 解码行更新、`docs/architecture.md` 补段、`docs/benchmarks.md` 新节、`.csiv/evidence/s278-linear-rows.md`；S278 |
| 0.1.432 | src | 解码投影不再复制权重：`nn.Linear::apply` 改走新的 `ops.linear_transposed`（权重按 `[out, in]` 逐行读，不物化转置），`Tensor::t()` 的秩 2 换轴改 16x16 分块。768x768 同会话 A/B：`Linear::apply` 8.64 → 2.74 ms（记录开着）/ 9.27 → 0.266 ms（`no_grad`，34.8x），与 `matmul(x, w.t())` 逐位相同（最大绝对差 0）；`w.t()` 8.47 → 2.28 ms |
| 0.1.431 | src | 修复 0.1.430 的 CI Bench 红：PC-1 `scaling matmul, 8x flops (wasm)` 2.77 跌出承诺带 [4,12.5]（0.1.430 只提速 tiled，`64x64` 的逐行 `matvec` 分母没变）。把 `matvec_into` 八行块（`p + 8 <= kk`）与余数循环（`p < kk`）的读、`out[o_off+j]` 读改写改用 `unsafe_get`/`unsafe_set`，索引由循环条件与调用方偏移保证；数学不变、与逐项 `p` 升序求和逐位相同；同会话 A/B：wasm `[64,64]@[64,64]` 436.5 → 244.6 µs（1.78×）、`[1,768]@[768,768]` 712.5 → 428.0 µs（1.66×），native 后者 336.4 → 167.8 µs（2.00×）；PC-1 比 wasm 2.90 → 4.64（带内）、native 10.57（带内）；新用例 4 条（`[1,19]@[19,5]` 块+余数逐位、`[1,7]@[7,3]` 纯余数、`[2,1,3]@[3,4]` 批量偏移、`[3,5]@[5,2]` 多行偏移），`ops` 469 → 473、全仓 native 1679 → 1683；`docs/limits.md` §4 新行、`docs/architecture.md` 补段、`docs/benchmarks.md` 新节、`.csiv/evidence/s276-unchecked-matvec.md`；不放宽 `docs/perf-baseline.json`；S276 |
| 0.1.430 | src | tiled 内核：0.1.429 否决 8x4 加高后，本版把 5x4 / 6x4 / 8x4 放进同进程交替 A/B 复核（相对 4x4 无稳定收益，`p` 循环展开 2/4 倍亦无收益或更慢），保留 4x4；真正收益是内层访存去掉越界检查：`matmul_kernel_into` 每步 8 次读、每块 16 次写改用 `unsafe_get`/`unsafe_set`，索引由 `i + 4 <= m`、`j + 4 <= n`、`p < k` 与 `ld >= k` 保证，累加仍按 `p` 升序、整块结果逐位相同；内核级同进程 A/B 3.36–4.84 → 5.22–6.90 GFLOP/s；完整 `@ops.matmul` 六形状同会话前后 1.08–2.21×（`[256,768,768]` 115.805 → 52.461 ms、`[512,512,512]` 86.801 → 43.211 ms、`[1024,256,256]` 44.616 → 23.499 ms）；新用例 4 条（`m=68,k=5,n=8` 整块逐位相同、`m=66,k=1,n=6` 行列余数 1e-12、`[68,5]@[5,8]` 反向 dA/dB、`[2,68,5]@[5,8]` 批量偏移），`ops` 465 → 469、全仓 native 1675 → 1679；`docs/limits.md` §4 重写 tiled 天花板行、`docs/architecture.md` 两条前向路线补段、`docs/benchmarks.md` 新一节、`.csiv/evidence/s275-unchecked-tile.md`；S275 |
| 0.1.429 | src | 一版**没有性能数字**的版本：两条提速候选都被同一天的探针量成负收益。① 加高 tile（8x4，同一份循环体、先验过与 4x4 逐位相同）：`[128,784]@[784,128]` 6.21 → 5.08 ms（1.22×）、`[64,768]@[768,768]` 16.94 → 14.83（1.14×），但 `[128,768]@[768,768]` 34.16 vs 34.17 打平、`[128,128]@[128,128]`（全 L2 内）0.638 → 0.775、`[256,784]@[784,128]` 9.35 → 10.98 **反而更慢** —— 窄 `n` 赢、大 `m` 输，没有普适解，不采纳；② 权重换 `f32` 存贮（字节真减半）：八行块 `matvec` 在 `[768,768]` 上 f64 `0.210 ms`/`22.5 GB/s` vs `Array[Float]` `0.267 ms`/`8.8 GB/s`（0.79×），逐元素 `to_double()` 把省下的字节全吃回去。顺带核清上一版的口径：内核本体是 `4.1–6.6 GFLOP/s`（不是 1.8–2.6，那是内存受限形状），且 `@ops.matmul` 6.95 ms ≈ 内核 7.70 ms + 转置 0.13 ms，公开路径**没有隐藏拷贝**。于是本版改收清单最后两个 P3：`causal_mask`/`causal_forbid_mask` 的 `0` 长度从拒绝变成同形状空掩码（N-G9，负长度仍拒、消息改为 `needs non-negative lengths`）、`sort` 的 eager 一次返回 `SortResult` vs 图里 `Sort`/`Argsort` 两节点写进文档（N-G10）；`docs/limits.md` 新增 §2 掩码 0 长度、§4「tiled 内核的计算天花板」两行，`docs/errors.md` 两行同步；s253/s259 两条用例改写（不新增用例名），全仓 1674（默认）/1675（native）全绿；3 处定向破坏 3 杀、无 `PATCH-MISS`、无存活（破坏面只有两道守卫，首轮 M1 因锚点在两个函数里各出现一次报过 `PATCH-MISS`，加长后命中）；本地门禁 37/37；S274 |
| 0.1.428 | src | 「已到带宽的 82%」这句先要重算分母：同机纯 `Σ` 扫描一条累加链 16.7 GB/s、四路累加器 24.7 GB/s，0.1.425 用的分母偏小。两处改动都在这条分母下检验 —— ① `matvec_into` 改成**八行权重一组**进流水线（`out[j] += x[p]·b[p][j] + … + x[p+7]·b[p+7][j]`，每项仍按 `p` 升序加进`out[j]`，所以与逐行版**逐位相同**）：单行 11.7 GB/s → 八行 24.1 GB/s，`[1,768]@[768,768]` 0.4346 → 0.2109 ms（2.06×，22.3 GB/s = 天花板的 90%）、`[1,1024]@[1024,1024]` 0.835 → 0.403 ms；② `2 <= m <= 64` 改走**逐行 matvec**，因为 tiled 内核在 `m` 小时是固定成本主导（`m = 2` 花 4.66 ms、`m = 8` 花 5.51 ms，几乎一样，慢的是那份摊不薄的 4.7 MB 转置而不是每行的活）：`m = 2` 4.66 → 0.42 ms（11×）、`m = 4` 4.56 → 0.84、`m = 8` 5.51 → 1.73（3.2×）、`m = 16` 6.88 → 3.44、`m = 32` 10.1 → 6.85、`m = 64` 16.75 → 13.57（1.23×）、`m = 65` 仍 tiled（15.6 ms）、`m = 128` 两路打平（27.5 ms），阈值取交叉点的一半；**反向不跟着改**（`dB` 要累加 `m` 个整矩阵更新，逐行重读权重在那里是错的），批量路径同规则；7 条用例（`m = 64` 与 64 次 `[1,k]` 调用逐位相等、`m = 65` 差 < 1e-12、`k = 11` 八行块与余数与手写 `p` 升序求和逐位相等、多行双向反向取 `(2,3)/(1,-2)`、`k < 8` + `n = 1`、批量偏移、零行与 `NaN`），`ops` 395 → 402、全仓 native 1668 → 1675；10 处定向破坏 10 杀、无 `PATCH-MISS`、无存活（阈值那条杀在 `19.819 != 19.819000000000003`：两条路线真只差最后一位）；`docs/limits.md` §4 两行、`docs/architecture.md`「两条前向路线」重写；S273 |
| 0.1.427 | src | 回应收件箱 #3（N-G11）：`dtype` 是存贮位宽、不是内核位宽；新增 `ops/dtype_storage_width_sprint272_wbtest.mbt` 3 条（f32 存贮舍入、`1+2⁻²³` f64 累加探针、f32=cast(f64) 与 f64 梯度）；文档 limits/usage/architecture/dtype 注释同步；定向破坏 F32 舍入为恒等两用例红；ops 458/458、全仓 native 1668/1668；S272 |
| 0.1.426 | perf/gate + CSIV | mtest 钉三处手写入发布门：`check_release_ready.mjs` 新增 `mtestPinProblem()` + `facts.mtestPin`（`testing/moon.mod` 权威 ↔ `tools/mtest.mjs` 的 `MTEST_PIN` ↔ `docs/mtest.md`「当前 mtest 钉」行，缺常量/缺锚点/不一致各报一句；自检 good/toolsStale/docMissing）；`tools/mtest.mjs` 启动先核 `MTEST_PIN` 与 `testing/moon.mod`；实测把 `MTEST_PIN` 或 docs 行改 0.1.90 两者各 rc=1、复原 rc=0；`assets/upstream.json` 声明上游（csiv-runtime 2.9.6 `upstream watch --project .` PASS）；`.csiv/upstream/` 记录 inbox triage（open issues #3 N-G11、#2 N-G7 两条 route clarify）；修复本地 tag `v0.1.205` 撞名（fetch --tags rc=1 → 0）；bump 前 quality-only 37/37；主模块源码零改动；S271 |
| 0.1.425 | src | 解码形状的 `matmul` 不再为空转的转置付钱：`[1, K] @ [K, N]` 是解码每个 token 时每个投影的**唯一**形状，通用 tiled 内核为了两侧都顺排会先把右操作数转置成 `[N, K]` 副本（768² 权重 4.7 MB），每次调用一次，而左边只有一行、复用次数是 1，这份拷贝一次也摊不掉；`ops/matmul.mbt` 加 `matvec_into`（按 `b` 自己的行读、累加器留在一条连续输出行里、不建副本）与 `row_dots_into`（`dA = G @ Bᵀ` 的一行形式），rank-2 与批量两条路径的 `m == 1` 分支都改走它们，`m == 1` 的批量路径连 `k * n` 的 scratch 都不再分配；其余形状仍走原 tiled 内核、求和顺序不变。实测（native release，同机同会话 A/B）：`[1,768]@[768,768]` 5.85 → 0.52 ms（11.2×，9.0 GB/s，同轮纯 `Σ` 扫描同尺寸缓冲区 11.0 GB/s → 已走掉单线程流式带宽的 82%）、`[1,784]@[784,128]` 0.266 → 0.103 ms、`[1,1024]@[1024,1024]` 14.65 → 1.10 ms（13.3×），`[8,768]`/`[128,784]` 不变；7 条用例（手算值、与通用内核逐元素比对、非均匀梯度双向反向、rank-2/rank-3 右操作数各一条批量、`NaN`/零行、`k = 0` 与 `n = 1` 边界），`ops` 385 → 392、全仓 1657 → 1665（native）；9 处定向破坏 9 杀、无 `PATCH-MISS`、无存活；`docs/limits.md` §4 加「单行 matmul 是带宽受限」一行、`docs/architecture.md` 补两条路线分工；S270 |
| 0.1.424 | perf/gate | 外部测试套件的 mtest 钉 0.1.90 → 0.1.91（注册表 `build_status=success`）：升钉前先用临时钉把套件跑一遍 —— `node tools/mtest.mjs` 得 `total=28 passed=28`、manifest 指纹不变（`shape=[2, 2] lr=0.1 grad=on registered=0`），证明 0.1.90 → 0.1.91 对 MTorch 公开 API 无破坏（注册表的 success 只说明它自己能编译，不说明它认得我们）；`testing/moon.mod` + `docs/mtest.md` 五处 + `tools/mtest.mjs` 当前钉一处同步，`release-tags.md`/`roadmap.md` 的 0.1.416 记录与讲 0.1.90 编译器限制的那条注释作为历史不动；`docs/mtest.md` 新增「钉与门禁的关系」：mtest 钉是手动钉，`bump_version.mjs` 只对齐 torch 钉、`check_release_ready` 的 `testingPin` 也只看那一行，所以升级不会让门禁变红；主模块源码零改动、四目标口径不变（tensor 162 / nn 248 / ops 385 / ir 234 / 全仓 1657）；S269 |
| 0.1.423 | src | G13 + G06 一并收：参数有了**路径名字**，状态与张量有了**二进制编解码** —— 训练产物此前只有 JSON 字符串、按 `parameters()` 位置排，插一层就整体错位，真模型几十 MB 也装不下。名字放不进自由函数是结构性的：平坦的 `Array[Tensor]` 分不清两个 `Linear` 的 `weight`，只有容器知道自己拥有孩子，所以 `parameter_names` 进 `Module` trait（MoonBit trait 无默认实现，代价是 26 个实现各写一段，2 个测试替身同步补）；容器按索引与子名拼路径（`Sequential`/`ModuleList` 用 `{i}.`，`MultiheadAttention` 用 `q_proj.` 等四段，`TransformerBlock` 用 `norm1.`/`attn.`/`norm2.`/`fc1.`/`fc2.`），叶子按字段名（`Linear`/`Conv2d` 的 `weight`/`bias`、`BatchNorm*`/`LayerNorm`/`GroupNorm` 的 `weight`/`bias`、`Embedding`/`RMSNorm` 的 `weight`，无参层给空数组）；`nn/named.mbt` 三入口 —— `named_parameters` 拒绝「名字数与张量数不等」「空名」「同模块重名」三种模块侧谎言（重名会静默把同一个值写进两个槽位），`state_dict` 是同一列表的装载口径名字，`load_state_dict` **按名找槽位**（与 `parameters()` 顺序无关，倒序传入仍落在正确槽位；缺名/多名/重名/形状不符各一句，且全部判完才写——参数是活张量，半途失败会留下没人要的状态；dtype 允许不同，值走 `DType::cast_value`，判据用 1e-46：f64 正常、f32 下溢为 0）；`nn/checkpoint.mbt` 加 `save_state`/`load_state`（`mtorch-state-bin/1`：8 字节魔数 + 版本 + 条目数，逐条「名字长度 + 名字 + 载荷长度 + `Tensor::to_bytes`」，装载先完整解析并查尾字节，再走按名装载）；`tensor/binary.mbt` 给 `Tensor::to_bytes`/`from_bytes`（`mtorch-tensor-bin/1`：dtype 标签、device 标签 + 序号、rank、各维、`requires_grad`、名长度 + 名，数据一律 8 字节 f64，NaN 有效位与 `-0.0` 符号按位保留；读侧整数由 `binary_read_int` 逐字节拼 `UInt32`、double 由 `UInt64::reinterpret_as_double` 取回——`Buffer` 只写不读，而 `Bytes::to_unchecked_string` 只对来自字符串的字节安全，所以魔数按字节比较、名字走 `@utf8.decode`）；边界写进 `docs/limits.md` 四条：交付 `Bytes` 而非文件（本仓无文件 IO，落盘归调用方）、键来自 `parameter_names` 而非 `Tensor::name`、状态只含 `parameters()`（`BatchNorm` 的 running 统计不在其中，既有口径）、trait 方法无默认实现对外部实现者是破坏；用例 1642 -> 1657（tensor +6 / nn +9）；13 处定向破坏 13 杀、无等价变异（dtype 标签混用、整数读取少一字节、`numel` 从 0 起、CUDA 序号清零、`requires_grad` 读反、魔数永不比较、尾字节容忍、路径前缀被去掉、重名检查关掉、装载不转 dtype、形状检查关掉、状态版本检查关掉、尾字节检查写反）；开发期两处自然红：`for name, tensor in entries` 在元组数组上绑的是下标（要 `entry.0`/`entry.1`），`DType` 没有 `Debug` 实现（断言改写 `.to_str()`）；S268 |
| 0.1.422 | src | `ir.OpKind` 59 -> 61：`Cumsum` / `OneHot` 进词汇表 —— 两个算子都只有一个操作数，所以轴与类数只能走属性（attr 0，默认 `-1` / 必填）；`cumsum` 形状恒等（只判轴存在），rank 0 先单独拒一句`cumsum needs at least one axis`（`dim_of` 在 rank 0 上只会说「dimension … out of range for rank 0」，读起来像轴号写错）；`one_hot` 输出 = 输入 shape `++ [num_classes]`，是继 `gather` 之后第二个「输出秩 ≠ 输入秩」的节点，`num_classes < 1` 与 `ops.one_hot` 同句拒绝；下标**值**形状推断看不见，越界（`IndexOutOfBounds`）与浮点下标（`DTypeMismatch`）都只在执行时报，用例两处都钉住；两项都算 wasm 子集**内**（`cumsum` 是有序加法扫描、`one_hot` 是数据移动，不需要新 kernel）→ wasm 声明 50 -> 52、排除仍 9；两处硬编码计数（`ir/wasm_subset_wbtest.mbt` 的`claimed`、`ir/backend_contract_sprint15_wbtest.mbt` 的测试名与三条断言）随扩容同步改，穷举清单 `every_op()` 与拼写清单`sprint29_all_ops()` 各加两条；`ir` 232 -> 234、全仓 1640 -> 1642（native 目标 1643）、`ops` 99 不变；10 处定向破坏 9 杀 + 1 等价变异（`shape_infer` 里把 `cumsum` 的默认轴 fallback `-1` 改成 `0`：形状恒等所以推断结果不变，执行侧自读 `-1.0`，rank 1/2 上两个值都合法 —— 这条 fallback 只参与范围检查）；`Nonzero` 因需「属性给上界 + 运行期裁」留 0.1.423；G12 第六切片，S267 |
| 0.1.421 | src | `ops.conv1d` 与 `ops.group_norm`（G11 收口：`norm` / `conv1d` / `group_norm` 三项全部落地）：`conv1d` 是组合实现 —— `L` 轴先 `pad`、再看作 `[N,C,1,L']` 交给 `conv2d`（`padding = 0`），因为 `conv2d` 的 `padding` 对 `H`/`W` 同时生效，透传会把唯一的行撑成 `2p+1`（判据：`padding = 2` 时形状 `[1,1,7]`、首元素 `-1`）；反向即「裁剪 + 卷积反向」，补出来的位置无梯度（`padding = 1` 时 `dX = [1,0,0,0,-1]`、`dW = [10,15,14]`）；`group_norm` 是组合实现 —— `[N*G, (C/G)*rest]` 上逐行归一化 + 仿射摊成 `[1,C,1,...]`（`gamma` 按 `[C]` 广播在 rank 3 报错、rank 2 恰好算对，所以判据同时给 rank 3 的三格手算值与「rank 2 + G=1 与 layer_norm 逐元素一致」的交叉判据）；`dGamma` 是逐通道 `Σ normed`（`c2 = -1.6329…` / `c3 = +1.6329…`，只有组级别相消），`dB` 每通道 `= 2`，组内 `grad_x` 之和 `~0`；拒绝面各报自己的名字（`conv1d` 五句、`group_norm` 六句，含空集拒绝）；`ops` 97 -> 99 个公开函数、376 -> 385 条用例、全仓 1631 -> 1640；图词汇表 59 / wasm 50 不变（两项未进 `ir`）；13 处定向破坏 13 杀（M10 首轮 PATCH-MISS 是锚点撞上 `layer_norm` 的同名行，换锚后 3 红；M3 杀掉的是「措辞」而非「守卫」——`conv2d` 自己也会拒，这条守卫存在的意义是调用方看到 `conv1d` 而不是被委托的那一层）；G11 收口，S266 |
| 0.1.420 | src | `ops.norm` 沿一个轴的 p-范数（`p = 1` / `2` / `+inf` / 任意有限 `p > 1`，可反传；`dim` 支持负轴、`keepdim` 保槽）：`p = 2` 走 `sqrt`，`norm([3,4])` **逐位**等于 `5.0`；全零行梯度 `0`（组合式 `sqrt(sum(x*x))` 在那儿给 `0/0 = NaN`，那个 NaN 会被 `clip_grad_norm` 摊到每个参数上）；`p = inf` 的平局对半分（与 `maximum` / `minimum` 同一条规矩，不给第一个最大值全拿）；含 NaN 的行前向 NaN、梯度 0，`p = inf` 也不把 NaN 咽成有限的最大值；`p < 1`（含 `p = 0` 与 `-inf`）与 `p = NaN` 具名拒绝，`p = inf` 空轴拒绝、有限 `p` 空轴给 `0`；`ops` 96 -> 97 个公开函数、369 -> 376 条用例、全仓 1624 -> 1631；图词汇表 59 / wasm 50 不变；13 处定向破坏 12 杀 + 1 等价变异（`sqrt` 换 `pow(s,0.5)` 在 wasm 上同样精确 5.0，换成 `exp(0.5 ln s)` 立刻 3 红——判据抓的是组合式实现）；G11 `norm`，S265 |
| 0.1.419 | src | `ops` 补六个一元算子（G11 第一批）：`floor` / `ceil`（NaN 与 ±inf 穿出）、`round`（**半到偶**：`0.5→0`、`2.5→2`、`-2.5→-2`，与 `torch.round` 一致；用例同时断言 `@math.round(2.5)==3` 以示两条口径不同）、`sin` / `cos`（弧度，kernel 按目标分派：native `libm`、wasm/js `numerics` turns 版）、`erf`（A&S 7.1.26，`1.5e-7` 绝对误差，`erf(0)` 与 `±inf` 单列取真值，梯度 `2/sqrt(π) e^{-x²}`）；三个舍入算子的梯度为 0（分段常数）；`ops` 90 -> 96 个公开函数、362 -> 369 条用例、全仓 1617 -> 1624；图词汇表 59 / wasm 50 不变；11 处定向破坏 10 杀（默认目标）+ M11 只在 `--target native` 上红（native kernel 分支在 wasm 目标被编译掉，这一条正是「定向破坏要看目标」的实例）；G11 第一批，S264 |
| 0.1.418 | perf/gate | 嵌套模块 testing/ 进版本与门禁：`bump_version.mjs` 第五处目标（`testing/moon.mod` 的 `walkzzz/torch@x.y.z` 钉，mtest 钉不动；自检 `allFive`/`testingOk`）；`check_release_ready.mjs` 新增 `testingPinProblem()` + `facts.testingPin`（钉过期报 `钉的 walkzzz/torch@0.1.416 与 moon.mod 0.1.417 不一致`、缺钉报缺少、无 testing/ 的发布包记 present:false 跳过；自检三态）；`check_probe_tests.mjs` DIRS 加 `testing`（481 文件 / 1545 条 test / problems []）；ci.yml 的 mtest 作业加 `testing/` 下 `moon fmt --check`；docs/ci.md、docs/mtest.md 同步；bump 前 quality-only 37/37；主模块源码零改动；S264 |
| 0.1.417 | src | `ir.OpKind::IndexSelect`（拼写 `index_select`、arity 2、attr 0 = 轴）进图：形状规则把被选轴替换成索引长度（`[2,3]` 轴 1 配长度 4 → `[2,4]`）、负轴走 `dim_of` 既有口径、rank-0 数据与 rank-2 索引各拒一句、索引**值**只在执行时判（`IndexOutOfBounds: index_select index 5 outside [0, 2) on axis 1`）；执行侧直接调 `ops.index_select`，图上与 eager 逐位相同；`Nonzero` 仍留 eager（输出宽度由数据决定，节点形状必须在前进前声明）；`ir` 226 -> 232、全仓 1617（`ops` 362 不变）；图词汇表 58 -> 59、wasm 声明 49 -> 50、排除仍 9；11 处定向破坏 9 杀 + 1 编译期拒 + 1 判为等价变异（`index.length() - 1 == 0`，因为秩≠1 已在上句被拒）；G12 第五切片，S263 |
| 0.1.416 | perf/gate | 接入 walkzzz/mtest@0.1.90 为外部测试套件：`testing/` 独立模块 `walkzzz/torch.testing`（28 条表驱动用例 + manifest 指纹），`tools/mtest.mjs` 经临时 `moon.work` 联本地主模块并在 `testing/` 跑 native（跑完必删，`.gitignore` 兜底）；`run_registry` 失败不抛异常，`summary.total==28` 与 `summary.failed==0` 双断言映射成红；`ci.yml` 新增 `mtest` 作业（needs: quality），`docs/mtest.md` + README/docs/ci.md/roadmap/CHANGELOG 同步；主模块 `moon.mod` 零改动、四目标口径不变；根 `moon test --target native` 1612/1612；S262 |
| 0.1.415 | src | `ops` 新增 `nonzero`（`[count, rank]` 的 I32 坐标，NaN 计为非零、`-0.0` 计为零）、`argwhere`（同一判据的第二个名字，用例逐位钉住）、`nonzero_indices`（1-D 或 `[n, 1]` 单列）、`index_select(t, dim, indices)`（任意轴、负下标、重复下标在反向累加）；`ops` 353 -> 362、全仓 1602 -> 1611；图词汇表 58 与 wasm 49/58 不变；14 处定向破坏 13 杀 + 1 判为等价变异（本仓 permute/narrow/expand 全部物化，strides 恒连续）；N-G9（0 长度因果掩码由调用方短路）与 N-G10（eager sort 一次给两样、IR 是 Sort/Argsort 两节点）写进 docs/limits.md；N-G6，S261 |
| 0.1.414 | src | `ops` 新增 `maximum` / `minimum`（NumPy 广播，平局梯度各 0.5、`NaN` 向值传播）、`cumsum(t, dim=-1)`（反向是后缀和，不是又一遍前缀和）、`one_hot(t, num_classes)`（整数下标、浮点 dtype 整张拒、越界先判再转）；删掉 `one_hot` 里装不响的整性守卫（`I32` 构造期已截断）；`ops` 348 -> 353、全仓 1597 -> 1602；图词汇表 58 与 wasm 49/58 不变；12 处定向破坏 12 杀（M10 首轮等价变异：换成 `[2,1]/4` 的数据后转红）；G11 剩余，S260 |
| 0.1.413 | src | `ops` 新增 `sub_scalar`（与 `add_scalar` 对称、梯度 1.0）与 `causal_forbid_mask`（极性互补于 `causal_mask`，`j > i + offset` 即屏蔽）；布尔算术从静默钳位改为九个入口具名拒绝（`add`/`sub`/`mul`/`div`/`neg`/三标量/`sub_scalar`），消息逐字、前缀是调用名，五个数学一元核共用 `arithmetic`；判据钉住「逐格互补」「`offset = s - 1` 全可见」「`to_dtype(f32)` 后 `add` 得 `[2,0]`」；图词汇表 58 与 wasm 49/58 不变；全仓 1592 -> 1597（`ops` 343 -> 348）；N-G1 / N-G2 / N-G4，S259 |
| 0.1.412 | src | `ops` 新增四个比较内核 `less` / `greater` / `less_equal` / `greater_equal`（与 `equal_mask` 共用一次广播遍历 `cmp_mask`，输出仍 F32 的 0/1、不带梯度）；`ir.OpKind` 54 -> 58，arity 2 + 逐元素 + 广播形状；wasm 声明 49/58、排除仍 9；判据钉住「`<=`/`>=` 不是取反」与「NaN 四向归零」（`!greater_equal` 与 `<` 在 NaN 上分道）；`ir` 226、全仓 1592（`ops` 343）；10 处定向破坏 10 杀；G12 第四切片，S258 |
| 0.1.411 | src | `ir.OpKind` 51 -> 54：`Sort` / `Argsort` / `EqualMask` 进词汇表（`ops.sort` 的 values 半边与 indices 半边拆成两个节点——图节点只有一个输出槽；轴走属性 0 默认 -1、`descending` 走属性 1；`equal_mask` 取广播形状且保持 F32）；wasm 声明 45/54、排除 7 -> 9（`sort`/`argsort` 缺一趟稳定比较扫描，共用一句理由）；`ir` 225、全仓 1587；G12 第三切片，S257 |
| 0.1.410 | src | `ir.OpKind` 46 -> 51：`Gelu` / `LeakyRelu` / `LogSoftmax` / `Tril` / `IndexAdd` 进词汇表（斜率 / 轴 / `diagonal` 走属性，`IndexAdd` 吃三操作数且形状规则与 eager 逐字一致——只有被散射那一轴允许不同）；wasm 声明 44/51、排除仍 7；`ir` 224、全仓 1586；10 处定向破坏 9 杀 + 1 处证为等价（推断侧默认轴的 fallback 只在范围检查里出现，两个取值都在合法区间内）；G12 第二切片，S256 |
| 0.1.409 | src | `ir.OpKind` 40 -> 46：`Exp` / `Log` / `Abs` / `Sqrt` / `MaskedFill` / `Repeat` 进词汇表（`to_str` / `parse` / `arity` / `is_elementwise` / `is_compute_heavy` 五个投影 + 三张穷举清单同步），`Repeat` 计数右对齐且短/负/超限三条具名拒绝、`MaskedFill` 填充值走 attr 0 且掩码按广播形状；wasm 声明 39/46、排除仍 7；`ir` 223、全仓 1585；9 处定向破坏 9 杀（G12 第一切片，S255，下游解码图） |
| 0.1.408 | src | `ops.matmul` 接受 rank>2（末两轴收缩、左边是批、rank-2 按批复用、批维按积比对）+ `ops.linear` 随之接受高维；反向逐批、广播权重 `dW` 为各批之和；`Tensor::from_data_unchecked` 去掉长度校验（签名不带 raise）；S254，下游 ②④ |
| 0.1.407 | src | `ops.index_add` 行散射 + `tril_mask` / `causal_mask` 布尔因果掩码（S253，下游 ①②③ 的一部分） |
| 0.1.406 | src | S252 G10 收口：采样——`top_k_mask` / `top_p_mask`（被排除位置为 `-inf`，`top_k` 并列不砍、`top_p` 至少留一个）+ `sample_ids`（温度 + 掩码 + Gumbel-max，绕开缺失的 `cumsum`）+ `sample_greedy`；用例只用显式 seed，不碰全局流；9 处定向破坏 7 杀 + 2 处证为等价（初始 keep 值在可达状态上不可区分、Gumbel 取号相反因差分布对称而分布相同）；全仓 1568 |
| 0.1.405 | src | S251 G10 第三条：分组查询注意力——`new_grouped(embed_dim, heads, kv_heads, seed?)`，k/v 投影收窄到 `kv_heads*head_dim`，`expand_kv_heads` 拆轴重复得到连续映射（`@ops.repeat` 直接对 head 轴是平铺），缓存存未展开的 k/v；判据「`kv_heads==heads` 逐位不变」「逐头对拍连续映射」「GQA 下解码恒等式」，8 处定向破坏全杀；全仓 1554 |
| 0.1.404 | src | S250 G10 后半之一：`nn.KVCache`（`[B,H,S,Dh]` 追加、形状/批次/几何守卫、空缓存拒绝读）+ `MultiheadAttention::apply_cached`（跨越缓存边界的因果对齐、`keep` 掩码跨 `past+T`）；判据是「逐 token 解码 == 整段 causal 前向」，8 处定向破坏全杀；全仓 1548 |
| 0.1.403 | src | S249 G10 前半：`RMSNorm`（无均值减法，常值行归一化到 1）、`rope_theta`/`rope_table`/`apply_rope`（半轴分块、`offset` 续写，判据是相对位置）、`MultiheadAttention` 接受任意 `B` 并支持 `mask?`/`causal?`（掩码转 `sdpa_4d`，两者合取）；投影改 `reshape`+`permute`；两条钉旧契约的老测试反转；全仓 1543 |
| 0.1.402 | src | S248 G11 后半：`repeat` / `expand`、按轴 `topk`、`sort` 输出偏移 |
| 0.1.401 | src | G11 前半：where_（select 同义，where 是保留字）/ zeros_like / ones_like / full_like / masked_select / sort / argsort（通用轴、稳定、NaN 当最大、反向按记录下标）/ chunk（上取整，不丢尾巴）/ split；掩码 dtype 放宽到 BOOL（I32 掩码仍拒）；全仓 1522 |
| 0.1.400 | src | G08 收尾：五个损失支持 reduction=mean/sum/none（none 返回未归约张量、反向逐项缩放、ignore_index 位置为 0.0；拼错取值抛 InvalidArgument）；G30：manual_seed / seed_state / set_seed_state / clear_seed（全局流每次抽样前进一格，键由两个 16 字节字段拼成、单射）；全仓 1507 |
| 0.1.399 | src | 序列化读侧补 f64 与 cuda/npu 序数（含溢界前置判定）；to() 对无后端设备抛 BackendUnsupported；新增 Tensor::to_dtype；全仓 1490 |
| 0.1.398 | src | backward 拒绝建图后被原地改写的父张量（写计数器 + 建图快照 + mark_modified）；Embedding/embedding_gather 支持 padding_idx；全仓 1478 |
| 0.1.397 | src | 同一张图重复 backward 不再乘性放大（只清非叶子缓冲，叶子照旧累加）；TorchError 补 Show + to_string，通用 catch 不再丢原因；cross_entropy / nll_loss 支持 ignore_index（默认 -100，均值除以存活样本）；全仓 1464 |
| 0.1.396 | src | attention: 4-D scaled_dot_product_attention_4d（BOOL/浮点掩码 + causal + scale），合取叠加与空行守卫（G-06） |
| 0.1.395 | 2026-12-28 | autograd: 非标量 backward() 拒绝静默播种 ones（G-38），新增 backward_with(seed) 明示任意输出的 VJP（吸收 G-12） |
| 0.1.394 | 2026-12-28 | 新增 F64 dtype（cast_value 恒等），G-37 |
| 0.1.393 | src | `ir/prune` 与 `dead_node_count` 的重复 DFS 抽成 `live_nodes`；新增两函数一致性用例（2 条）；全仓 1436（native），库包 98.92% |
| 0.1.392 | 2026-12-28 | format_latency 首次被调用、容差预算的等号（自校准构造）、plateau 驱动的 seed 合成量；三格判等价；全仓 1434（native） |
| 0.1.391 | 2026-12-28 | 折角的对称点（fastmath 判等价）、rmsprop 的 alpha 下界与 eps 符号、sysinfo 整包首条用例；全仓 1430（native） |
| 0.1.390 | 2026-12-28 | einsum 字母端点与零维标签、子层种子闭式判据；dropout:56 判等价；全仓 1427 |
| 0.1.389 | 2026-12-28 | 「恰好一格」第六次：prune 首节点 / model 权重槽上界 / audit 节点 id 上界，六个新用例；prune:60 :78 判等价；全仓 1424 |
| 0.1.388 | 2026-12-28 | GRU 前向首次被「算对」：手写参考实现逐元素对（nn 194→196）；ops/conv 四条 survivor 的等价论证从「不可达」重写为可复核理由 |
| 0.1.387 | 2026-12-28 | 容差预算的等值点：Tolerance::allows 的 diff == atol + rtol*|expected| 首次被构造（两侧 + 越界一格 + 预算按 expected 算）；ops/exp_kernel 零候选判 insufficient-data |
| 0.1.386 | 2026-12-28 | 参数守卫的层与 split 方向：evaluate 三句文案首钉、regress_validated 的 every 与 split 方向，五条破坏全点名；seed 派生判 insufficient-observation |
| 0.1.385 | 2026-12-28 | Confusion 两轴边界（列越界静默读邻居）+ fit_validated 的 every：confusion 25/28 → 28/28、validate 6/7 → 7/7 |
| 0.1.384 | 2026-12-28 | 洗牌 golden：LCG 常数从未被取值断言过（batching 9/10 → 10/10，MS 1.0） |
| 0.1.383 | 2026-12-28 | 图层的三条上界守卫：边界 idx==limit 从未被构造（graph 7/12 → 10/10 valid，MS 1.0） |
| 0.1.382 | 2026-12-28 | Adam 的 beta 守卫下界：beta=0 这个合法端点从未被构造过（adam 14/16 → 16/16） |
| 0.1.381 | 2026-12-28 | l2_distance 的减号（sprint36 只用零向量验过）：tensor 15/16 → 16/16 |
| 0.1.380 | 2026-12-27 | topk 行基址（前向+反向两份）：28/30 → 30/30 |
| 0.1.379 | 2026-12-27 | batch_norm 仿射项与 gamma/beta 梯度：norm 38/41 → 41/41 |
| 0.1.378 | 2026-12-27 | log_softmax 非末轴记账 + gelu 奇次项：activation 49/53 → 53/53 |
| 0.1.377 | 2026-12-27 | S224：扫 tensor/view(35)、ops/reduce(16)、ops/elementwise(18)、tensor/create(11) 共 80 个候选；transpose 的 a0==rank 格子从未验过（放宽即越界 panic），补三条越界组合钉同一句文案，修后 view 35/35 MS 1.0 |
| 0.1.376 | 2026-12-27 | S223：ops/conv 首扫 91 个候选 12 个存活，全落在「通道/样本/窗口行列 = 1」的角；补 conv2d 多通道与 batch backward、max_pool2d NaN 兜底取址判据（87/91 killed，MS 0.956） |
| 0.1.375 | 2026-12-27 | S222：optim 包首扫；sgd 的 norm + 1e-6 亚 eps 区间反向放大（20/20 killed），scheduler 两条判等价 |
| 0.1.374 | 2026-12-27 | S221：ir/shape_infer.mbt 四条守卫边界（stack 轴插入 / gather 非轴越界 / conv2d numel 连乘 / dim_of 轴上界），68 候选 67 killed，MS 0.9853 |
| 0.1.373 | src | \scatter_add\ 的索引守卫 \idx >= last\ 只被「远远越界」试过（测的是 5 而 last=3）：改成 \>\ 后全套仍绿，而 \idx == last\ 会把更新写进下一行首元素——静默串行。新增三侧钉住的用例（\idx==last\ 被拒并点名 \[0,last)\、\idx==-1\ 被拒且输入未变、\idx==last-1\ 合法并落在每行最后一列）；三处定向破坏全红、还原 SHA256 一致、\MS 0.875 → 1.0\；ops 261→263、全仓 1379/1379 |
| 0.1.372 | src | \insum_is_label\ 的合法字母区间四个端点（\A\/\Z\/\\/\z\）从未被任何 spec 走过：任一端改严格不等后全套仍绿，合法 spec 会被判「不是 ASCII 字母」。新增两侧都钉的用例（四角可用、四邻居 \@\64/\[\91/\\\ 96/\{\123 仍被拒并点名字符）；五处定向破坏全红、还原 SHA256 一致、\MS 0.97 → 1.0\（33 个候选全部采样）；同批 history 12/12、topk 9/9，ops 259→261、全仓 1377/1377 |
| 0.1.371 | src | \Conv2d::new\ 的 \an_out = out_channels * k * k\ 被换成整数除后全套仍绿——默认初始化只读 \an_in\，\an_out\ 只在 xavier 的 \sqrt(6/(fan_in+fan_out))\ 里出场，而 Conv2d 用例从没传过 \init~\。新增逐位比对用例（同种子同形状：建层权重 vs 显式 \an_in=18 / fan_out=54\ 的 xavier 张量）+ \an_out=0\ 非零对照；两处定向破坏都红，\MS 0.5 → 1.0\（smallSample）；同批 transformer 2/2、attention 6/6 均 1.0，1375/1375 |
| 0.1.370 | src | \LSTMCell\ 的门序契约（\[i; f; g; o]\ 摞在 \4*hidden\ 行里，切片靠 \2 * hidden\ / \3 * hidden\）没有数值判据：换成整数除后 193 条 nn 用例仍绿，\MS 0.5\。新增两条解析值探针（权重清零 + 单行 100/200，借 \sigmoid(200)==1\、\	anh(100)==1\ 让四门 \(c,h)\ 两两可分）；第一版只走输入通路停在 0.75，补 \h_proj\ + \prev_h=1\ 后 8/8 killed，四处定向破坏逐个变红，1374/1374 |
| 0.1.369 | src | \Dropout\ 的 key 选择 \seed >= 0\：改成 \>\ 后 191 条 nn 用例全绿，因为既有种子用例只用 3/4/9，闭区间下界 0 一次没被构造；\seed=0\ 掉进 \-1 - fresh_id()\ 派生支，可重建模型静默消失。新增 \seed=0\ 两次逐位复现 + 与无种子十次里至少九次不同；定向破坏 rc=2 并点名 \seed=0\，MS 0.6→0.8（第 56 行 \draw >= p\ 判等价变异体），1372/1372 |
| 0.1.368 | src | 日程器 `epoch <= 0` 的早退只活在注释里：变异成 `<` 后 `CosineAnnealingLR` 的 `lr(0)` 走公式得 `min_lr + (base - min_lr)`，在部分参数上比 `base` 差 1 ulp（实测 0.11990451093250681 vs 0.1199045109325068），而无断言看得见；`ExponentialLR` 同一变异是等价变异体（`pow(g,0)==1.0`），已判并写进文件头。新增两组 1-ulp 对 + 负 epoch + 「过了 0 必须衰减」；定向破坏打出实数，MS 0.75→0.875，1370/1370 |
| 0.1.367 | src | 变异得分的口径决定结论：同一个 `tensor/view.mbt:277` 的 `*`→`/`，`-p tensor` 报 `MS 0.875`（survivor 的两条断言其实在 ops 包），`-p ops` 报 `MS 0.625`（survivor 全落在包内路径），两个数字都不属于这个文件。torch 只补行数不等的块（`[2,2]` 与 `[1,2]`，既有两条块首轴都是 1 或 1 维）；口径修在 skill 1.49.0：`变异.py` 自报 `scope`（package/consumers/restricted/hint）+ 规则 12 ⑥，`--selftest` 五条含负向验证。1369/1369，门禁 37/37 |
| 0.1.366 | src | `core.numel` 的上限判据在边界处没有断言：把累加器的 `n <= numel_limit` 改成 `<` 曾全套 1368 条仍绿，`[2147483647, 2]` 会返回合法样的 2147483647（形状要两倍元素数）。新增 3 例（上限本身合法/部分积恰落上限后必须再乘/0 轴优先），定向破坏后新用例红、还原 SHA256 一致，同 seed 变异复跑 MS 0.875→1.0；库代码零改动 |
| 0.1.365 | perf/gate | `check_errors` 反向核对改按 `raise` **语句**判（此前只认以 raise 开头的新增行，改消息字面量等于没改，0.1.364 实测 `checked=0`）：语句可从上下文行开始、按括号平衡（先剥字符串）收集，diff 取 `--unified=3`；自检新增三条探针 + 真文件负向验证。门禁仍 37/37，测试基线不变 |
| 0.1.364 | src | `narrow` 的上界在 Int32 里回绕（`start=2^31-1`、`length=1` 上界成 -2^31），两侧抄同一句因而一起放行，执行侧越界读是 panic 而非 TorchError；两侧改 Int64，消息里的 {end} 是真值；ir 205、ops 258、全仓 1365。另记：check_errors 反向核对该轮 checked=0（消息改动但 raise 行未动） |
| 0.1.363 | src | `pad` 的单轴上限在推断侧补齐：`out[axis] + left + right` 的 Int32 加法抬到 Int64、越 cap 即拒，文案取执行侧原句（此前推断侧「接受」并返回负数轴长 `[1,1,-2147483648]`，下游 numel 为负、报错与真实原因无关）；三例 + 合法对照，1362/1362。多轴乘积越限仍由执行侧 tracked_output 拒 |
| 0.1.362 | src | conv2d 的拒绝面两侧统一：补 `padding < 0`（此前 `padding=-1` 让装载校验算出合法 oh=2 放行、执行才拒）；输出尺寸算术抬到 Int64 并逐步乘越限即停（`padding=2^30` 原先把原因掉包成 window larger）；四句文案与错误类型对齐执行侧；新用例只断言「两侧同一句话」，1359/1359 |
| 0.1.361 | perf/gate | 第十六道门 attr-int-reads-gate@1：R1 判 `ir/` 生产代码里的 `attr(...).to_int()` 与 `attrs[...].to_int()`（逐处点名行号），R2 判共享家 `ir/attr.mbt` 三个函数齐不齐；刻意不判「所有 to_int」（keepdim / largest 是布尔语义）；自检 7 条样本恰好抓 3 条，注释先剥再判；负向验证改回一处裸读即红并点名 shape_infer.mbt:254；门禁 35 -> 37 步 |
| 0.1.360 | src | 同一判据两张表：`ir/shape_infer.mbt` 九处属性读取仍是裸 `to_int()`，`max_pool2d kernel=2.5` 装载即过、执行才拒；`reshape` 目标 2.5 被截成 2 后报成「元素数不对」。判据移到 `ir/attr.mbt` 由执行与推断共用，`dim_of` 加 `what` 且与执行侧逐字一致，`permute` 判定次序一并对齐（先数轴再判整数）；测试只断言两侧是同一句话；1356/1356 |
| 0.1.359 | perf/gate | roadmap 的设计过程缺 145 个版本（0.1.52-0.1.147 与 0.1.310-0.1.358），而全仓没有一道门看得见这件事。补 Phase 0.5（96 版）、Phase 7-10（49 版）与附录 A 版本索引（73 版），并新增 roadmap-versions-gate@1：V1「CHANGELOG 有块而 roadmap 无出处」逐版点名、V2「顶部版本号不等于最新块」直接红；门禁 33 -> 35 步 |
| 0.1.358 | src | `topk` 与 `row_topk` 对 NaN 的判定不一致且都不可用（插入排序把 NaN 推到中间；`row_topk` 只在第 0 列让 NaN 赢）。统一为「NaN 是最大值」，与 `max`/`argmax` 同口径；`docs/limits.md` 那行「按索引顺序退化」按实测重写 |
| 0.1.357 | src | 删掉 `train/probe_s188_control_wbtest.mbt`（只 println、零断言，躺了十三个版本，把测试总数抬高 1）；新增 probe-tests-gate@1 判「打印了且无断言」，刻意放过 check_grad/fail(/构造不 raise 三类正当写法（实测 14 处）；接入 CI 与本地镜像 |
| 0.1.356 | src | LSTMCell/GRUCell 的默认种子也是常数（401/407，S199 那族漏掉的两处）；新增 seed-defaults-gate@1 扫「if seed < 0 { 整数 }」并接入 CI（首接被三条元门禁拦下后补齐登记） |
| 0.1.355 | src | 复合层用固定常数当默认种子（MHA 211 / TransformerBlock 307）：两个默认注意力逐位相同、seed=211 是隐藏别名、base+2/4/6 在顶端回绕让三个子层同流；改为 fresh_id 锚点 + Int64 取模派生，三条用例先验能失败 |
| 0.1.354 | src | 偏置种子派生的边界：seed + 1 在 Int32::max 回绕成负数落进「不复现」哨兵，Linear/Conv2d 的 bias 与未播种流逐位相同而 weight 跟着种子；改由 bias_seed_of 在 Int64 派生，两条测试先验过能失败 |
| 0.1.353 | perf/gate | limits-gate@2：标「已消除」的行必须写清删除版本（0.1.xxx），把「分支曾经在、何时不在」变成可机读记录；同轮核完第 111/112 行并改正（S185 删的两条仍写着「不可达」） |
| 0.1.352 | src | equal_mask 的防御 catch 从 "unreachable" 换成带元素数与内层原因的文案并登记进错误表；limits.md 三条腐化校正：pool 与 conv 的输出下界在 S182 已删（仍写「保留为自证」）、初始化器 None 分支的不可达理由误写成「Init 只有三种取值」（实际 7 个变体） |
| 0.1.351 | perf/gate | 修正已知边界登记表两处腐化：broadcast_index_map 的零 stride 分支在 0.1.345 已删但账本仍写「保留为除零防护」，clip_grad_norm_per_param 的同一处 None 分支被两个 sprint 各记一次（已合并） |
| 0.1.350 | src | 说清 fit(seed) 的管辖范围（批序，不进模型）：含无种子 Dropout 的模型两次运行权重分叉，带种子则逐位重放；fit 文档、usage、limits 同步，两半都有用例钉住 |
| 0.1.349 | src | Dropout 每实例派生独立随机流（new(p, seed) 与 Linear::new 同约定）：修掉两层 dropout 遮罩逐位相同、正则化退化成一层跑两遍；@tensor.seed_bytes 提升为 pub |
| 0.1.348 | src | seed_bytes 不再折叠 seed % 1e8：整型 seed 写入 32 字节密钥，消除 1 与 100000001 的同流碰撞；补零 clamp 与 mut pad 一并删除 |
| 0.1.347 | src | gradcheck: assert_op_checks split out; the failure path runs for the first time |
| 0.1.346 | src | fit_validated_accum's three slicing refusals pinned, the last copy of that family |
| 0.1.345 | src | the dead stride-zero arm in broadcast index mapping deleted in its second location too |
| 0.1.344 | src | Optimizer/OptimizerState/LrSchedule opened; a custom optimizer is proven to drive fit |
| 0.1.343 | src | Module trait opened to other packages; confusion_matrix refuses a class count that changes between batches |
| 0.1.342 | src | einsum's six refusals pinned; the diagonal branch and label_in's hit arm reached by one spec |
| 0.1.341 | src | 删 ir/shape_infer 两处死 pool 守卫（S182 只修了 ops 侧）；infer_shapes 索引边界写明为何保留 |
| 0.1.340 | src | fingerprint 字段存在但非数字时改为拒绝（原为静默跳过，一行字符串即可关掉重排检测）；删字段的边界写入 errors.md |
| 0.1.339 | src | 模型文档的 graph.inputs 与图文档共用一份解析器（input_shapes_of），删四条从未可达的消息 |
| 0.1.338 | src | 删三处死守卫（同一句报两遍）；补 max_pool2d / mse_accum / ir 入口同族漏测 |
| 0.1.337 | src | 补测试：conv2d / avg_pool2d 九条拒绝语句此前零覆盖（覆盖率实证），改反比较全绿；三处故意不可达已写入文件头；1299/1299，无实现改动 |
| 0.1.336 | src | 张量文档追加位置加权 fingerprint：checksum 是求和，重排与等和替换都不改和因而全瞎；字段存在才判，旧文档仍可读；4 条回归，1296/1296 |
| 0.1.335 | src | 张量文档 data 项必须是该 dtype 装得下的值：i32/i64 小数与 bool 非 0/1 被 cast_value 静默改写而 checksum（求和）看不见；4 条回归，1292/1292 |
| 0.1.334 | src | 张量文档 shape 项必须是整数：小数截断后与 data 长度吻合、checksum 又只看 data，两条防线都绕开；3 条回归，1288/1288 |
| 0.1.333 | src | count_fits_int32 补整数性：小数计数器不再被 to_int() 静默截断（optim steps / train step·epoch / plateau 四计数器）；判据表 + 2 条端到端，1285/1285 |
| 0.1.332 | src | plateau 四个计数器只判 x < 0：饱和的 bad 让续训第一个坏 epoch 就降到 min_lr，饱和的 cooldown_left/reductions 让之后永不降档；判据上界抽成 core 的 count_fits_int32（第三次同形状，前两处 0.1.330 / 0.1.331） |
| 0.1.331 | src | peek_in 的两个计数器只判 x < 0.0：+inf 与任何超 2^31 的有限数都被 to_int() 饱和成 2147483647，续训位置与所有调度器曲线静默错位；改成 0 <= x < 2^31 |
| 0.1.330 | src | 恢复路径判二阶矩符号（Adam 的 v 与 RMSprop 的 square_avg 共用一句，负 v 让 sqrt 变 NaN、一步写坏参数）+ steps 加 2^31 上界（inf.to_int() 饱和成 2147483647）；非有限矩仍可读，S64 的规格不变 |
| 0.1.329 | src | 学习率恢复路径与七个入口补判据：load_state_json 直接赋值 lr 绕过 require_close（-0.5 反着走、0.0 冻死、+inf 变 -Infinity），且 !(lr > 0.0) 放过 +inf；0.0 仍放行因为 cosine 的 min_lr=0 是合法终点 |
| 0.1.328 | src | SGD::new 补 weight_decay 判据（Adam/AdamW/RMSprop 早就有）：负值等于把权重推向增长，实测 1.0 一步变 1.5 |
| 0.1.327 | src | 被委托的判据归责回到调用者：TransformerBlock 补 embed_dim / heads（ffn 宽度默认 0 曾先命中），BatchNorm1d 补自己的 num_features |
| 0.1.326 | src | 占权重的层在构造期判尺寸：Conv2d 五个参数、Linear 两个、BatchNorm2d num_features、MHA embed_dim（kernel_size=0 原本会建出比输入更大的 bias 广播层） |
| 0.1.325 | src | accum 一族补 batch_size 判据并排在 micro_batch 之前：batch_size=0 曾报成 micro_batch 8 exceeds batch_size 0，指向合法参数 |
| 0.1.324 | src | 图属性的整数转换走 attr_int / int_attr_value：先在 Double 域判整数与 Int32 范围再转；take_rows 的索引张量同一处理 |
| 0.1.323 | src | gather / embedding_gather 的索引范围判据移到 Double 域：to_int 会饱和，判据与消息都只该看用户给的值；inf 由范围检查落网 |
| 0.1.322 | src | 体检轮：固定种子扫描 55 个 ops 入口 × 60 组讨厌形状 + 轴越界矩阵，零 panic；补齐 OpKind 四张分类表的契约与 model 拒绝面 |
| 0.1.321 | src | 两份手写 numel_of 委托 core.numel，补上负轴判据（曾返回 -4 导致 Array::make panic）；三份判据归一 |
| 0.1.320 | src | tensor/view.mbt 的 numel_of 收敛同一判据（reshape 自己拒越限）；permute_data 改用 data.length 不重算 |
| 0.1.319 | gate | release-ready 显式输出 mixingChecked/hint；AGENTS.md 记下 deny-warn 与 mixing 两处本地/CI 判据差异（18 次红） |
| 0.1.318 | gate | check_deprecated_syntax 自检补 mixingProbes；AGENTS.md 写明发版前跑 quality_gate.ps1（CI 曾连续红 6 次而本地全绿） |
| 0.1.317 | src | conv2d 负 padding 在参数行拒（此前被误诊成 kernel 过大）；核过 avg_pool2d 的 kernel/stride 判据齐备 |
| 0.1.316 | src | ops/util.mbt 的 numel_of 改 Int64 累乘并判 numel_cap（0 轴先短路），与 core.numel 同一判据 |
| 0.1.315 | src/gate | 清 13 条 deprecated_syntax（匿名 fn 补 raise）；新增 check_deprecated_syntax 门（第 16 道） |
| 0.1.314 | src | 契约轮：越限形状八个 ops 入口全部 TorchError、无 PanicError，固化为回归矩阵 |
| 0.1.313 | perf/gate | concat 拼接轴改 Int64 求和（曾把 2^31 报成「负维度」）；广播乘积 2^32 边界钉住；errors.md 登记 concat result needs |
| 0.1.312 | perf/gate | pad 单轴 / conv2d 输出尺寸算术抬到 Int64 并判 numel_cap（曾 PanicError 打死进程）；conv2d 判据逐步乘防 Int64 溢出；errors.md 登记两条 |
| 0.1.311 | perf/gate | cat 首轴改 Int64 累加并判上限（4 个 [2^30,0] 曾拼出 [0,0]）；errors.md 登记 cat result needs |
| 0.1.310 | perf/gate | arange 长度上限在 Int32 回绕之前判（4e9→空张量、1e10→十几 GB 分配），core 新增 numel_cap()；check_errors 反向判据改「锚点与源文件同行」，同款文案不再顶替 |
| 0.1.309 | perf/gate | arange 拒非有限 start/end/step（此前静默返回空张量）；errors.md 登记三条新消息 |
| 0.1.308 | perf/gate | 占号工具 claim_version.mjs 入库（claim 核远端四道 + release 按版本排序）；check_release_ready 自检硬编码工具数 1 |
| 0.1.307 | perf/gate | 空批语义钉成回归（batch_norm 三形状 + 梯度）；台账处置 7 条存量；tags.py claim 核远端 |
| 0.1.306 | src + perf/gate | S69：`log_softmax` 空维反向闭包 + `evaluate` 零批拒绝；S68q：`batch_norm` 空批语义回归；测试 1216→1222，库包 98.40% |
| 0.1.305 | perf/gate | check_local_mirror 增 R10：$skip 里的门必须在某个工作流真跑过；自检 30 条 |
| 0.1.304 | perf/gate | 第十五门 check_release_tags：发版号申报表 RT-0..RT-5；镜像 27 步 |
| 0.1.303 | perf/gate | 换行口径落到 `.gitattributes`：EC-3 工作区混合 / EC-4 口径钉死 / EC-5 解析丢行 / EC-6 .ps1 BOM；取消 .csiv 豁免（S148） |
| 0.1.302 | perf/gate | 换行口径门 check_eol；修 rejectSelfTestMixing 前置判断与 errors.md 混合换行（S147） |
| 0.1.301 | perf/gate | 第七道覆盖工具侧：声明了却没人执行等价于没声明（S146） |
| 0.1.300 | perf/gate | 第七道证据：门自报混用面、清单照它真跑一次（S145） |
| 0.1.299 | perf/gate | 三门能力旗标与 `--self-test` 互斥：`--build` / `--online` / `--record`（S144） |
| 0.1.298 | perf/gate | `bump_version` 未知参数与 `--self-test` 混用：`--dryrun` 曾是真写盘（S143） |
| 0.1.297 | perf/gate | 基线里多出来的后端键本门读不到：PC-0 审计 `reference`/`noise`/门槛对象（S142） |
| 0.1.296 | perf/gate | `--self-test` 与其它参数互斥，十三门全部接入（S141） |
| 0.1.295 | perf/gate | errors 反向门的中间一档：两段够长但各自不足 12（S140） |
| 0.1.294 | perf/gate | errors 速查表七行从未被校验：转义竖线与多实现位置（S139） |
| 0.1.293 | perf/gate | 漂移门槛对象里分开「键缺失」与「值写错」（S138） |
| 0.1.292 | perf/gate | 两条执行线的写域与占号规则（AGENTS.md + 本文件） |
| 0.1.291 | perf/gate | PC-3 两类定性拆分 + 括号印预算（S135 修复落地） |
| 0.1.290 | src | `tensor/` 五行收口（`edges_sprint68_wbtest.mbt`） |
| 0.1.289 | perf/gate | 续训文档直嵌 history/plateau（S67b） |
| 0.1.288 | src | 优化器构造函数与访问器的边角（S67） |
| 0.1.287 | src | 逐批交叉熵驱动的两臂（S66） |

