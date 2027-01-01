# S325 / 0.1.478 —— 转置之后还被整块读改写了一遍

## 这一版改了什么

`tensor/autograd.mbt::tracked_output` 在内核交出输出缓冲之后、`Tensor::from_buffer` 之前，一直
对**每个** dtype 的输出跑一遍：

```moonbit
for i in 0..<n { data[i] = dtype.cast_value(data[i]) }
```

对 `F64` 来说 `DType::cast_value` 就是 `value`（`core/dtype.mbt`）——这遍是纯的 12 MiB 读 +
12 MiB 写，只为把值原样放回。现在是：

```moonbit
match dtype {
  @core.F64 => ()
  _ => {
    let n = data.length()
    for i in 0..<n { data[i] = dtype.cast_value(data[i]) }
  }
}
```

其它 dtype（F32 `Float::from_double`、F16/BF16 尾数位、I32/I64 截断、BOOL 归一）一字不改。

**逐位不变**：F64 侧载荷一个 bit 不动（由 `tensor/tracked_output_cast_sprint325_wbtest.mbt`
按位断言）。

## 先做的是另一件事，它被否证了

上一版留下的下一刀是 `tensor/view.mbt::permute_data` 的 `Array::make(n, 0.0)` 填零换成
`Array::unsafe_make_uninit`（+ `#trust_unsafe`）。实现过：四目标 `moon check --deny-warn` 干净、
tensor 177 条全绿（当时 4 条新转置用例已写）。但同进程交替 A/B 直接否证：

| 对次（同进程，交替） | make+loop µs | uninit+loop µs | uninit / make |
| --- | --- | --- | --- |
| 独立微基准 A | 6341.6 | 7726.1 | 1.218x |
| 独立微基准 B | 6289.7 | 7497.5 | 1.192x |
| `cmd/ltbench` 第 1 次 | 6256.0 | 7460.1 | 1.192x |
| `cmd/ltbench` 第 2 次 | 6409.1 | 7717.1 | 1.204x |

四对逐对都是 uninit 更慢，**1.19–1.22x**。分配本身确实便宜：`Array::make(n,0.0)` 单独
**2028–2234 µs**、`unsafe_make_uninit` **17 µs**（0.008–0.009x）；但 `make` 的填零是顺序写、把页
先触碰一遍，分块循环是跨行乱序写，写到未触碰的页上缺页代价更贵——省下的 ~2 ms 被吃回去还多。
`tensor/view.mbt` 已 `git checkout` 还原为 0.1.477 原样、逐字节相同；旧测试文件的「uninit 叙事」
注释改写为「分块路块边界」叙事（`tensor/transpose_tiles_sprint325_wbtest.mbt`）。

## 差额在哪：`tracked_output` 的 cast 遍

同一组臂里，产品 `t.transpose(0, 1)`（那时还是 make 版 `permute_data`）比「只有同一个分块循环」
的臂慢：

| 测量 | 内核（分块循环 + make） | 产品 `t.transpose(0,1)` | 产品 / 内核 |
| --- | --- | --- | --- |
| 交替微基准（0.1.477 代码，两套构建） | 6341–6599 | 9038–10060 | **1.43–1.52x** |

差额 ~2.6–3.5 ms，与单独量 `tracked_output` 那一遍 cast 的代价吻合：

| 单独一遍 `dtype.cast_value`（dtype 运行时读取） | µs |
| --- | --- |
| 独立微基准 A | 2417.9 |
| 独立微基准 B | 2968.2 |
| `cmd/ltbench`（修正后） | 2524.7 |

注意：把 dtype 写成常量 `@core.F64` 时编译器会把这一遍折叠成 **552 µs**（`cmd/ltbench` 第一次
读到的就是它）——所以臂里必须在调用点读 `big.dtype`，才是 `tracked_output` 里真实的运行时
match。

## 数字（同进程交替四臂）

`cmd/ltbench` 尾部新增 `ltb_transpose_old` / `ltb_transpose_uninit` / `ltb_transpose_pass` /
`ltb_cast_pass(dtype, data)` 与 `ltb_alt_best_us`（每条臂每轮各跑一次、7 轮 × 6 iters、取最好
一轮），`[2048, 768]` f64 = 12 MiB：

| 臂 | min µs | 相对内核 |
| --- | --- | --- |
| 内核：分块循环 + `Array::make` 填零 | 6409.1 | 1.00x |
| 内核换 `unsafe_make_uninit`（被否证） | 7717.1 | 1.20x |
| 产品 `t.transpose(0, 1)`（0.1.478） | 6721.1 | 1.05x |
| 单独一遍 `cast_value`（运行时 dtype） | 2524.7 | 0.39x |

另一套构建：内核 6256.0 / uninit 7460.1 / 产品 6338.1（1.01x 内核）；独立微基准里产品臂
6333.9（对 make+loop 1.007x）。0.1.477 旧代码的产品臂 9038–10060 µs。

## 判据

`tensor/tracked_output_cast_sprint325_wbtest.mbt` 3 条：

1. `tracked_output` 直接调用、F64：`-0.0` / `1e-310` / NaN / `1.0 + 1e-13` / `-2.5` / `0.1`
   六个载荷按位不变；`1.0 + 1e-13` 仍不等于 `1.0`（f32 cast 会把它抹成 1.0）
2. 公开路径 `transpose` / `reshape`（F64）：`1.0 + 1e-13` 仍与 `1.0` 区分、`-1.0 - 1e-13` 仍与
   `-1.0` 区分
3. 非 F64 仍取整：F32（`0.1`、`1/3` 与 `F32.cast_value` 对齐且 != 原值）、BOOL（2.5→1.0、
   0.0→0.0、-0.25→1.0）、I32 / I64（3.7→3.0、-3.7→-3.0）、F16 / BF16（`0.1` 与各自
   `cast_value` 对齐且 != 0.1）

`tensor/transpose_tiles_sprint325_wbtest.mbt` 4 条：

1. 分块 rank-2 块边界 12 形状（`[16,16]` `[17,13]` `[13,17]` `[33,17]` `[17,33]` `[32,33]`
   `[65,3]` `[3,65]` `[1,5]` `[5,1]`、`(1,0)`、`(-1,-2)`）+ 7 条里程表形状（rank 1/3/4、`d0==d1`、
   零长）逐元素对拍除法参考、结果无零槽
2. 位模式：`-0.0` / `1e-310` / `-1e-310` / NaN 按位搬运（`reinterpret_as_uint64`）
3. 结果拥有独立缓冲
4. `[17,13]` 反向梯度（同一 `permute_data`）逐元素对拍参考

`tensor` 173 → **180**；全仓 native 1917 → **1924**。

## 定向破坏（4 处）

| 破坏 | 结果 |
| --- | --- |
| ① `tracked_output`：跳过臂放宽成全部 dtype 都跳过（删掉整段 cast） | 杀 1 条（`s325 tracked_output still rounds non-F64 buffers`：F32 `0.1` 未取整） |
| ② 跳过臂从 `@core.F64` 换成 `@core.F16` | 杀 1 条（同一条：F16 `0.1` 未取整） |
| ③ `permute_data` 分块循环 `while r0 < rows` → `while r0 + block <= rows`（漏掉行余块） | 4 条新转置用例全杀，另带 3 条既有测试（`view_transpose_axis_boundary_sprint224`、`transpose_odometer_sprint305` 等） |
| ④ 撤掉 F64 跳过、恢复对所有 dtype 都 cast | **7 条 s325 全绿**——F64 cast 恒等，正确性中性；这条回归只能由 `cmd/ltbench` 的 `cast 遍` 臂看住时间 |

## 走过的弯路 / 踩过的坑

- `unsafe_make_uninit` 要 `#trust_unsafe` 语句 + 包装 `#warnings("+unsafe_operation")`；内层
  `out.unsafe_set / data.unsafe_get` 也冒 unsafe 警告，逐行 `#trust_unsafe` 后四目标干净——但
  最后整个方向被 A/B 否证，这些改动全部撤回。
- `Double::to_le_bytes` 已 deprecated（0020），`moon check --deny-warn` 当错误 → 用
  `reinterpret_as_uint64()` 比位；NaN 只断言 `is_nan()`（JS 引擎可能规范化 payload）。
- `moon test -p tensor -f <文件名>` 得 0 tests，要按测试名 glob `-f '*s325*'`。
- 参考实现直接用负轴索引 `out_shape[d]` 会 native panic → 先在调用方按 `axis + rank` 归一化。
- `moon fmt` 会把 `fn(_) { () }` 参数拆成五行，读起来乱 → 测试里抽 `fn s325_noop(_grad) -> Unit`。
- `cast 遍` 基准臂最初写 `ltb_cast_pass(@core.F64, scratch)`，被常量折叠成 552 µs（真实为
  2525 µs）；改为在调用点读 `big.dtype`。
- `node scripts/claim_version.mjs release 0.1.478 0.1.479 --row ...` 不带 `--line src` 时默认
  按 `perf/gate` 线判，报「本地 0.1.478 已被 src 占着」→ 加 `--line src` 即 ok。
- 用 PowerShell 管道把 `git log --format=%B` 写回文件再 `commit --amend -F` 会把主题与正文压成
  一行（空行丢失）；提交信息一律用 node 原样核对，写文件用带 `\n` 的显式重建。

## 还没动的（下一版候选）

① rows 33..64 免转置（卡在容差口径，用户未表态）；② 入站 issue 回复（#2 / #15 / #16 / #14）与
8 条未 triage；③ `Array` 之间拷贝本体（`Array::copy` 12 MiB 仍是 10 ms 级）；④ f16 / 8-bit
量化与 SIMD / 多线程（数量级，需单列版本）；⑤ `F32Linear` 未接进 ir 图；⑥ `permute_data` 的
填零仍在（本轮量到它比 uninit 快，不再列为待办）。
