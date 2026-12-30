# S297 — `linear_transposed` 融合 bias（0.1.452）

## 问题与方向

`ops/matmul.mbt::linear_transposed`（`nn.Linear::apply` 的底层入口）在有 bias 时先算
`y`，再返回 `add(y, b)`。`add` 走 `binary_op` 的广播分支（`[rows, n] + [n]` 形状不
相同）：为两个操作数各生成一张 `rows * n` 的索引映射表（每元素每轴做
`flat / out_stride % dim`），再分配第二个 `rows * n` 输出缓冲，最后 `tracked_output`
把结果按 dtype 再取整一遍。对推理期的 `nn.Linear`（默认 `bias=true`），这相当于每次
前向都额外付出两张映射表的分配/取模与一次整块缓冲分配。

## 实现

- `ops/matmul.mbt::linear_transposed`：新增 `fuse_bias` 判定与就地 bias 折叠：
  - 仅在 `is_fast`（`rows >= 1` 且 `rows <= 32 || rows >= 65`）、`bias` 为 `Some(b)`、
    `b.dtype == x.dtype`、`b.device == x.device`、`b.dtype != @core.BOOL`，且
    `!(@core.is_grad_enabled() && (x.requires_grad || weight.requires_grad || b.requires_grad))`
    时启用；
  - 计算缓冲仍由原有 `linear_row_into`（`rows <= 32`）或 `matmul_kernel_into`
    （`rows >= 65`）写入；随后对每行每列执行
    `data[r*n+j] = dt.cast_value(dt.cast_value(data[r*n+j]) + bd[j])`，再交由原
    `tracked_output`（其取整对已取整值幂等）。这与旧路径
    `tracked_output(acc)` 取整一次 + `add` 读已取整的 `y` 与 `b` 相加再取整一次
    的取整点完全一致；
  - `bias` 的秩/长度校验（`ShapeMismatch: linear_transposed bias must be [n], got ...`）
    与 `check_compatible(x, bias)` 的 dtype/device 校验仍在函数开头执行，顺序与文案不变；
  - 有梯度需求（含仅 `bias` 需要梯度）、`rows 33..64` 的 `matmul` 回退、`bias=None`
    或校验不通过的输入不走融合，保持原 `add` 路径与图结构。
- 反向闭包、`linear_transposed_dx` / `linear_transposed_dw` 与最后 `reshape(out_shape)`
  均未改动。

## 测试与门禁

新增 `ops/linear_bias_fused_sprint297_wbtest.mbt` 4 条（测试内 `s297_old_bias` =
`linear_transposed(x, w, None)` 后再 `add`，作逐位参照）：

1. 前向逐位一致：F32/F64/F16/BF16 × `[1,64]`、`[17,32]`、`[32,16]`（行核）、
   `[48,24]`（回退）、`[65,24]`（平铺核）、`[3,40,16]`、`[2,65,8]`（多维输入）。
2. `no_grad` 叶子：输入带 `requires_grad=true`，在 `no_grad` 下输出
   `requires_grad == false`、`graph_size == 1`，数值与旧两步逐位一致（rows 1/12/32/48/65/128）。
3. 跟踪路径：rows 1/16/48/80 下输出与 x/weight/bias 梯度与旧两步逐位一致；
   x/w 不需要梯度而 bias 需要梯度时仍建图，bias 梯度为 `rows`。
4. 拒绝与回退：F32 x + F64 bias、`BOOL` bias 仍由既有校验拒绝并保持文案；
   bias 长度不匹配保持 `ShapeMismatch: linear_transposed bias must be [6], got [5]`；
   `bias=None` 数值不变。

全仓 native 1791 → 1795。

## 同进程 A/B 基准

`cmd/linear_biasbench`：两侧都在 `@core.no_grad` 下、`x`/`weight`/`bias` 带
`requires_grad=true`；先逐元素比较 `mismatches` 再计时，5 轮 × 20 次取最快，连续
3 次运行（2026-12-30，本机 native release）：

| 输入 `[rows,k]` × 权重 `[n,k]` | old 两步 ms | new 融合 ms | 倍数 |
| --- | --- | --- | --- |
| `[1,768] × [768,768]` | 0.192–0.239 | 0.168–0.230 | 1.04–1.14× |
| `[16,768] × [768,768]` | 3.53–4.66 | 3.23–4.02 | 1.09–1.16× |
| `[128,768] × [768,768]` | 28.2–38.3 | 26.0–34.0 | 1.04–1.13× |
| `[512,768] × [768,768]` | 122–140 | 127–137 | 0.96–1.05×（与噪声重叠） |
| `[1,2048] × [2048,2048]` | 2.02–2.07 | 1.91–1.98 | 1.02–1.09× |
| `[48,768] × [768,768]`（未改动路径对照） | 14.3–17.1 | 14.8–18.1 | 0.94–0.96× |

每次 `mismatches=0`。`[48,768]` 两侧执行同一条 `matmul` 回退 + `add` 路径却测出
0.94–0.96×，作为顺序噪声约 ±5% 的对照；因此本版只宣称中小行数有 4%–16% 的实测收益，
大 prefill 不宣称加速。

## 发布核验

- 占号 `36361f9`（0.1.452，src 线）；实现与文档随本版提交；门禁 37/37；tag `v0.1.452`。
