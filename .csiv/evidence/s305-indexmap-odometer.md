# S305 — 索引映射改坐标里程表：`stack` / `index_select` / `topk` / `permute_data`（0.1.460）

日期：2026-12-31
线：src
基版本：0.1.459（tag `v0.1.459` → `8ab7fc9`）
占号提交：`548360d`（`chore(release): claim 0.1.460 (src line)`）

## 动机与范围

0.1.455–0.1.457 清掉了广播族（`broadcast_index_map` / `expand` / `repeat`）与索引拷贝类（`permute` / `narrow` / `gather` 末轴 / `take_rows`）的逐元素逐轴除法，0.1.459 清掉了 `pad`。收尾核对 `ops/` 与 `tensor/` 后，剩余仍在逐元素逐轴算 `flat / out_stride % out_dim` 的入口有四处，本版一并收口：

| 位置 | 旧写法 | 新写法 |
|---|---|---|
| `ops/index.mbt::stack` 前向 | 私有 `stack_index(flat, out_shape, out_strides, axis, inner_strides)` 每元素每轴除法 | `axis_stride` 长度 `rank + 1`（`k == d` 为 0，其余按 `inner_strides[sp++]`），输出坐标里程表维护 `coords[d]` 与 `inner` |
| `ops/index.mbt::stack` 反向闭包 | 对每个输入 `idx` 全扫一遍 `n` 输出元素，逐元素调用 `stack_index` 再 `if slice == idx` 写入 `gt` | 单趟 `n`：`grads[coords[d]][inner] = g[flat]` 写入各输入自己的梯度缓冲（保持旧赋值不累加语义），再 `for idx in 0..<count { acc_grad(tensors[idx], grads[idx]) }` |
| `ops/nonzero.mbt::index_select` 前向 | `out_strides` + 每元素每轴 `flat / out_strides[k] % out_shape[k]`，轴 `d` 上取 `indices[coord]` | 仅在 `n > 0` 时先按 caller 顺序解析并校验全部 `indices` 到 `resolved`（保留 `raw` 原数字进入越界文案）；初始 `src = resolved[0] * in_strides[d]`；轴 `d` 坐标变化 `src += (resolved[new] - resolved[old]) * in_strides[k]`，其余轴 `src += in_strides[k]`；进位时轴 `d` 同差值公式、其余轴回退 `(out_shape[k] - 1) * in_strides[k]` |
| `ops/topk.mbt` 索引映射 | `out_strides` + 每元素每轴除法求 `src_flat` | 源张量 `src_strides` 上走 `coords` 里程表，回退 `(dim - 1) * src_strides[d]`、前进 `+ src_strides[d]`；`values = narrow(sorted.values, axis, 0, k)` 与校验不动 |
| `tensor/view.mbt::permute_data` | rank 2 走分块路径；其余走 `out_strides` 逐轴除法 | rank 2 分块路径不动；rank 0 直拷 `data[0]`；rank ≠ 2 建 `view_strides[d] = in_strides[swap(d)]` 后走坐标里程表，`out[flat] = data[src]` |

不变量（均保持）：`stack` 只校验空列表 / 秩 / shape / dtype（不校验 device）、只读 `first.strides`、反向按旧赋值语义不累加；`index_select` 在 `n == 0` 时不校验任何索引、越界文案引 caller 原始数字、反向 `offsets` 复用逻辑不动；`topk` 的 `sort`/`narrow`/拒绝顺序不动；`permute_data` 只改 rank ≠ 2 回退，`Tensor::transpose` 的负轴解析与 `transpose dimension out of range` 文案不动；公开签名全部不变。

## 实现后结构要点

- `stack`：`out_strides` 删除，`out_shape` 构造与原逻辑一致（`k == d` 填 `count`，其余按输入轴顺序）；进位时 `k--` 并对 `inner -= (dim - 1) * axis_stride[k]`，普通前进 `coords[k] = next; inner += axis_stride[k]; break`，初始 `coords` 全 0、`inner = 0`。
- `index_select`：`resolved` 仅在 `n > 0` 时填充，`n == 0` 时 `offsets`/`data` 均为空表且不触碰 `indices`。
- `permute_data`：`swap(d)` 为 `d == d0 ? d1 : d == d1 ? d0 : d`；`view_strides` 与 `out_shape` 一样按交换后的视图定义。
- 所有反向闭包内用独立局部 `coords`，不共享前向的可变状态。

## 测试

新增 5 条（旧路由参照 + 前向逐位 + 同种子 `backward_with` 后叶子梯度逐位 + 拒绝文案）：

- `ops/stack_index_select_topk_sprint305_wbtest.mbt`（3 条，`ops` 包 586 → 589）：
  - `stack`：rank 0 标量、rank 1 dim 0/1/-1/-2、rank 2 全合法 dim 与负 dim、rank 3 含 size-1 轴、单张量、零长 `[0]`/`[2,0]`/`[0,3]`、4 条拒绝（空列表 / 秩 / shape / dtype）。
  - `index_select`：rank 1 乱序重复负索引、rank 2 两轴与负 dim、rank 3/rank 4、空 indices、零长 `[2,0]`/`[0,3]`、3 条拒绝（标量 / 正越界 / 负越界，文案引原始数字）。
  - `topk`：rank 1 各种 k 与 `smallest`、rank 2/3/4 多 dim 含负 dim 与 `k=1`/`k=size`、并列与 NaN（`0.0 / 0.0`）、`[0,3]` 空外轴、3 条拒绝（标量 / `k=0` / `k` 过大）。
- `tensor/transpose_odometer_sprint305_wbtest.mbt`（2 条，`tensor` 包 167 → 169）：
  - 前向与梯度：rank 1 `(0,0)`、rank 2 `(0,1)/(1,0)/(-1,-2)`（与旧通用除法对拍，覆盖分块路径一致性）、rank 3 `[2,3,4]` 五组与 `[2,1,3]`、rank 4 `[2,1,3,2]` 三组、rank 5 `[2,2,2,2,2]` 两组、空 `[2,0,3]`/`[0,3]`。
  - 拒绝：rank 0 标量与 rank 2 axis 2 均报 `transpose dimension out of range`。

运行证据（本机 native，2026-12-31）：

- `moon fmt` / `moon check --deny-warn --target native`：干净。
- `moon test --target native -p ops`：589/589。
- `moon test --target native -p tensor`：169/169。
- `moon test --target native` 全仓：**1845/1845**（0.1.459 为 1840，本轮 +5）。

## 基准（`cmd/indexmapbench`，同进程 A/B）

`moon build --target native --release cmd/indexmapbench` 后连续运行 3 次（5 轮 × 20 次取最快），每次全部配置 `mismatches=0`。旧路由保留在本进程：`old_stack`（含 `old_stack_index` 与 `count × n` 反向）、`old_index_select`、`old_topk`（`@ops.sort` + `@ops.narrow` + 旧除法 `indices` 映射）、`old_transpose`（`old_permute_data` + `@tensor.tracked_output`）。`stack` 前向+反向为整次前向 + `backward_with`；`transpose` 只测 rank ≥ 3 回退路径。

| 配置 | old ms（3 次范围） | new ms（3 次范围） | 倍数范围 |
| --- | --- | --- | --- |
| `stack` 8×`[64,128]` dim0 前向 | 3.13–3.74 | 0.30–0.36 | 10.49–12.16× |
| `stack` 8×`[64,128]` dim0 前向+反向 | 29.69–33.55 | 1.13–1.84 | 18.20–26.37× |
| `stack` 4×`[32,64,48]` dim1 前向 | 19.80–26.05 | 2.47–3.46 | 7.53–8.53× |
| `stack` 4×`[32,64,48]` dim1 前向+反向 | 96.60–132.27 | 5.84–8.96 | 14.76–16.54× |
| `index_select` `[512,768]` dim0 m=256 | 1.86–2.56 | 1.17–1.74 | 1.36–1.59× |
| `index_select` `[512,768]` dim1 m=384 | 1.99–2.99 | 1.40–1.79 | 1.42–1.75× |
| `index_select` `[64,128,96]` dim1 m=64 | 4.88–5.84 | 2.70–3.41 | 1.71–1.81× |
| `topk` `[64,512]` k=8 dim1 | 9.29–12.34 | 9.49–10.84 | 0.98–1.14× |
| `topk` `[32,64,96]` k=16 dim2 | 56.56–68.82 | 55.13–67.64 | 0.93–1.25× |
| `topk` `[512,768]` k=4 dim0 | 120.10–134.52 | 118.73–124.99 | 0.96–1.13× |
| `transpose` `[64,128,96]` (0,2) | 10.43–11.04 | 5.49–5.94 | 1.75–1.99× |
| `transpose` `[16,32,24,12]` (1,3) | 2.11–2.89 | 0.83–1.20 | 2.14–2.77× |
| `transpose` `[8,8,8,8,8]` (0,4) | 0.52–0.57 | 0.14–0.24 | 2.27–3.84× |

结论与诚实口径：

- `stack` 收益最大：前向去除了 `count × 8 × rank` 的除法并保留连续内层写法；反向由 `count × n` 全表扫描变为单趟 `n` 写缓冲 + 逐输入 `acc_grad`，故含反向倍数（14.76–26.37×）明显高于前向（7.53–12.16×）。
- `index_select` 只留 1.36–1.81×：输出拷贝本身占大头，去掉的是每元素 `rank` 次除法，收益符合占比。
- `topk` 的 `indices` 映射被 `sort` 主导，三组配置新旧比 0.93–1.25×，落在本机噪声区间，**不宣称 topk 加速**；该改动仅为收口同类除法并保持语义逐位一致。
- `transpose` 只对 rank ≥ 3 回退路径有增益（1.75–3.84×），rank 2 分块路径本次未动、不计入。
- 所有配置均由测试与基准的逐位对照确认 `mismatches=0`，未改任何公开签名或错误文案。

## 事实核对

- 所有张量在 V0.1 均物化，`strides` 始终等于 `contiguous_strides(shape)`；`permute`/`transpose`/`narrow` 返回连续新张量，旧口径说「非连续视图步长」不准确，本版文档统一称「rank ≠ 2 回退」与「按步长表走里程表」，不声称支持任意非连续步长。
- 0.1.459 真实标签 `v0.1.459` → `8ab7fc9`；0.1.460 占号提交 `548360d` 已推送。
- 发布链：本地门禁 → `v0.1.460` tag → 原子 push → CI / Release / mooncakes 注册表核验（见下一节回填）。
