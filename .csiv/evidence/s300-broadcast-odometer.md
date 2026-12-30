# S300 — 广播索引里程表与同形操作数免映射（0.1.455）

## 问题与方向

`ops/util.mbt::broadcast_index_map` 对每个输出元素、每条目标轴做
`flat / out_stride % out_dim` 的整除与取模再加权求和；`ops/elementwise.mbt::binary_op`
的广播分支对两个操作数各调一次，即使其中一个已经与 `out_shape` 同形，也照建一张
`0..n-1` 的恒等映射。所有走这条广播路径的算子（`add`/`sub`/`mul`/`div`、比较掩码、
`extremum`、`select`、`where_like`）都在为此付费。

## 实现

- `ops/util.mbt::broadcast_index_map` 改为输出坐标里程表：
  - 映射只依赖末尾 `target.length()` 条轴，前置轴不保留坐标；
  - 维护 `coords`（长度 `trank`）与当前目标偏移 `ti`；每写一个槽位 `map[flat] = ti`，
    然后从最内轴进位：`next == dim` 时归零，`target[d] != 1` 则
    `ti -= (dim - 1) * target_strides[d]` 并向左进位；否则记 `coords[d] = next`，
    `target[d] != 1` 时 `ti += target_strides[d]` 并停止进位；
  - `target[d] == 1` 的拉伸轴不改变 `ti`；`trank == 0`（标量）时内层不进，整张表为 0；
  - `numel_of(out_shape)` 仍是唯一的形状判据（超限拒绝与 0 元素短路不变）；
  - 前提与旧实现一致：`target` 秩不超过 `out_shape` 秩（调用方均先经 `broadcast_shape`）。
- `ops/elementwise.mbt::binary_op` 广播分支：
  - 操作数形状与 `out_shape` 相等时映射为 `None`，前向与反向闭包都以 `k` 直接取下标；
    否则保留 `Some(broadcast_index_map(out_shape, shape))`；
  - 反向累加仍按 `k` 升序 `ga[idx] += da`、`gb[idx] += db`，取整点不变；
  - `a.shape == b.shape` 的同形快路与前置的 `require_number`/`check_compatible`/
    `broadcast_shape` 顺序与文案均未改动。

## 测试与门禁

新增 `ops/broadcast_odometer_sprint300_wbtest.mbt` 5 条：

- 映射逐项一致：26 组 `(out_shape, target)`（尾随/前置/标量/中间轴拉伸/rank-3 与 rank-4
  多轴进位/空输出 `[2,0,3]`、`[0]`、`[2,0]` 等）与旧除法实现在测试内的拷贝逐元素 `==`。
- 前向逐位一致：F32/F64/F16/BF16 × `add`/`sub`/`mul`/`div` × 13 组形状（`[4,6]+[6]`、
  左右互换、`[4,6]+[4,1]`、`[4,6]+[1,6]`、标量在两侧、rank-3/rank-4、空轴 `[2,0]`），
  另加 I32 `add`/`mul`；参照为测试内旧双映射实现。
- 反向一致：4 种运算 × 10 组形状，双叶子 `requires_grad=true` 下的 `a.grad`/`b.grad`
  与旧路由逐位相等。
- 特殊值：NaN/±Inf/±0 经 `add`/`mul` 广播后位置与符号一致（用 `1.0/b == 1.0/a` 区分 ±0）。
- 兼容：`no_grad` 下带 `requires_grad` 叶子的广播 `add` 输出为叶子（`graph_size == 1`）；
  dtype 不匹配文案 `DTypeMismatch: operands have different dtypes: f32 vs i32` 不变；
  超限形状经 `add` 仍报同一拒绝。

全仓 native 1812 → 1817。

## 同进程 A/B 基准

`cmd/broadcastbench`：旧「两张除法映射 + `tracked_output`」路由留在同进程作参照，
先逐元素比较 `mismatches` 再计时；左右操作数均为 F32，5 轮 × 20 次取最快，连续 3 次
（2026-12-30，本机 native release）：

| 运算 | 左形状 + 右形状 | old ms | new ms | 倍数 |
| --- | --- | --- | --- | --- |
| `add` | `[64,768] + [768]` | 0.760–1.08 | 0.401–0.534 | 1.79–2.02× |
| `add` | `[512,768] + [768]` | 7.65–8.43 | 4.40–4.70 | 1.65–1.87× |
| `add` | `[2048,1024] + [1024]` | 38.5–45.1 | 21.6–25.0 | 1.76–1.97× |
| `add` | `[512,768] + [512,1]` | 8.08–9.39 | 3.97–4.29 | 2.04–2.19× |
| `add` | `[1024,1024] + []` | 15.3–17.9 | 8.02–11.5 | 1.55–1.91× |
| `add` | `[1,2048,64] + [2048,1]` | 3.03–3.79 | 1.17–1.53 | 2.35–2.58× |
| `mul` | `[512,768] + [768]` | 7.41–9.59 | 3.86–4.73 | 1.92–2.03× |

每次 `mismatches=0`。两个操作数都不与输出同形时两张映射都走里程表，倍数最高；
标量广播的标量映射仍需一次 `n` 长度写入，是该组增益最低的一档。

## 发布核验

- 占号提交 `58cde32`（0.1.455，src 线）；门禁 37/37；tag `v0.1.455`。
