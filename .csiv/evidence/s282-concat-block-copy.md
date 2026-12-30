# S282 / 0.1.437：`concat` 从逐元素坐标改为连续块拷贝

## 1. 起点

PR #11 的说明里量到 `concat` 本身约 90–110 MB/s：KV-cache 每步 16 次追加
（`B=1, n_kv=4, 8 层, k/v 各一份`, `hd=96, S=22`）要花 12.6 ms/步。实现里
`ops.concat` 对每个输出元素都调用 `coords_of` 分配一个坐标数组，再对每个轴做
`coords[k] * strides[k]` 的点积；反向传回梯度也是同一套坐标 + 步长循环。这不是算术，
是布局搬运的额外成本。

## 2. 改动

`ops/index.mbt`：

- 新增 `concat_copy_block(src, src_off, dst, dst_off, count)`：四路展开 + 余数循环的
  `unsafe_get`/`unsafe_set`，调用方用 `outer/inner` 乘积保证两段都在数组界内。
- `concat` 前向：`outer = prod(shape[:d])`、`inner = prod(shape[d+1:])`、
  `a_block = a.shape[d] * inner`、`b_block = b.shape[d] * inner`；每个外层 `o` 把
  `a.data[o*a_block .. +a_block]` 拷到 `out[o*out_block]`，把 `b.data[o*b_block .. +b_block]`
  拷到 `out[o*out_block + a_block]`。张量恒连续（模块不变量），结果与旧逐元素实现
  逐位相同；`outer == 0` 或块长为 0 时循环体不搬任何元素，空张量路径保持正确。
- 反向：同一组块循环把上游梯度 `g` 切回 `ga`/`gb`；不再为每个元素算坐标。
- 校验、错误消息、`dtype` 规则、`tracked_output` 的父子登记与 `acc_grad` 都不变。

## 3. 判据与用例（`ops/concat_block_copy_sprint282_wbtest.mbt`，4 条）

- **中间轴整块定位**：`a=[2,2,3]`（1..12）、`b=[2,1,3]`（101..106），`dim=1` 得
  `[2,3,3]` 的 18 个元素逐元素 `assert_eq`；用 1..18 的非均匀权重 `sum(mul(c,w))`
  反向，`a.grad` 为对应 12 个权重、`b.grad` 为对应 6 个权重。块偏移、`b` 起点或反向
  切分错一位即红。
- **负 `dim` 尾轴**：`[2,2,2]+[2,2,1], dim=-1` 输出 12 个元素逐元素相等；`sum` 反向
  `a.grad` 8 个 1、`b.grad` 4 个 1。
- **零长块与空外轴**：`[2,0,3]+[2,1,3], dim=1` 等于 `b` 的形状与值，反向 `b.grad`
  为 `2*c`；反过来 `b + empty` 同样正确；`[0,2,3]+[0,1,3], dim=1` 得 `[0,3,3]` 空张量。
- **rank-1 展开与余数**：`[5]+[6]` 的块长 5 与 6 分别覆盖四路展开 1 次后余数 1 与 2；
  前向 11 个值逐元素相等，反向用权重 1..11 得 `a.grad=[1..5]`、`b.grad=[6..11]`。

## 4. 同进程 A/B

`cmd/concatbench`（native release，同一进程、同一输入，旧参考实现保留在命令内；
5 轮 × 500 次取最快）。2026-12-30 连续 3 次运行：

| 形状 | 旧 ms/call | 新 ms/call | 倍数 | 16 次/步旧→新 ms | mismatch |
|---|---|---|---|---|---|
| `[1,4,22,96]+[1,4,1,96]`, dim=2 | 0.959–2.648 | 0.029–0.061 | 26–44× | 15.3–42.4 → 0.46–0.97 | 0 |
| `[1,4,12,64]+[1,4,1,64]`, dim=2 | 0.408–0.943 | 0.009–0.022 | 18.7–67× | 6.5–15.1 → 0.14–0.35 | 0 |

区间为三次独立运行范围（本机噪声大，每次内部取最快轮）；逐元素 `mismatches = 0`。
旧参考只做拷贝循环、不建自动微分节点，新侧走完整 `@ops.concat`（无梯度记录）。

## 5. 验证

- `moon fmt` 干净；`moon check --deny-warn --target native` 通过；
- `moon test --target native -p walkzzz/torch/ops`：**435/435**（0.1.436 的 431 + 新 4 条）；
- `moon test --target native`：**1711/1711**（0.1.436 的 1707 + 新 4 条）。

## 6. 教训

- **先确认张量不变量，再删坐标。** 这里敢直接按连续块拷贝，是因为 `strides` 恒为连续步长
  （`docs/limits.md` 已登记非连续状态构造不出来）；如果将来引入真正视图，这条快路要重新
  加 strides 条件，不能 quietly 复用。
- **PR 注释里的题外数字可以变成下一版起点。** PR #11 为 `slice_assign` 做对照时顺手量到
  `concat` 只有 ~90–110 MB/s，并明确说「换成分块拷贝是另一条独立改动」，本版就是那条。
