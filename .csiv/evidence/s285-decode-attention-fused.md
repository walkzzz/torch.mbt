# S285 — 解码 `T = 1` 的 4-D 注意力 no-grad 融合快路（0.1.440）

## 问题与方向

`scaled_dot_product_attention_4d` 对任意 `T` 都走逐头组合路径：`reshape` / `narrow`
拷贝 Q/K/V、转置 K、分配 score/probs 中间张量、`mul_scalar` / `masked_fill`（或 `add`）/
`softmax` / `matmul`、末尾 `concat`。自回归解码每步 `T = 1` 且不需要反向，这些通用形状
的簿记与临时内存可被单趟融合取代。

## 实现

- 在 `ops/attention.mbt::scaled_dot_product_attention_4d` 的 `causal && t > s` 守卫之后、
  组合路径逐头循环之前分流：

  ```moonbit
  let mask_needs_grad = match mask {
    Some(m) => !bool_mask && m.requires_grad
    None => false
  }
  let needs_grad = @core.is_grad_enabled() &&
    (query.requires_grad || key.requires_grad || value.requires_grad || mask_needs_grad)
  if t == 1 && s > 0 && !needs_grad {
    return sdpa_4d_decode_fused(query, key, value, mask, causal, sc)
  }
  ```

- `sdpa_4d_decode_fused`：
  - 输入 rank/shape/dtype 校验由公共入口完成后进入；`B*H == 0` 返回空输出。
  - 按 `(b, h)` 遍历，GQA 映射 `kv = b * H_kv + h / n_rep`，直接读 `query/key/value.data`，
    输出缓冲 `[B, H, 1, dv]`。
  - QK 点积复刻 `matvec_into`：8 项一组 `acc += q0*k0 + … + q7*k7`，余数逐项；随后
    `dtype.cast_value(dtype.cast_value(acc) * sc)` 复现 `matmul` → `mul_scalar` 两次写回
    取整。
  - rank-2 浮点掩码用 `mask.data[j]`，rank-4 按头用 `mask.data[flat * s + j]`，
    `val = dtype.cast_value(val + bias)` 复现 `add` 写回；随后 BLOCK 写
    `dtype.cast_value(-1.0e30)`；BOOL/causal 规则为 `!keep || (causal && j > 0)`，
    BOOL 整行无保留 key 抛 `InvalidArgument("attention mask leaves query row 0 with no key")`。
  - softmax 与旧 `softmax` 同序：初值第 0 项、严格 `>` 更新 max、`exp_kernel(x - max_v)`、
    升序求和、`inv = 1.0 / sum`、乘 `inv` 后 `dtype.cast_value`。
  - `P @ V` 复刻 `matvec_into` 的 8 行块表达式加余数，最后 cast 写入输出，返回 no-grad 叶子
    （`graph_size == 1`）。
- 需要梯度（Q/K/V 或浮点 mask `requires_grad`）、`T != 1`、`S == 0`、空 `B*H` 保持原组合
  路径；BOOL 掩码不可微，不触发回退。

## 新增用例（`ops/attention_decode_fused_sprint285_wbtest.mbt`，5 条）

公共 helper `s285_compare` 把 `slow_q` 设为 `requires_grad = true` 强制组合路径，对比
`@core.no_grad` 快路：断言 shape 相同、快路 `requires_grad == false` 且 `graph_size() == 1`，
并逐元素 `assert_eq(fast.data[i], slow.data[i])`。

1. GQA 无掩码 F64（`B=2,H=4,Hkv=2,S=5,dh=3,dv=2`）：逐位一致。
2. GQA causal + rank-2 浮点加性掩码（`B=1,H=4,Hkv=2,S=6,dh=3,dv=2`，含 0/负数/+100 偏置）：
   逐位一致，未来偏置被 causal 覆盖。
3. GQA causal + rank-4 BOOL 掩码（`B=2,H=4,Hkv=2,S=4,dh=2,dv=3`）：逐头屏蔽并 causal 合取，
   逐位一致。
4. F32 舍入 + 全屏蔽 BOOL 拒绝：F32 形状 `1,2,1,2` 配 `1,1,4,2` causal/additive 逐位一致；
   rank-4 BOOL 某头全 0 在 no-grad 快路下抛
   `InvalidArgument: attention mask leaves query row 0 with no key`。
5. 浮点 mask `requires_grad = true`：输出 `requires_grad == true`、`graph_size > 1`，
   backward 后 mask 梯度长度为 2 且非零；证明未误入快路。

## 验证

- `moon test --target native -p walkzzz/torch/ops -f "*s285*"`：5/5 通过。
- `moon fmt --check`：通过。
- `moon test --target native -p walkzzz/torch/ops`：449/449 通过（444 → 449）。
- `moon run --release --target native cmd/attnbench`：见下。

## 同进程 A/B（`cmd/attnbench`）

`old_attention` 在同进程内保留组合路径（逐头 `reshape`/`narrow`、转置 K、`masked_fill`、
`softmax`、`matmul`、`concat`），两边同输入同 causal，先对比输出再计时；5 轮 × 50 次取最快，
连续 3 次运行范围，每次 `mismatches=0`：

| 形状（B,H,Hkv,S,dh,dv） | dtype | old ms | new ms | 倍数 |
| --- | --- | --- | --- | --- |
| 1,8,4,32,64,64 | F32 | 0.578–0.890 | 0.0184–0.0234 | 29–38× |
| 1,8,4,64,64,64 | F32 | 1.178–1.428 | 0.0498–0.0521 | 23–29× |
| 1,8,8,22,96,96 | F32 | 0.635–0.840 | 0.0204–0.0296 | 22–34× |
| 1,4,2,32,64,64 | F64 | 0.279–0.384 | 0.0093–0.0109 | 30–35× |

结论只限于该机 native release 解码形状；训练路径未改，绝对耗时随机器变化，倍数的来源是
省掉逐头拷贝与中间临时张量，且已通过逐位一致证明没有牺牲数值口径。
