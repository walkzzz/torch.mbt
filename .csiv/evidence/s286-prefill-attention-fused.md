# S286 — 预填充 `T > 1` 的 4-D 注意力 no-grad 融合快路（0.1.441）

## 问题与方向

0.1.440 只为解码 `T = 1` 增加了 `sdpa_4d_decode_fused`。预填充 `T > 1` 仍走组合路径：
`reshape` / `narrow` 拷贝 Q/K/V、转置 K、分配 score/probs/block 中间张量、
`mul_scalar` / `masked_fill`（或 `add`）/ `softmax` / `matmul`，最后 `concat` 拼回
`[B,H,T,Dv]`。无梯度 prefill（推理、缓存填充）可以直接从原始缓冲读入并写最终输出。

## 实现

- `ops/attention.mbt::scaled_dot_product_attention_4d` 在解码分流之后新增：

  ```moonbit
  if t > 1 && s > 0 && !needs_grad {
    return sdpa_4d_prefill_fused(query, key, value, mask, causal, sc)
  }
  ```

  公共入口已完成 rank/shape/dtype、mask rank/dtype、空 `B*H` 早退与 `causal && t > s`
  校验；`S == 0`、`T == 0`、需要梯度仍走组合路径，`T == 1` 继续走解码快路。

- `ops/attention_prefill_fused.mbt`：
  - 按 `(b, h)` 遍历，GQA 映射 `kv = b * H_kv + h / n_rep`，直接读
    `query/key/value.data`，输出缓冲 `[B,H,T,Dv]`，返回 no-grad 叶子。
  - `T <= 64`：QK 逐行按 `matvec_into` 的 8 项块表达式加余数；随后
    `dtype.cast_value(dtype.cast_value(acc) * sc)` 复现 `matmul` → `mul_scalar` 两次写回；
    `P @ V` 直接调用 `matvec_into`（参数为原始 V 与该行概率）。
  - `T > 64`：直接对原始 K 调用 `matmul_kernel_into(qd, q_off, t, dh, kd, k_base, dh, s,
    scores, 0)`，省掉组合路径的 `k.transpose(0,1)` 与 `matmul` 内部再转回；`P @ V` 每个
    KV 头用 `transpose2d_into` 只转置一次 V 到 `[Dv,S]`，再调用同一 `matmul_kernel_into`，
    结果逐元素 cast 写入最终输出。
  - 缩放后分数与组合路径同口径；rank-2 浮点掩码共享、rank-4 按头 `flat * T * S` 索引；
    加性偏置写回 `dtype.cast_value(val + bias)`；BOOL keep/block 与 causal 合取，blocked
    写 `dtype.cast_value(-1e30)`；共享 rank-2 BOOL 在头循环前按行校验，rank-4 BOOL 在
    每个头计算前按行校验，空行按行号抛同一插值模板
    `"attention mask leaves query row \{row} with no key"`。
  - softmax 与旧 `softmax` 同序：第 0 项初值、严格 `>` 更新 max、`exp_kernel(x - max_v)`、
    升序求和、`inv = 1.0 / sum`、乘后 `dtype.cast_value`。

## 新增用例（`ops/attention_prefill_fused_sprint286_wbtest.mbt`，8 条）

helper `s286_compare` 将 `slow_q.requires_grad` 置真强制组合路径，对比 `@core.no_grad`
快路；断言 shape、快路 `requires_grad == false`、`graph_size() == 1`，并逐元素
`fast.data[i] == slow.data[i]`。

1. GQA 无掩码 F64（`B=2,H=4,Hkv=2,T=3,S=5,dh=3,dv=2`）：行路径逐位一致。
2. F32 causal + rank-2 浮点偏置（`B=1,H=4,Hkv=2,T=4,S=6,dh=5,dv=3`）：逐位一致，
   覆盖缩放/加性偏置/causal 覆盖的 F32 取整。
3. GQA causal + rank-4 BOOL（`B=2,H=4,Hkv=2,T=5,S=5,dh=3,dv=2`）：逐头屏蔽并 causal
   合取，逐位一致。
4. `T=66,S=70` F32 tiled + 共享 rank-2 BOOL + causal：逐位一致，覆盖 `T > 64` 的 K
   直读 tiled QK 与 V 单次转置 tiled PV。
5. `T=65,S=67,dh=4,dv=3` F64 tiled + rank-4 浮点偏置 + causal：逐位一致。
6. rank-2 BOOL 第 1 行全屏蔽：fast path 抛
   `InvalidArgument: attention mask leaves query row 1 with no key`。
7. rank-4 BOOL 第二头第 1 行全屏蔽：fast path 抛同一行号文案。
8. 浮点 mask `requires_grad=true`（`T=2`）：输出 `requires_grad=true`、`graph_size > 1`，
   backward 后 mask 收到非零梯度；证明未误入快路。

## 验证

- `moon test --target native ops/attention_prefill_fused_sprint286_wbtest.mbt`：8/8 通过。
- `moon fmt`、`moon check --deny-warn --target all`：通过。
- `moon test --target native`：全仓 1733/1733 通过（1725 → 1733）；ops 449 → 457。

## 同进程 A/B（`cmd/attnbench`）

`old_prefill_attention` 在同进程内保留组合路径（逐头 `reshape`/`narrow`、转置 K、
`masked_fill`、`softmax`、`matmul`、`concat`；causal block 预构建，对旧路径略有利），
两边同输入同 causal，先逐元素比较输出再计时。5 轮 × 20 次取最快，连续 3 次运行范围，
每次 `mismatches=0`：

| 形状（B,H,Hkv,T,S,dh,dv） | dtype | old ms | new ms | 倍数 |
| --- | --- | --- | --- | --- |
| 1,8,4,32,32,64,64 | F32 | 1.621–1.853 | 0.604–0.714 | 2.59–2.87× |
| 1,8,4,64,64,64,64 | F32 | 4.351–4.514 | 2.274–2.302 | 1.89–1.99× |
| 1,8,4,128,128,64,64 | F32 | 13.694–14.103 | 6.848–7.500 | 1.87–2.06× |
| 1,4,2,32,32,64,64 | F64 | 0.718–0.748 | 0.267–0.280 | 2.57–2.80× |

结论只限于该机 native release prefill 形状与 causal 无浮点 mask 场景；训练路径未改，
绝对耗时随机器变化。逐位一致用例覆盖了行内核与 tiled 内核、GQA、rank-2/rank-4 浮点与
BOOL 掩码、causal 及错误语义。
