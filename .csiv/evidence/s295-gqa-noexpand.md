# S295 — `MultiheadAttention` 推理不再展开 KV 头（0.1.450）

## 问题与方向

`nn/attention.mbt` 的 `MultiheadAttention::apply` 与 `apply_cached` 在调用
`@ops.scaled_dot_product_attention_4d` 之前，先用 `expand_kv_heads` 把
`[B, kv_heads, S, Dh]` 的 K/V 经 `@ops.repeat(t.reshape([B, kv_heads, 1, S, Dh]),
[1, 1, group, 1, 1])` 与 `reshape` 展开成 `[B, heads, S, Dh]`。但 4-D 注意力
（组合路径以及 `sdpa_4d_decode_fused` / `sdpa_4d_prefill_fused`）本来就按
`kv = batch * kv_heads + head / n_rep` 把每个 query 头映射到对应 KV 头，GQA
（`kv_heads < heads`）下展开是重复工作：每次 decode 都要复制整段缓存前缀，而
`ops/repeat` 还是逐元素做除法/取模求源偏移的通用实现，实测其耗时远高于注意力本身。

## 实现

- `nn/attention.mbt::MultiheadAttention::apply`：计算 q / k_heads / v_heads 后，
  若 `@core.is_grad_enabled()` 且 `q.requires_grad`、`k_heads.requires_grad`、
  `v_heads.requires_grad` 或 `mask.requires_grad` 任一为真，仍调用
  `expand_kv_heads` 展开（保持旧反向图与 `repeat` 的梯度累积顺序）；否则直接把
  `[B, kv_heads, T, Dh]` 的 `k_heads`/`v_heads` 交给 `scaled_dot_product_attention_4d`。
- `nn/attention.mbt::MultiheadAttention::apply_cached`：`cache.append` 后取
  `cache.keys()` / `cache.values()`（始终是未展开的 `[B, kv_heads, S, Dh]`），
  仅在 `@core.is_grad_enabled()` 且 q、缓存 K/V 或对齐掩码需要梯度时展开，否则
  直接交未展开 K/V 给 4-D 注意力。缓存内容与形状不变。
- 两条路径的输出与原显式展开路径逐位相同：4-D 融合解码/prefill 内核按
  `kv_heads` 与 `n_rep` 索引同一份数据，掩码（causal、BOOL、浮点偏置）与
  `keep` padding 掩码逻辑不变。

## 测试与门禁

新增 `nn/gqa_noexpand_sprint295_wbtest.mbt` 5 条（测试内 `s295_ref_apply` /
`s295_ref_cached` 保留显式展开路径作参照）：

- `apply` 在无掩码、causal、BOOL `[T,S]` 掩码、浮点偏置掩码下，`B=2, T=4,
  heads=4, kv_heads=2` 与参照逐元素 `==`（`no_grad` 包裹走推理分流）；
- `apply_cached` 在 `B=1, heads=3, kv_heads=1` 上 3 token prefill + 2 步单 token
  decode，与显式展开参照输出逐位 `==`，缓存形状保持 `[1,1,3,2]`、`[1,1,5,2]`，
  缓存数值与参照逐位相等；
- `apply_cached` 带 `keep` padding 掩码（`[1,0,1,1]` BOOL）的 prefill 与后续
  decode 步骤与参照逐位 `==`；
- 梯度路径：`apply` 在需梯度时输出 `requires_grad=true`、`graph_size > 1`，
  前向值、输入梯度、全部 8 个参数梯度与同种子旧参照逐元素相等；`no_grad` 叶子
  `requires_grad=false`、`graph_size()==1`；
- `apply_cached` 在需梯度时同样输出、输入梯度与全部参数梯度与旧参照逐元素相等。

`moon check --deny-warn --target all` 通过；全仓 `moon test --target native` 1781 →
**1786** 全部通过。

## 同进程 A/B

新增 `cmd/gqabench`，同进程比较旧路径（`repeat` 展开 K/V 后调用
`@ops.scaled_dot_product_attention_4d`）与新路径（未展开 K/V 直接调用），先逐元素
比较再计时；5 轮 × 20 次取最快，2026-12-30 本机 native release 连续 3 次运行
范围，每次 `mismatches=0`：

| 配置（B, H, KV, T, S, Dh） | causal | old 展开 ms | new 直传 ms | 倍数 |
| --- | --- | --- | --- | --- |
| `(1,16,4,1,512,64)` | false | 35.41–40.10 | 0.712–0.861 | 45.96–49.76× |
| `(1,16,4,1,1024,64)` | false | 69.70–86.48 | 1.418–1.909 | 42.70–49.16× |
| `(1,16,4,1,2048,64)` | false | 145.9–167.0 | 3.014–3.724 | 39.19–50.66× |
| `(1,16,4,128,128,64)` | true | 25.18–31.79 | 17.42–18.99 | 1.33–1.68× |
| `(1,16,8,1,1024,64)` | false | 69.30–76.60 | 1.626–1.781 | 42.62–44.77× |

收益来自 decode 每步不再整块复制缓存前缀（`repeat` 逐元素求坐标的开销远大于一次
注意力本身），以及 4-D 融合内核按 `kv_heads` 直接共享读取；输出与显式展开路径
逐位相同。
