# S281 / 0.1.436：`scaled_dot_product_attention_4d` 原生支持 GQA / MQA

## 1. 起点

Issue #10 的下游 MiniMind-3 decode 调用点是 `q=[b, nh=8, 1, hd=96]`、
`k/v=[b, n_kv=4, S, hd=96]`，即 GQA（`n_rep = 2`）。仓库已有 4-D 入口
`scaled_dot_product_attention_4d`（S242 起），但 0.1.435 的实现要求
`key.shape[1] == query.shape[1]` 且 `value.shape[1] == query.shape[1]`，GQA 形状在入口
直接抛 `ShapeMismatch`，下游只能自己写 shim 或先复制 KV 头。

## 2. 改动

`ops/attention.mbt`：

- 允许 key/value 的 head 数 `H_kv` 满足 `H_kv > 0 && H % H_kv == 0`；每个 KV 头按连续分组
  服务 `n_rep = H / H_kv` 个 query 头：第 `qh` 个 query 头取第 `qh / n_rep` 个 KV 头
  （与 PyTorch `enable_gqa`、`nn.MultiheadAttention::new_grouped` 同一映射，不是平铺）。
- 展平后的 KV 索引从 `i` 改为 `batch_idx * kv_heads + head_idx / n_rep`；`H_kv == H`
  时 `n_rep == 1`，索引退化为原来的 `i`，MHA 路径的算术与图结构不变。
- 校验保持拒绝：`H % H_kv != 0` 抛
  `ShapeMismatch: attention query heads H must be a multiple of key heads H_kv`；
  key/value 头数不一致抛 `ShapeMismatch: attention value shape ... must be [B, H_kv, S, Dv]`；
  `H == 0 && H_kv != 0` 也拒绝。
- 新增用例写成 F64 张量后暴露了一个既有缺陷：`causal_block` / `combined_block` 把
  blocker 的 dtype 硬编码成 `@core.F32`，F64 query 配 `causal=true` 或 BOOL mask 时
  `masked_fill` 报 `DTypeMismatch: operands have different dtypes: f64 vs f32`。
  同一文件把两个 helper 改为接收 `query.dtype`，不再有第二份 dtype 口径。

## 3. 判据与用例（`ops/attention_gqa_sprint281_wbtest.mbt`，3 条）

- **与显式展开逐位相同**：`B=2, H=4, H_kv=2, T=S=3, Dh=Dv=2`，F64，`causal=true`
  加 `[B,H,T,S]` BOOL per-head mask（每行仍至少保留一个 key）；与把 K/V 按组复制成
  4 头的旧入口逐元素 `assert_eq`。分组方向、映射索引或 causal/mask 作用域错一位都会红。
- **共享 KV 头梯度按组累加**：`B=1, H=4, H_kv=2, T=2, S=3, Dh=Dv=2`，加权 `sum` 反向；
  query 梯度与展开版 `1e-12` 内一致，每个 key/value 元素等于展开版同组 `n_rep` 个 query
  头梯度之和（`1e-12`）。若共享 K/V 的 `narrow` 只保留最后一路或丢掉 `acc_grad`，即红。
- **拒绝与空批**：`q=[1,4,2,2], k/v=[1,3,2,2]` → query/key 头数关系错误；
  `q=[1,4,2,2], k=[1,2,2,2], v=[1,3,2,2]` → value shape 错误；空批
  `q=[0,4,3,2], k/v=[0,2,5,2/3]` → `[0,4,3,3]` 且 `data.length() == 0`。

## 4. 验证

- `moon fmt` 干净；`moon check --deny-warn --target native` 通过；
- `moon test --target native`：**1707/1707**（0.1.435 的 1704 + 新 3 条）；
- `moon test --target native -p walkzzz/torch/ops`：431/431；
- 未改任何算子内核或用例的旧断言；MHA 路径在同一函数内由 `n_rep == 1` 退化，既有
  `ops/attention_4d_sprint242_wbtest.mbt` 全部保持通过。

## 5. 教训

- **既有入口也会缺 GQA 这一维。** `nn` 层早就有 `new_grouped`，但底层 4-D 算子仍要求
  头数相等；只测 `nn` 的组合路径会漏掉直接调用 `ops` 的下游。
- **测试 dtype 要用 F64 走一遍。** 默认 `from_data` 是 F32，硬编码 `F32` 的 blocker 在
  F32 测试里永远看不见；把新测试写成 F64 立刻抓出 `DTypeMismatch`，顺手把 blocker 的
  dtype 改为跟随 query。