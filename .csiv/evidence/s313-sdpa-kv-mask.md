# S313 — 4-D 注意力掩码按 KV 组共享（GQA `H_kv` 头轴，0.1.467）

日期：2026-12-31
线：src
基版本：0.1.466（S312 `sdpa_4d` 掩码沿 batch / head 轴广播）；开工时 `origin/main` 多出
`45ae90c`（并行线 S311 N-G13 实测修订，仅改 `.csiv/evidence/s311-ng13-layout.md`），已 ff 拉取。
占号提交：`38bad72`（`chore(release): claim 0.1.467 (src line)`，已推送）

## 动机与范围

S312 把 4-D 掩码的 batch 轴与 head 轴放开到 `1` 或实际长度，但 head 轴只有 `1` 或 `H` 两档。
分组查询注意力（`H_kv < H`，下游 minimind-3 为 `H = 8, H_kv = 4`）里若想让每个 KV 组共享
一块掩码（按 KV 头的滑窗 / 分块模式），`[B, H_kv, T, S]` 仍被 `ShapeMismatch` 拒绝，只能先
沿 head 轴 `repeat` 成 `[B, H, T, S]`（`H / H_kv` 倍内存与拷贝）。这是 S312 在
`docs/limits.md` 明写的边界，本版解除它。

范围：head 轴合法集合从 `{1, H}` 扩为 `{1, H, H_kv}`；`H_kv == H`（MHA）时 `H_kv` 档就是 `H`，
`H_kv == 1` 时就是 `1`，这两种配置的接受集合与 0.1.466 逐项相同。rank-2 `[T, S]`、秩 3 文案、
BOOL / 加性偏置语义、`causal` 合取、GQA 的 KV 切片映射均不变；公开签名未变。

## 实现口径

- `ops/attention.mbt` 新增 `sdpa_4d_mask_head_source(m_heads, h, heads, kv_heads)`：
  `m_heads == 1 → 0`；`m_heads == heads → h`；否则（校验保证此时 `m_heads == kv_heads`）→
  `h / (heads / kv_heads)`，与 KV 切片的 `h / n_rep` 是同一个分组。
- `sdpa_4d_mask_block_offset(mask_shape, bi, h, heads, kv_heads, t, s)`：源 head 改调上面的
  函数；步长仍是掩码自身的 head 轴长度 `m_heads`（偏移 `(b_src * m_heads + h_src) * t * s`）。
- 入口校验（`scaled_dot_product_attention_4d`）：`head_ok = shape[1] == 1 || shape[1] == heads || shape[1] == kv_heads`；
  拒绝文案 head 槽 `head_desc` 在 GQA（`kv_heads != heads && kv_heads != 1`）时写
  `{heads} or {kv_heads} or 1`，否则保持 0.1.466 的 `{heads} or 1`——MHA / 单 KV 头不再
  多列一个与 `H` 或 `1` 重复的档。
- 三条执行路接入：
  - 组合路（带梯度）：`m_batch = if shape[0] == 1 { 0 } else { i / heads }`，
    `m_head = sdpa_4d_mask_head_source(shape[1], i % heads, heads, kv_heads)`，再
    `narrow(narrow(m, 0, m_batch, 1), 1, m_head, 1).reshape([t, s])`。
  - decode 融合路（`T = 1`）：`mask_base = sdpa_4d_mask_block_offset(mask_shape, bi, h, heads, kv_heads, 1, s)`。
  - prefill 融合路（`T > 1`）：逐头 BOOL 空行检查的基址与 `mask_head_base` 两处都传
    `heads, kv_heads`。
- 梯度：浮点偏置掩码带 `requires_grad` 时仍走组合路，`narrow` 同一块被同组 `H / H_kv` 个
  查询头读取，自动微分的 `acc_grad` 把梯度累加回该 KV 块。

## 判据（新增 `ops/attention_mask_kv_group_sprint313_wbtest.mbt`，5 条）

| 用例 | 内容 | 结果 |
|---|---|---|
| prefill + 组合路逐位对拍 | `B=2, H=4, H_kv=2, T=3, S=5, Dh=4, Dv=3`；形状 `[1,H_kv,T,S]` / `[B,H_kv,T,S]` × BOOL / F64 偏置 / F32 偏置 × `causal` 真/假；组合路（q `requires_grad=true`）、prefill 融合路（`no_grad`）与展开成 `[B,H,T,S]` 的参照逐位相同；融合输出 `graph_size == 1`、`requires_grad == false`；另附 `H_kv == H`（`H = 2`）MHA 对照逐头 | 通过 |
| decode 融合路逐位对拍 | `T = 1, S = 6`，`[1,H_kv,T,S]` / `[B,H_kv,T,S]` × BOOL / F64 偏置 × `causal` 真/假；decode 融合路与组合路、展开参照逐位相同 | 通过 |
| KV 组梯度累加 | `B=2, H=4, H_kv=2, T=3, S=4`，`[1,H_kv,T,S]` F64 偏置掩码带 `requires_grad`：`mask.grad` 长度 `H_kv*T*S`，每元素等于物化掩码梯度沿 batch 与该组 `H / H_kv` 个查询头求和，差 `< 1e-11` | 通过 |
| 形状拒绝文案 | `B=2, H=4, H_kv=2` 下 `[1,3,3,4]`（head 3 不在 `{1,2,4}`）、`[3,2,3,4]`（batch 3）、`[1,2,2,4]`（T 少 1）在组合路与无梯度路都报 `must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]`；`H_kv = H = 4` 与 `H_kv = 1` 时 `[1,2,3,4]` 报 `must be [3, 4] or [2 or 1, 4 or 1, 3, 4]`（不带重复档） | 通过 |
| 整行屏蔽 | `[1,2,3,4]` BOOL 的 KV 组 1 第 1 行全零：组合路与 prefill 融合路报 `attention mask leaves query row 1 with no key`；放开该行的对照组三条路逐位相同；decode `[1,2,1,4]` 组 1 全零报 row 0 | 通过 |

测试数：`ops` 612 → **617**（+5）；全仓 native 1868 → **1873**（本轮 +5）。
`moon check --deny-warn --target native` 通过。

同一轮把 `ops/attention_mask_broadcast_sprint312_wbtest.mbt` 的拒绝用例同步到新规则：
`[1, 2, 3, 4]` 在 `H = 4, H_kv = 2` 下现在是合法 KV 组掩码，换成 `[1, 3, 3, 4]`；四条期望
文案的 head 槽由 `4 or 1` 改为 `4 or 2 or 1`（注释里写明 0.1.467 起因由）。

## 定向破坏（4 处 4 杀）

| 编号 | 改法 | 结果 |
|---|---|---|
| M1 | `sdpa_4d_mask_head_source` 的组分支 `h / (heads / kv_heads)` → `h` | 4 条红（`narrow [2, 3) out of range for size 2`） |
| M2 | 组分支改为 `h % kv_heads`（交错取模，下标不越界但分组错） | 3 条红（逐位对拍 `0.0226… != 0.3295…`、decode `-0.5100… != -0.2092…`、梯度元素 4 `-0.0845… != -0.5705…`） |
| M3 | 校验 `head_ok` 去掉 `m.shape[1] == kv_heads` | 4 条红（合法 KV 掩码被 `ShapeMismatch` 拒） |
| M4 | 组合路 `m_head` 退回 `if shape[1] == 1 { 0 } else { i % heads }` | 4 条红（`narrow [2, 3) out of range for size 2`） |

破坏后均以 Edit 回滚，复跑 `ops` 617/617 绿。

## 未覆盖 / 边界

- 只扩了 head 轴：`T` / `S` 仍须逐项相等，没有引入时间轴广播。
- `[1, H_kv, T, S]`（batch 广播 + KV 组）合法并以 `[1, kv, ...]` 用例覆盖；尚未测
  `B > 1` 时多个批次各带不同 KV 块以外的更多组合（`[b, kv, ...]` 已覆盖）。
- 广播 / 组共享只省调用方的物化，不改变数值：与先展开成 `[B, H, T, S]` 再调逐位相同，
  本版不宣称速度提升。

## 发布核验

- 占号：`38bad72` `chore(release): claim 0.1.467 (src line)`（claim 输出 `ok=true, remoteChecked=true`，已推送；该提交 CI `52934393717` success）。
- 实现 + bump + 文档：`3d233ab` `feat(ops): share 4-D attention mask per KV head under GQA (0.1.467)`，17 files changed, 767 insertions(+), 45 deletions(-)；tag `v0.1.467` → `3d233ab`；`git push --atomic origin main refs/tags/v0.1.467` 成功（`38bad72..3d233ab`）。
- 本地门禁：`pwsh -NoProfile -File scripts\quality_gate.ps1 -QualityOnly` → `passed steps: 37 / 37`、`ALL GATES PASSED`（`check_errors`、`check_roadmap_versions`、`check_readme_sync` 预检均 `ok=true`）。
- CI run `52935500591`（head `3d233ab`）：`completed/success`，9 job 全绿。
- Release run `52935500926`（tag `v0.1.467`）：`completed/success`，Verify release candidate / GitHub Release / Publish to mooncakes.io / Install the published module 4/4 success。
- mooncakes 注册表 `https://mooncakes.io/api/v0/modules/walkzzz/torch`：`latest_version=0.1.467`、`build_status=success`。
- bump 变更文件：`moon.mod`、`testing/moon.mod`、`torch.mbt`、`README.mbt.md`、`docs/usage.md`（`bump_version.mjs 0.1.467`）+ `moon info` 刷新的 `pkg.generated.mbti`（仅 VERSION 行）；`claim_version.mjs release 0.1.467 0.1.468 --line src` 输出 `ok=true`，`docs/release-tags.md` next 推进到 `0.1.468`、claimed 清回 `—`。
