# S310 / 0.1.465 — `einsum` 的坐标分解退出热点（采纳 PR #12）

- 版本：0.1.465（tag `v0.1.465` → `0897834`），上一版 0.1.464
- 风险档：M；线：src；阶段：Phase 114
- 决定：采纳外部 PR #12（单 commit `22792cc`），重测口径换成本仓基线

## 1. 为什么是这一项

`inbox list --repo walkzzz/torch.mbt` 的 8 条里，PR #12 是唯一一条「已经由下游写好、
只差确认」的：`einsum` 每次收缩都做逐元素坐标分解（每输出位置一次、每收缩项一次、每个
标签线性扫一遍），而 attention 的 `scores` / `attn@v` 两个桶正是它的热点。0.1.455–0.1.464
清掉的 `gather` / `pad` / `stack` / `nonzero` / `index_select` / `topk` / `transpose` 是同一种病，
这一处落在最热的桶上。

## 2. 合并与冲突

PR 基于 0.1.433，落后 31 个版本，唯一冲突在 `CHANGELOG.md`（两条线各自追加版本块）。
处理：保留 main 的块序，把 PR 的块提到顶部并改版本号（`0.1.434 未发布` → `0.1.465`），
正文的数字**全部重测后改写**——PR 原文的 16~23x 是它自己基线（0.1.433）上的数。

公开签名未变：`pub fn einsum(String, Tensor, Tensor)` 保留，新增的
`einsum_impl(..., reference~)` 只是测试 oracle 的入口（已写进 `docs/limits.md`）。

## 3. 实测（同一台机器，native，20 次取最快；形状 = minimind-3 解码稳态）

| 形状 | 0.1.464 | 0.1.465 | 倍数 |
|---|---|---|---|
| `bgrtd,bgsd->bgrts`，`[1,4,2,1,96]×[1,4,22,96]` | 9572 us | 330 us | 29.0x |
| `bgrts,bgsd->bgrtd`，`[1,4,2,1,22]×[1,4,22,96]` | 12002 us | 391 us | 30.7x |

按 8 层各一次折算：`scores` + `attn@v` 172.6 → 5.77 ms/token。

0.1.464 的基线是在临时 worktree（`git worktree add $env:TEMP\torchbase main`）里用
`cmd/einsumbase`（本次临时写、用完删）测的：只调公开的 `@ops.einsum`，不碰参考实现，
所以两组数在同一口径上。

## 4. 定向破坏：5 处，先 4 杀 1 存

| 编号 | 变异 | 结果 |
|---|---|---|
| M1 | 单收缩轴 `a_base + k * a_step` → `a_base + k` | **SURVIVED** |
| M2 | 输出进位判界 `<` → `<=` | KILLED（4 条红） |
| M3 | 进位回卷 `* out_dims[d]` → `* (out_dims[d] - 1)` | KILLED（2 条红） |
| M7 | 多轴梯度两侧对调 `gval * bv` → `gval * av` | KILLED（1 条红） |
| M8 | 单轴梯度 `gval * av` → `gval * bv` | KILLED（2 条红） |

M1 存活的原因不是等价变异，而是**用例缺口**：`ops/einsum_sweep_wbtest.mbt` 原有的
单收缩轴形状里，a 的收缩轴全是末轴（步长恰好 1），于是「步长写死成 1」与真步长同值。
补两条——`jk,jk->k`（a 的 j 步长 4）与 `jk,kj->k`（a 的 4、b 的 3）——后重跑 5 处 5 杀。

## 5. 判据

- `moon check --deny-warn`：0 warning
- `ops` 544/544；全仓 1862/1862（wasm-gc）、1863/1863（native）
- 质量门 37/37（bump 与台账提交后各复跑一次均 37/37）
- CI `52908781434` success；Release `52908781215` success
- 注册表：`latest_version=0.1.465`、`build_status=success`、`yanked=false`

## 6. 本版踩到的流程坑（已记问题）

claim 只该动 `docs/release-tags.md` 一个文件，但本版把「合并 PR」的提交放在 claim 之前，
于是 claim 那次 push 的树里 `CHANGELOG.md` 顶部已经是 `## [0.1.465] - 未发布`，而
`moon.mod` 还是 0.1.464 —— `check_roadmap_versions` 在 `35939e2` 上红（CI `52908457778`）。
这是**设计内的中间态**（bump 在下一个提交），但它的代价是：任何一个「只发 claim」的
push 都会在 main 上留一次红。下一版起把 claim 放到动手之前、合并之前。
