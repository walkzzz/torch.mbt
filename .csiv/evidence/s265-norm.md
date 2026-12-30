# S265 · 0.1.420 · ops.norm（单轴 p-范数）

- 版本：`0.1.420`（tag `v0.1.420`），线：src，风险档：M
- 缺口来源：`torch.mbt-缺口清单-0.1.414.md` §2 `G11 剩余`（三项里最小的 `norm`；`group_norm` / `conv1d` 仍在）
- 提交链：`93724a2`（feat）→ `8a41f0a`（test：keepdim 断言补到值）→ `9bcc298`（bump）→ `ca4a52a`（used 行）

## 改了什么

| 文件 | 改动 |
|---|---|
| `ops/norm_p.mbt`（新） | `pub fn norm(t, dim~, p~, keepdim~)`：一次前向遍历 + 自算反向；私有 `sign_of`（`sign(0)=0`） |
| `ops/norm_p_sprint265_wbtest.mbt`（新） | 7 条用例：p=2 精确 / 全零行 / p=1 / p=inf 平局 / 有限 p>2 / 单轴归约 / 拒绝面 / NaN 行 |
| `docs/errors.md` | 三条新消息登记（`norm p must be at least 1`、`norm p must not be NaN`、`norm with p = inf over an empty dimension`） |
| 文档 | `CHANGELOG.md`（0.1.420 块）、`docs/roadmap.md`（Phase 70 + 头部）、`docs/limits.md`（三条：p 取值域 / 零元素梯度 / inf 平局）、`docs/acceptance.md`（96 → 97 个公开函数） |
| 台账 | `docs/release-tags.md`（used 134 条、next 0.1.421；顺手删掉 0.1.415 那三行反向斜杠残骸） |

## 判据

- `p = 2`：`norm([[3,4],[0,0]])` → `[5, 0]`，`5.0` **逐位相等**（`assert_eq`，不是 close）；梯度 `[0.6, 0.8, 0, 0]`。
- 全零行：`g[2] == 0.0`、`g[3] == 0.0` 用 `assert_eq` 而不是 close —— NaN 的 close 是 false，这条就是为了让 NaN 立刻变红。
- `p = 1`：`[-3,4]` → 7、梯度 `[-1, 1]`；零元素梯度 0，同一用例里断言 `abs` 在同一点给 `1`（两条口径分道的证据）。
- `p = inf`：`[3,-3,1]` → 3、梯度 `[0.5, -0.5, 0]`（平局对半分）；无平局 `[2,-5,1]` → 5、`[0,-1,0]`。
- 有限 `p > 1`：`p = 3`、`[2,2]` → `2.5198420997897464`、梯度 `2^(-2/3) = 0.6299605249474366`（1e-12）。
- 单轴：`[2,3]` 按行 `[3,5]`、`dim=-1` 与 `dim=1` 同值、`keepdim` 形状 `[2,1]` **且值 `[3,5]`**、按列 `[sqrt(10), 2, sqrt(20)]`。
- 拒绝面：`p ∈ {0.5, 0, -1, -inf}` → `norm p must be at least 1`；`p = NaN` 单独一句；`p = inf` 空轴拒绝、有限 `p` 空轴给 `[0,0,0]`；秩 0 → `dimension -1 out of range for rank 0`；bool → `norm on a bool tensor is not defined`。
- NaN 行：`[[NaN,1],[3,4]]` → `[NaN, 5]`，NaN 行梯度 0、另一行照常；`p = inf` 也 NaN 穿出。

## 开发期

- **没有自然红。** `moon check --deny-warn`（默认 + native）首次即干净，`moon fmt` 只动了两处换行；门禁首轮就 37/37（feat 后与 used 行后各一次）。
- 一次自查发现判据不够：`keepdim` 分支首版只断言了形状 `[2,1]`，而形状对不代表值对（`od == d` 取 0 的映射写错时形状仍对）。补上值断言后重跑，定向破坏 M11 才被杀。这条是「先想变异、再补断言」，不是门禁抓出来的。

## 定向破坏（`break420_result.txt`）

| # | 变异 | 结果 |
|---|---|---|
| M1 | 零行守卫改 `s != s`（0/0 换回 NaN） | KILLED（1 红） |
| M2 | `sqrt` 换成 `pow_kernel(s, 0.5)` | **SURVIVED（376/376）** |
| M2b | `sqrt` 换成 `exp(0.5 * fast_ln(s))` | KILLED（3 红） |
| M2c | M2 复跑确认 | SURVIVED（同 M2） |
| M3 | `p = 1` 梯度符号反了 | KILLED（1 红） |
| M4 | `p = inf` 平局每个并列元素都给满 | KILLED（1 红） |
| M5 | `p = inf` 梯度丢符号 | KILLED（1 红） |
| M6 | NaN 不再污染前向（`p = inf` 咽掉 NaN） | KILLED（1 红） |
| M7 | NaN 行的梯度照常算 | KILLED（1 红） |
| M8 | 一般 `p` 的梯度用 `p` 而不是 `p - 1` | KILLED（1 红） |
| M9 | 一般 `p` 的前向指数写成 `1` | KILLED（1 红） |
| M10 | `p < 1` 的守卫失效 | KILLED（3 红） |
| M11 | `keepdim` 分支用原坐标而不是 0 | KILLED（1 红，补值断言后） |
| M12 | `p = NaN` 判据失效 | KILLED（1 红） |
| M13 | 空轴的 `p = inf` 不再拒绝 | KILLED（1 红） |

M2 是本轮唯一存活的变异，**判为等价变异而不是漏网**：`fast_pow(25.0, 0.5)` 在 `wasm-gc` 上也正好是 `5.0`，对这个输入 `sqrt` 与 `pow` 没有差别。反过来把 `sqrt` 做成 `exp(0.5 ln s)`（M2b）立刻 3 红——所以「逐位相等」这条判据挡住的是**组合式实现**，不是 `pow`。这个区分写进了 `docs/roadmap.md` Phase 70 的第四条：把等价变异写成漏网，下一个人会去加一条永远不可能红的断言。

## 顺手修的一处台账损坏

`docs/release-tags.md` 的已用表里有三行反向斜杠残骸（`| 0.1.415 | src | \ops\ 新增 \` + 两行续行），是早期用 PowerShell 传 `--row` 时反引号被当转义符吃掉、`\n` 变成真换行的产物。它在那张表里挂了十几个版本，`check_release_tags.mjs` 一路绿——因为那三行不构成合法行，被解析器静默跳过。本版在写 used 行时删掉，并把「表格行被写成多行时门禁看不见」登记为 minor。

## 门禁与发布

- `quality_gate.ps1 -QualityOnly`：**37/37**（feat 后）、**37/37**（used 行后），两次都是首轮全绿。
- `moon test`：全仓 **1631/1631**；`moon test -p walkzzz/torch/ops` **376/376**（默认目标与 `--target native` 各一次）。
- `moon check --deny-warn` 与 `--target native`：干净。
- `check_errors`：`reverse.checked = 3`、`problems: []`（三条新消息各自登记）。
- `check_release_tags`：`used = 134`、`newest = 0.1.420`、`next = 0.1.421`。

## 发布记录

- CI `52567591560` success（9 job：Quality gates / Coverage gate native / Test ubuntu debug+release / Test windows debug+release / Local mirror windows / Bench + memory probe / mtest external suite）。
- Release `52567592048` success（Verify / GitHub Release / Publish to mooncakes.io / Install the published module）。
- 注册表：`latest_version=0.1.420`、`build_status=success`。
