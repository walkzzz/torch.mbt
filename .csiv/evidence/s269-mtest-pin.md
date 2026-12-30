# S269 / 0.1.424 — 钉住的东西自己不会跟上

## 一句话

`testing/` 那个外部套件钉的是 `walkzzz/mtest@0.1.90`。上游把这包发到 `0.1.91` 之后，这边不会
自己跟上：`bump_version.mjs` 只对齐 `walkzzz/torch@…`，`check_release_ready` 的 `testingPin`
也只看那一行。本版升钉，并且**先用新版本跑一遍再升**。

## 为什么只做这一件事

0.1.416 把 mtest 接进来的时候是「接入」，`0.1.418` 把 `testing/` 纳进了版本与门禁（`bump_version`
第五处目标、`testingPinProblem`）。但那次只解决了「torch 钉跟着主模块走」，没有解决「mtest 钉
跟不跟上」——后者是**另一个模块的发布节奏**，不属于本仓能推断的事实，所以它必须是一次人为决定，
不能做成自动对齐（自动跟最新版会让 CI 在一个上游刚发布、本地缓存还没热的时候突然换依赖，
红了也说不清是上游坏还是我们坏）。

于是这一版的任务边界很清楚：把一个值改对，并把「为什么这个值得人来看」写进文档。主模块源码
零改动。

## 判据不是「注册表说 success」

注册表的 `build_status=success` 只说明 **mtest 自己能编译**，不说明它认得 MTorch 的公开 API。
真正的判据是套件本身：

1. 先把 `testing/moon.mod` 临时改成 `0.1.91`（备份原文件），跑 `node tools/mtest.mjs`；
2. 期望 `[mtest] total=28 passed=28 failed=0`，且 manifest 指纹仍是
   `[mtest] manifest: shape=[2, 2] lr=0.1 grad=on registered=0`；
3. 通过后再提交钉，并用提交后的钉重跑一次（同一个结果，确认不是靠临时状态）。

两次都得 `total=28 passed=28`、指纹不变 —— `0.1.90 → 0.1.91` 对 MTorch 公开 API 无破坏。

manifest 指纹那一条是这套判据的关键：`total` 只数用例个数，28 条对 28 条并不排除「某条断言换了
内容」；指纹是数值口径（张量形状、学习率、梯度开关、注册表里参数个数），它变了说明公开 API
的行为表变了，那才是「下游应用要重新验」的信号。

## 六处同钉，三处历史不动

| 位置 | 动作 |
|---|---|
| `testing/moon.mod` | `walkzzz/mtest@0.1.90` → `0.1.91`（真正的钉） |
| `docs/mtest.md` 第 17/25/32/39/64 行 | 五处当前钉描述同步 |
| `tools/mtest.mjs` 第 14 行 | 注释里的当前钉同步 |
| `tools/mtest.mjs` 第 19 行 | **不动**：那条讲的是「moonc 2026-11-26 rc1 处理不了 `0.1.90` 里的旧式 `fn f(self : T)` 语法」，是那一版的事实 |
| `docs/release-tags.md` 的 `0.1.416` 行 | **不动**：记录的是当时发布的事实 |
| `docs/roadmap.md` 的 Phase 71 | **不动**：同上 |

把历史改成新号会让「为什么 native-only」这类陈述失去依据 —— 历史写历史，当前写当前。

## 为什么这一版没有定向破坏

定向破坏的靶子是**分支**。这一版改的是一个版本字符串加三段文档，没有分支可杀：把 `0.1.91` 写回
`0.1.90` 不是「注入缺陷」，而是「回到上一版的事实」，门禁与套件都照样绿（0.1.90 的包还在注册表里）。
硬凑一处（比如把 `moon.mod` 的版本行写坏）只会证明 `moon check` 会报语法错，对本次改动无信息量。

能在这个改动上做的负向证明只有一条，而且已经做了：**在升钉之前**先用 `0.1.91` 跑套件；如果
上游真的破坏了公开 API，那一次就会红，而那时仓库里还没有任何改动，失败可以干净地归因给上游。

## 已知盲区（本版未补，已登记）

`check_release_ready` 的 `testingPin` 只核 `walkzzz/torch@<moon.mod 版本>`，**不核 mtest 钉**。
所以「上游发了 0.1.91、这边仍钉 0.1.90」这种状态门禁不会红 —— 这正是本版能拖到用户催才做的
原因。补法很清楚：`mtestPinProblem()` 把 `testing/moon.mod` 的 mtest 钉与 `docs/mtest.md`、
`tools/mtest.mjs` 里出现的当前钉做三方一致性比对（纯本地文本，不联网、不推断上游最新版），
钉落后于上游仍只能靠人，但「六处写得不一样」这种假绿可以被杀掉。留给下一版。

## 门禁与发布

- 本地 `-QualityOnly`：**37 / 37**（提交前一次、used 行之后一次，两次全绿）。
- `moon info` / `check_readme_sync --fix`：README 镜像 `bytes=21712` 不变（正文未改版面）。
- CI `52655688679`：9 个 job 全 success，含 **mtest external suite (ubuntu, native)** —— 这一条
  是本次改动在 CI 上的真判据，它跑的就是钉过后的 `0.1.91`。
- Release `52655689213`：Verify release candidate / GitHub Release / Publish to mooncakes.io /
  Install the published module 四个 job 全 success。
- 注册表 `walkzzz/torch`：`latest_version=0.1.424`、`build_status=success`、`versions=416`；
  `walkzzz/mtest`：`latest_version=0.1.91`、`build_status=success`。
- 主模块用例计数不变：tensor 162 / nn 248 / ops 385 / ir 234 / 全仓 1657。
