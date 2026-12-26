# S162 证据：CI 连续红而本地门禁全绿

## 现象
`gh run list` 显示 `main` 上连续六次 `CI` 全部 failure（从 `chore(release): claim 0.1.317`
一直回溯到 `release: 0.1.316`），而我在每一轮发版前跑 `node scripts/check_release_ready.mjs`
得到的都是 `rc=0`。

## 根因（CI 日志原文）
```
release-ready 检查失败：
 - 这些门的 --self-test 没声明 mixingProbes（该门要求被拒的参数组合；没有混用面就写空数组）：check_deprecated_syntax.mjs
##[error]Process completed with exit code 1.
```

S159 新增的 `check_deprecated_syntax.mjs`，其 `--self-test` 输出的 JSON 里没有 `mixingProbes` 字段。
`check_release_ready.mjs` 的第七道证据要求**每一道门**都显式声明混用面：空数组表示「我没有混用面」，
**字段缺失不等于没有混用面**。

## 为什么本地没看见
`check_release_ready.mjs` 的 `mixingUndeclared` 只在 `--verify-gates` 时才有值（要真跑每道门的自检）。
不带参数时输出：
```
"mixingRejected": null,
"mixingUndeclared": null,
"mixingDeclared": null
```
三个 null 我读成了「没问题」，实际是「没检查」。

CI 的 `Quality gates` 步骤跑的是 `--verify-gates`，判据根本不是同一个。

## 这轮的流程缺陷（比代码缺陷更值得记）
仓库里本来就有本地镜像门禁 `scripts/quality_gate.ps1`，它**照着 CI 的清单跑**，
并且由 `check_local_mirror` 的 R1/R6/R7 三条判据守着「不许悄悄变短 / 必须真调 / 带 verify-gates」。
八轮发版我一次都没跑它，只用零散的单门自检拼了一条「看起来够严」的检查线——
拼出来的那条线少了最关键的一步。

## 修复
1. `check_deprecated_syntax.mjs` 的 self-test JSON 补 `mixingProbes: []`（并写明为什么是空数组）。
2. `node scripts/check_release_ready.mjs --verify-gates` 本地复现：`mixingUndeclared: []`、`mixingDeclared: 18`、rc=0。
3. 流程：发版前跑 `scripts/quality_gate.ps1`（可带 `-QualityOnly`），它与 CI 同清单。
