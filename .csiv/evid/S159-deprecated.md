# S159 证据：deprecated_syntax 13 条

## 现象
`moon publish` 的输出末尾有一行不显眼的东西：`Finished. moon: ran 41 tasks, now up to date (13 warnings, 0 errors)`。
`moon check` 退出码 0、`moon test` 1239/1239、`moon fmt --check` 干净——三条判据全绿，13 条警告一条不少。

警告原文：
`Warning (deprecated_syntax): This fn may raise error but is not annotated with raise, this kind of effect inference is deprecated, use arrow function (..) => ... instead or add explicit raise annotation.`

含义是「现在能编，将来不能」：编译器收紧语法那天，这些地方一次性变成编译错误。

## 分布
13 条全部在三轮新写的 wbtest 里（不是库代码）：
- ops/size_overflow_sprint156_wbtest.mbt 3 处
- ops/concat_broadcast_limit_sprint157_wbtest.mbt 2 处
- ops/shape_limit_contract_sprint158_wbtest.mbt 8 处

共性：`probe_message(fn() { … })` / `outcome(fn() { … })` —— 匿名函数调 raising 函数而不标 raise。

## 修复尝试与踩坑
1. `fn() raise @core.TorchError { … }` → 编译错误 [4118]：「wanted: Error」，`raise TorchError` 被当成 error 值。
2. `fn() raise { … }` → 编译错误 [4118]：「wanted: @walkzzz/torch/core.TorchError, has: Error」——不标类型推成泛 Error。
3. 正解：**同时**把接收侧的类型放宽成 `() -> Tensor raise`（不带具体 error 类型），调用侧 `fn() raise { … }`。效果：13 → 0，四目标 1239/1239。

## 门禁
新增 `scripts/check_deprecated_syntax.mjs`：`moon check` 输出里不许出现 `deprecated_syntax`。
- 纯函数 `countDeprecated` / `deprecatedSites`，`--self-test` 对样例断言计数 2 与定位 29/41 行
- 同步进 docs/ci.md、.github/workflows/ci.yml、scripts/quality_gate.ps1（check_local_mirror 的 R1 要求镜像清单与磁盘 check_*.mjs 相等）
- 实跑：self-test ok、正式跑 count=0 ok

## 顺带修复
docs/release-tags.md 的 0.1.314 行此前写成四列（版本 | 内容 | src | 日期），把 src 挤到内容位，RT-4 判「内容只有 3 字」。三列是「版本 | 线 | 内容」。
