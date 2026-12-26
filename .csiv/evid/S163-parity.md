# S163 证据：两处「本地比 CI 松」的判据

## 第一处：mixing 三项的 null（S162 已修根因，S163 修可见性）
`check_release_ready.mjs` 不带 `--verify-gates` 时：
```
"mixingRejected": null,
"mixingUndeclared": null,
"mixingDeclared": null,
```
JSON 里 null 与「检查过、干净」同形。S163 增加：
- `mixingChecked: false`
- `mixingHint: "mixing 三项为 null 表示**未检查**（需 --verify-gates...），不代表没有问题"`

## 第二处：--deny-warn（本轮新查到的）
`gh api .../jobs/<0.1.314 的 job>/logs`：
```
2026-12-26T06:58:17.5743423Z Failed with 0 warnings, 13 errors.
2026-12-26T06:58:17.5743649Z Error: failed when checking project
```
而本地 `moon check --target native` 一直是 rc=0。

差异在 ci.yml 第 52 行：
```
moon check --deny-warn --target $target
```
CI 把警告当错误。那 13 条正是 0.1.314 时尚未清理的 `deprecated_syntax`（S159 才清）。

## 时间线（18 次红，两个红因）
- 06:55:39 claim 0.1.313 → 06:57:59 release 0.1.314 前后：13 errors（--deny-warn + deprecated_syntax）
- 07:01:38 claim 0.1.315 起：mixingProbes 缺声明（新门引入）
- 07:15:36 fix(gate) 之后：全绿

## 上一轮表述的纠正
S162 台账写「six consecutive CI runs」，实际 18 次，且红因两条。已在 CHANGELOG 0.1.319 里写明。
