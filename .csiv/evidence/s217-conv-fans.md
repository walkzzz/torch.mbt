# S217 — 判据藏在「没人传过的那个参数」后面：`Conv2d` 的 `fan_out`

日期：2026-12-27｜结果：1 处漏测（`nn/conv.mbt:45`），发版 0.1.371

## 1. 本轮三跑

| 文件 | candidates | sampled | killed | survived | MS | 结论 |
|---|---|---|---|---|---|---|
| `nn/transformer.mbt`（seed 59） | 2 | 2 | 2 | 0 | 1.0 | `smallSample`，只作趋势 |
| `nn/attention.mbt`（seed 61） | 6 | 6 | 6 | 0 | 1.0 | 干净 |
| `nn/conv.mbt`（seed 67） | 2 | 2 | 1 | 1 | 0.5 | 第 45 行 survived |

## 2. 第 45 行为什么是真漏测

```
44  let fan_in  = in_channels  * kernel_size * kernel_size   ← 变异即红
45  let fan_out = out_channels * kernel_size * kernel_size   ← 变异全绿
```

两个数都递给 `init.tensor(...)`。但 `Init::default()` 的界是 `1/√fan_in`：
`fan_out` 只在 `XavierUniform` / `XavierNormal` 的 `√(6/(fan_in+fan_out))` 里出场。
**`Conv2d::new` 的用例一次也没传过 `init~`**，所以第 45 行是被「没人走过的参数」
保护着——不是等价变异体，是判据缺在非默认路径上。

## 3. 用例：钉住「传进去的两个数」，不做分布统计

统计法（`max|w| ≤ bound`）会抖：样本最大值只是逼近边界。改成逐位比对：

```
layer    = Conv2d::new(2, 6, 3, seed=217, init=Init::xavier_uniform())
expected = Init::xavier_uniform().tensor([6, 2, 3, 3], fan_in=18, fan_out=54, seed=217)
assert  layer.weight 与 expected 逐位相同
assert  fan_out=0 的那份与 layer.weight 不同（非零对照）
```

`fan_in = 2*3*3 = 18`、`fan_out = 6*3*3 = 54`；变异后 `fan_out = 6/3/3 = 0`，
xavier 的界从 `√(6/72) = 0.288675` 变成 `√(6/18) = 0.577350`，逐位相等立刻破。

## 4. 证据（命令 + 退出码）

```
moon test --target native -p walkzzz/torch/nn      → 194/194, rc=0
定向破坏 fan_out → / ：FAILED（新用例）             → 193/194
定向破坏 fan_in  → / ：FAILED（新用例 + init_wbtest 的默认界用例） → 193/194
两次还原后 SHA256 一致
同 seed 复跑变异                                    → 2/2 killed, MS 1.0
moon test --target native（全仓）                   → 1375/1375, rc=0
```

## 5. 趋势（`.csiv/变异.jsonl`）

| 轮 | 文件 | MS | survivorLines |
|---|---|---|---|
| S216 | `nn/lstm.mbt` | 0.5 → 0.75 → 1.0 | 103/104/109/110 → 104/110 → — |
| S217 | `nn/transformer.mbt` | 1.0 | —（smallSample） |
| S217 | `nn/attention.mbt` | 1.0 | — |
| S217 | `nn/conv.mbt` | 0.5 → 1.0 | 45 → —（smallSample） |

## 6. 未做的事

- 库代码零改动。
- 没有为「`smallSample` 的 1.0」写达标结论：2 个有效变异撑不起定律 3 的充分性，
  报告里只当趋势。
- `nn/conv.mbt` 的样本太小（2 个），不是因为文件小，而是 `变异.py` 的候选只覆盖
  算符；这里没有为了凑数去改 `--max`。
