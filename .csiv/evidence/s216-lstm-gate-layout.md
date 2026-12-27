# S216 — 门序是一条契约，而它没有数值判据

日期：2026-12-27｜结果：4 处漏测（`nn/lstm.mbt:103/104/109/110`），发版 0.1.370

## 1. 变异首跑

```
python scripts\变异.py D:\forMoonbit\torch.mbt --files "nn/lstm.mbt" \
  --cmd "moon test --target native -p walkzzz/torch/nn" \
  --syntax-cmd "moon check --target native" --max 8 --seed 53 --timeout 150 --write
```

`candidates 8 / killed 4 / survived 4 / MS 0.5`，survivor 行号 **103、104、109、110**，
全部是切片偏移：

```
103  @ops.narrow(gx, 1, 2 * hidden, hidden)   → 2 / hidden
104  @ops.narrow(gh, 1, 2 * hidden, hidden)
109  @ops.narrow(gx, 1, 3 * hidden, hidden)   → 3 / hidden
110  @ops.narrow(gh, 1, 3 * hidden, hidden)
```

`hidden = 2` 时 `2 * hidden = 4`、`2 / hidden = 1`，g 门会读错两行；`3 * hidden = 6`、
`3 / hidden = 1`，o 门同样。**没有任何用例看见。**

## 2. 为什么既有的用例看不见

`nn/nn_wbtest.mbt:537` 的 LSTM 用例断言：形状 `[2,4]`、`c` 相对 `c0` 移动过、
`h'` 落在 `[-1, 1]`、四个参数都有梯度、`name()` 文案。这四条在门摆错时**全部成立**
——错的门仍然给形状、仍然让 `c` 动、仍然被 tanh 压住、仍然有梯度。

## 3. 用例设计：解析值，不是 golden 输出

权重按 `[4*hidden, in]` 行主序存。把权重清零后：

- g 门四行（4、5）置 `100` → `tanh(100) == 1.0`，于是 `i * g` 不为 0，i/f/o 三个
  探针才互相分得开；
- 某一行置 `200` → `sigmoid(200) == 1.0`；
- `prev_c = 2`、`prev_h = 0`，四个分支的 `(c', h')`：

| 分支 | c' | h' |
|---|---|---|
| baseline（无探针） | 1.5 | 0.5·tanh 1.5 = 0.4525741 |
| i 探针（行 0） | 2.0 | 0.5·tanh 2.0 = 0.4820138 |
| f 探针（行 2） | 2.5 | 0.5·tanh 2.5 = 0.4933071 |
| o 探针（行 6） | 1.5 | tanh 1.5 = 0.9051483 |

最小间距 0.030，容差取 1e-6（张量按 f32 存：实测 `0.45257413387298584`，双精度
是 `0.4525741268224332`）。

## 4. 第一版还不够：`gh` 的两处仍存活

只做输入通路后复跑：`MS 0.5 → 0.75`，survivor 变成 **104、110**（`gh` 的两处）。
原因是那条用例里 `prev_h = 0`、`h_proj` 权重全零，`gh` 恒为 0——切哪一段都看不出
差别。补第二条用例：`gx` 全零、常数与探针放进 `h_proj`、`prev_h = 1`，同样的四个
`(c', h')`。复跑 `MS 0.75 → 1.0`（8/8）。

## 5. 四次定向破坏

| 行 | 改成 | 结果 |
|---|---|---|
| 103 | `2 / hidden` | 新用例红 |
| 104 | `2 / hidden` | 新用例红（**只有第二条用例能看见**） |
| 109 | `3 / hidden` | 新用例红 |
| 110 | `3 / hidden` | 新用例红（**只有第二条用例能看见**） |

每次还原后 `SHA256` 一致；全仓 `moon test --target native` = 1374/1374，rc=0。

## 6. 趋势（`.csiv/变异.jsonl`）

| 轮 | 文件 | MS | survivorLines |
|---|---|---|---|
| S215 | `nn/dropout.mbt` | 0.6 → 0.8 | 56（等价） |
| S216 | `nn/lstm.mbt` | 0.5 → 0.75 → 1.0 | 103/104/109/110 → 104/110 → 无 |

## 7. 未做的事

- 库代码零改动（只在 `nn/` 加白盒测试）。
- 没有把「`hidden=1` 时 `2*hidden == 2/hidden`」当成等价去解释：本轮用例的
  `hidden = 2`，这是真实可达的分岔，不是等价变异体。
