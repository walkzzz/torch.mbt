# S212 证据：变异得分的口径决定结论

## 同一文件、同一变异、两个 MS

`tensor/view.mbt` 第 277 行（`cat` 反向闭包）：`let len = chunk * t.shape[0]`，变异 `*`→`/`。

| 口径 | 结果 | 说明 |
|---|---|---|
| `moon test --target native -p walkzzz/torch/tensor` | `MS 0.875`，survivor = 第 277 行 | 看着像「cat 反向的行数乘法没人盯」 |
| `moon test --target native -p walkzzz/torch/ops` | `MS 0.625`，survivor = 第 82/156/187 行 | 第 277 行 killed；survivor 换成了 tensor 包内部路径 |

批外复现（ops 口径，seed 13，max 8）：`killed 5 / survived 3 / MS 0.625`，结果里第 277 行
明写 `{"line": 277, "mutation": " * → / ", "verdict": "killed"}`；tensor 口径同 seed 同预算
则报 `MS 0.875`、survivor 恰为第 277 行。

## 定向破坏（证明断言真的在，且只在 ops 包里）

把第 277 行改成 `chunk / t.shape[0]`，跑 `moon test --target native -p walkzzz/torch/ops`（rc=2）：

```
ops/cat_grad_sprint69_wbtest.mbt:8 ("cat routes a gradient back into every chunk") failed
ops/cat_grad_rows_sprint212_wbtest.mbt:10 ("cat 的反向按块的行数切片，而不是按尾宽") failed
Total tests: 259, passed: 257, failed: 2.
```

还原后 `SHA256` 与破坏前一致（`sha_restored=True`）。

## 补的形状

`ops/cat_grad_rows_sprint212_wbtest.mbt`：块 `[2, 2]` 与 `[1, 2]`（行数不同），权重逐元素不同。
既有两条 cat 反向用例：一条是 `[3]`（1 维），一条是 `[1, 2]`（首轴 1）——按行切与按尾宽切
在那种形状上算出同一个长度。这一条不新增「能杀哪个现成变异体」的价值，它钉的是
**行数不等**这个组合本身。

## 工具侧修复（skill 1.49.0）

`变异.py` 输出新增 `scope`：`package` / `consumers`（扫 `moon.pkg`，模块名取自 `moon.mod`）/
`restricted` / `hint`；`--selftest` 五条自检覆盖四个口径分支，负向验证（把 `restricted` 钉成
`False`）退 3 并点名 `-p demo/mod/beta` 那条。规则 12 新增 ⑥「口径是结论的一部分」。
