# S226 — `batch_norm` 的仿射项与参数梯度：三份用例里 `beta` 都是 0

日期：2026-12-27 · 版本：0.1.379 · 扫描工具：`scripts/变异.py`（skill 1.50.0）

## 1. 两块扫描

| 文件 | candidates | killed | survived | MS |
|---|---|---|---|---|
| `ops/norm.mbt` | 41 | 38 → **41** | 3（`:116` `:146` `:147`）| 0.9268 → **1.0** |
| `ops/loss.mbt` | 33 | 33 | 0 | 1.0 |

`ops/loss.mbt` 一次 1.0。它不在「补新用例」的名单里，但它是 MS 1.0 的**记录**：
`cross_entropy` / `nll_loss` / `mse_loss` 那几轮（round 1 的空批次、round 2 的 target 长度）
已经把这里的判据磨过一遍，这次无 survivor 是印证而不是运气。

## 2. 三个 survivor 全部落在 `batch_norm`

- `:116` `data[idx] = xhat * gamma + beta` → `- beta`（前向）
- `:146` `gg[ch] = gg[ch] + dy * xhat` → `-`（`gamma` 的梯度累加）
- `:147` `gb[ch] = gb[ch] + dy` → `-`（`beta` 的梯度累加）

三个都不是守卫问题，是**用例的取值问题**：

1. 仓库里每一份 `batch_norm` 用例的 `beta` 都是 0：
   `einsum_norm_guard_sprint53_wbtest.mbt:135` 的 `beta = [0, 0]`、
   `batch_norm_empty_batch_sprint151_wbtest.mbt:14` 的 `b = [0, 0]`。
   `+0` 与 `-0` 同值，于是前向的符号无从体现。
2. `gradcheck/ops_check.mbt:190` 的 `row_vjp("batch_norm", …)` 只对**输入 `x`**
   做中心差分（`check_vjp(f, x, cotangent)` 的签名里没有参数张量）。
   `y` 对 `gamma`/`beta` 是仿射的，仿射系数错号改变的是 `dL/dgamma` 与 `dL/dbeta`，
   **不影响 `dL/dx`** —— 所以 `gg` 与 `gb` 的错号在 `x` 的差分里完全看不到。
   对照：`layer_norm` 的 `gamma`/`beta` 走的是原语组合（`mul` / `add`），
   错不进手写累加器；`batch_norm` 手写了 `gg` / `gb`，却没有一个用例读过它们。

## 3. 两个让用例自我失效的坑（写的时候踩到过）

- **`xhat` 的和天然为 0**（它就是中心化后的值）。所以 `sum(dy * xhat)` 在 `dy` 全 1 时
  恒为 0 —— 想让 `gg` 有非零期望值，cotangent 必须**非均匀**，否则
  「`gg += dy*xhat` 改成 `-=`」两边都是 0。
- **`[1, C, 1, 1]`（单像素）时 `xhat` 恒为 0**。这时 `gg` 与 `gb` 里 `gb` 还能靠
  `sum(dy)` 分辨，但 `gg` 又退化成 0。所以取 `H = 3`、每通道三个不同的值。

## 4. 新增用例

`ops/batch_norm_affine_and_param_grad_sprint226_wbtest.mbt`，输入
`[1,2,3,1]`，通道 0 为 `[1,2,6]`（`mu=3`, `var=14/3`），通道 1 为 `[0,-4,-2]`
（`mu=-2`, `var=8/3`），`eps=0.0`（默认 `1e-5` 会让 `inv` 变成 `0.499999…`，手算值对不上）：

- 第一条只做**前向**：`gamma=[2,-0.5]`、`beta=[0.5,1.25]`，逐元素对六个手算值
  （`-1.3516402, -0.4258201, 3.2774603, 0.6376276, 1.8623724, 1.25`），容差 `1e-5`。
- 第二条做**参数梯度**：`cotangent w = [1,-2,0.5 | 3,0.25,-1]`，断言
  `gamma.grad = [0.6943651, 3.3680484]`、`beta.grad = [-0.5, 2.25]`。
  `beta` 的期望值与输入值无关（只是每通道的 `sum(dy)`），正好把「加 vs 减」单独拎出来。

## 5. 定向破坏

| 行 | 破坏 | 结果 |
|---|---|---|
| `:116` | `+ beta` → `- beta` | 断言红，点名 `…sprint226_wbtest.mbt:20`（前向那条） |
| `:146` | `+ dy * xhat` → `-` | 断言红，点名 `…sprint226_wbtest.mbt:45`（梯度那条） |
| `:147` | `+ dy` → `-` | 断言红，点名 `…sprint226_wbtest.mbt:45` |

三处都是**断言红**（`rc=2`），没有一处靠崩溃生效 —— 与 S225 的「三处崩溃 + 一处断言」
相反，这一轮的判据是真在钉数值。还原后 `sha256(ops/norm.mbt)` 与破坏前一致。

## 6. 修后复扫

```
ops/norm.mbt   41 killed / 0 survived / MS 1.0
ops/loss.mbt   33 killed / 0 survived / MS 1.0
```

## 7. 结论

**梯度检查的覆盖面按「检查的是哪个张量」算，不按「这个算子有没有进 gradcheck」算。**
`row_vjp` 只对输入做差分，一个算子进过表不代表它的参数梯度被验过；手写参数累加器的算子
（本仓库只有 `batch_norm`）必须另有一条读 `gamma.grad` / `beta.grad` 的用例。
`revisit_if`：哪天 `check_vjp` 扩成「多输入」版本，这条手写用例可以退化成表格里的一行 ——
但在那之前它是唯一的判据。
