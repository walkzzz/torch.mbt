# S239：没人调用的格式化、预算的等号那一侧、驱动里合成出来的种子

- **任务**：S239 / 发布 0.1.392（占用提交 `242d2b0`）
- **扫描**：十二个面、seed 2391，共 **70** 个候选（`optim/schedule_trait` 零候选 → `insufficient-data`）
- **真缺陷 5 处**，**判等价 3 处**

## 一、扫描面与数字（seed 2391）

| 面 | 候选 | killed | survivor / 备注 |
| --- | --- | --- | --- |
| `train/epoch_run.mbt` | 14 | 14 | — |
| `train/history_json.mbt` | 4 | 4 | — |
| `train/sweep.mbt` | 8 | 8 | — |
| `train/sweep_accum.mbt` | 2 | 2 | — |
| `train/training_state.mbt` | 2 | 2 | — |
| `train/fit_early_accum.mbt` | 2 | 2 | — |
| **`train/fit_plateau_accum.mbt`** | 2 | 1 | **`:61`** |
| **`gradcheck/gradcheck.mbt`** | 9 | 7 | **`:108`** |
| **`gradcheck/module_check.mbt`** | 6 | 5 | **`:47`** |
| `gradcheck/ops_check.mbt` | 2 | 2 | — |
| **`cmd/bench/metrics.mbt`** | 19 | 14 | **`:108` `:111` `:120` `:121` `:123`** |
| `optim/schedule_trait.mbt` | 0 | — | `insufficient-data` |

## 二、五处真缺陷

### 1/2. `cmd/bench/metrics.mbt:121` `:123` —— `format_latency` 从未被调用过

```text
:120  if ms >= 1.0 { ((ms * 100.0).round() / 100.0).to_string() }
:123  else        { ((ms * 10000.0).round() / 10000.0).to_string() }
```

`*` 改 `/` 之后，格式化变成「除以位数」：`2.5` → `0.025` → `0.03`，`0.1234` →
`0.00001234` → `0`。两条都存活，因为既有 `cmd/bench/metrics_wbtest.mbt` 只测
`percentile` / `summarize` / `plan_iterations`，`format_latency` **一次都没被调用**。
判据是量级：格式化之后读回来的数必须还在原来的量级上，小数位数按分支定。

### 3/4. `gradcheck/gradcheck.mbt:108`、`gradcheck/module_check.mbt:47` —— 预算的等号

```text
ok = worst_abs <= atol + rtol * 1.0 || worst_rel <= rtol
```

`<=` 改 `<` 之后两处都存活：既有用例全是「差远小于预算」（`atol = 1e-3` 抓 `1e-6`）
或「差明显超出」（`atol = 0` 读一个错的梯度），`worst_abs` **恰好等于** 预算的那一格
从没被构造过。

这一格可以**自校准**地构造，不需要猜数字：先用 `atol = 0, rtol = 0` 跑一次只取
`max_abs_error`，再把同一个数当第二次的 `atol` —— 同一次计算、同一组位，
`worst_abs == atol + 0.0 * 1.0` 精确成立。同时把预算减半作对照，证明这一格是
**边界**而不是「随便都过」。

`module_check` 侧的判定核 `compare_gradients` 可以直接喂两个数，于是相对支路
（`worst_rel == rtol`）也一并钉住。

### 5. `train/fit_plateau_accum.mbt:61` —— 合成出来的种子没有观察者

```text
seed=base + index
```

`+` 改 `-` 存活：既有两条用例都不传 `seed`（`seed? : Int32`），这个分支整段没被执行过。
这是 S233 记录过的同一族问题的第二种形态 —— 那次是「两条冻结路都被拒，观察不到」，
判 `insufficient-observation`；这次找到了观察方式：**把驱动拆开重跑**。
第 `i` 轮的种子若是 `base + i`，`fit_plateau_accum` 报出的第 `i` 轮 loss 必须等于
单独跑 `train_epoch_accum(seed=base + i, epoch=i)` 的 loss。等式只看输出，不看内部，
但把「加还是减」钉死在一格上（`patience = 5` 保证三轮内不降速，学习率恒为 `base_rate`）。

## 三、判等价三处：`cmd/bench/metrics.mbt:108` `:111` `:120`

- `:108` `want <= min_iters` → `<`：`want == min_iters` 时不进守卫，落到
  `want.to_int()`，返回的仍是 `min_iters` —— 两条路同值。守卫的作用只是省掉一次
  浮点转整数，不是改结果。
- `:111` `want >= max_iters` → `>`：同理，`want == max_iters` 落到 `want.to_int()`
  得到 `max_iters`，同值。
- `:120` `ms >= 1.0` → `>`：`ms == 1.0` 时两条分支都精确算出 `1.0`（`1.0 * 100` 与
  `1.0 * 10000` 都能被 `round` 精确还原），打印同一个 `"1"`。新用例里
  `assert_eq(format_latency(1.0), "1")` 就是这一格的**观测见证**：它在两个分支下都通过。

## 四、定向破坏（逐行改一处、只跑该包、点名文件与行号、`finally` 还原后比 SHA256）

| 位置 | 改动 | 结果 | 点名 |
| --- | --- | --- | --- |
| `cmd/bench/metrics.mbt:121` | `ms * 100.0` → `/` | killed | `metrics_format_sprint239_wbtest.mbt:19` `"0" != "2.5"` |
| `cmd/bench/metrics.mbt:123` | `ms * 10000.0` → `/` | killed | `…:22` `"0" != "0.1234"` |
| `gradcheck/gradcheck.mbt:108` | `<=` → `<` | killed | `tolerance_endpoint_sprint239_wbtest.mbt:36` `worst_abs == atol was refused` |
| `gradcheck/module_check.mbt:47` | `<=` → `<` | killed | `…:55` `worst_abs == atol was refused` |
| `train/fit_plateau_accum.mbt:61` | `base + index` → `base - index` | killed | `fit_plateau_seed_sprint239_wbtest.mbt:54` `epoch 1: driven 0.710389…, manual 0.66…` |

五次还原后 `git status --short` 对四份源码均为空。

## 五、复扫（seed 2392）

`cmd/bench/metrics` 16/19（三格等价，理由见上）、`gradcheck/gradcheck` 8/8 valid
（`gradcheck.mbt:28` 一次 `invalid`，语法层被拒不计入）、`gradcheck/module_check` 6/6、
`train/fit_plateau_accum` 2/2。

## 六、新用例

- `cmd/bench/metrics_format_sprint239_wbtest.mbt`（1 条）：两条分支的量级与位数、
  1 ms 等值点的观测见证、0。
- `gradcheck/tolerance_endpoint_sprint239_wbtest.mbt`（2 条）：`check` 的自校准等号
  （含预算减半的对照）、`compare_gradients` 的绝对与相对两条支路。
- `train/fit_plateau_seed_sprint239_wbtest.mbt`（1 条）：驱动与手动三轮逐轮相等 +
  末态参数零差。

全仓用例 1430 → **1434**（native；另三个 target 1433）。
