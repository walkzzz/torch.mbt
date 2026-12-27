# S215 — 判据落在闭区间的下界上：`seed=0`

日期：2026-12-27｜结果：1 个真漏测（`nn/dropout.mbt:33`），发版 0.1.369

## 1. 变异首跑

```
python scripts\变异.py D:\forMoonbit\torch.mbt --files "nn/dropout.mbt" \
  --cmd "moon test --target native -p walkzzz/torch/nn" \
  --syntax-cmd "moon check --target native" --max 6 --seed 51 --timeout 150 --write
```

结果：candidates 5、sampled 5、killed 3、survived 2、invalid 0、`MS 0.6`，
survivor 行号 **33**（`>=→>`）与 **56**（`>=→>`）。rc=0，scope `restricted: true`
（`nn` 还被 `examples`/`gradcheck`/`train` 引用）。

## 2. 第 33 行是真漏测

`nn/dropout.mbt:33`：

```moonbit
let key = if seed >= 0 { seed } else { -1 - @core.fresh_id() }
```

改成 `>` 后，`seed=0` 掉进派生支（key = `-1 - fresh_id()`），每构造一次就不同。
既有三条种子用例分别用 `seed=3` / `4` / `9`（`dropout_stream_sprint193_wbtest.mbt:66-71`、
`dropout_repro_sprint194_wbtest.mbt:16`），闭区间下界一次都没被构造。

`seed=0` 是合法输入：`seed >= 0` 的闭区间下界，与 `Linear::new` 的约定一致。

## 3. 第 56 行是等价变异体

`nn/dropout.mbt:56`：`self.rng.double(min=0.0, max=1.0) >= self.p`。改成 `>` 后两者
只在 `draw` **恰好等于** `p` 时分岔；从外部无法把 RNG 拨到那个点上，可行时间内不可达。
按等价记录，不补假待办（与 `ops/pool.mbt:17`、`optim/scheduler.mbt:85` 同口径）。

## 4. 修法与证据

新增 `nn/dropout_seed_zero_sprint215_wbtest.mbt`：

- `seed=0` 两次构造的遮罩逐位相同（64 元素、`p=0.5`，偶然相同概率 2^-64），并断言
  遮罩里仍有存活元素（防「两次都全丢」冒充相同）；
- `seed=0` 与无种子构造十次里至少九次不同（防 `0` 被当成「没给种子」）。

命令与退出码：

```
moon test --target native -p walkzzz/torch/nn      → 191/191, rc=0
定向破坏（>= → >）后再跑                              → 190/191, rc=2
  FAILED: seed=0 没有复现：>= 被改成 > 后 0 掉进了派生支（key = -1 - fresh_id()）
还原后 SHA256 一致
同 seed 复跑变异                                       → killed 4 / survived 1 (第 56 行), MS 0.8
moon test --target native（全仓）                     → 1372/1372, rc=0
```

## 5. 趋势（`.csiv/变异.jsonl` 生效后第一次跨轮可读）

| 轮 | 文件 | MS | survivorLines |
|---|---|---|---|
| S214 | `train/regress.mbt` | 1.0 | — |
| S214 | `train/accum.mbt` | 1.0 | — |
| S215 | `nn/dropout.mbt`（修前） | 0.6 | 56, 33 |
| S215 | `nn/dropout.mbt`（修后） | 0.8 | 56（等价） |

这四行就是 1.50.0 那个改动要保住的东西：上一轮的 0.6 不再被这一轮的 0.8 冲掉。

## 6. 未做的事

- 库代码零改动（只在 `nn/` 里加了白盒测试）。
- 第 56 行没有强行补用例：把「不可达」写成「已修」是假绿。
