# S213 证据：第 0 个 epoch 的 1 ulp

## 变异见证（发现）

`变异.py` 对 `optim/scheduler.mbt`（seed 31, max 8, `-p walkzzz/torch/optim`）首跑：

```
candidates 19 / sampled 8 / killed 6 / survived 2 / MS 0.75
survivors: 第 132 行 <=→<（CosineAnnealingLR）、第 85 行 <=→<（ExponentialLR）
```

## 两个 survivor 的判定（一个等价、一个漏测）

| 行 | 函数 | 变异后 `lr(0)` | 判定 |
|---|---|---|---|
| 85 | `ExponentialLR` | `base * pow(g, 0)` = `base * 1.0` = `base`（IEEE 754 规定 `pow(x, 0) == 1`） | **等价变异体** |
| 132 | `CosineAnnealingLR` | `min_lr + (base - min_lr)`，在部分参数上 ≠ `base`（1 ulp） | **漏测** |

实测 1-ulp 对（Python 双精度复现）：

```
base=0.1199045109325068  min_lr=0.05731828245026754 -> 0.11990451093250681 (+1 ulp)
base=0.7320846591262061  min_lr=0.09635513716836891 -> 0.732084659126206  (-1 ulp)
```

## 正向（新用例在未变异代码上绿）

`moon test --target native -p walkzzz/torch/optim` → `Total tests: 160, passed: 160, failed: 0`（rc=0）。

## 负向（定向破坏必红，且打出实数）

把第 132 行改成 `if epoch < 0 {`，同一命令（rc=2）：

```
optim/scheduler_epoch_zero_sprint213_wbtest.mbt:16 ("第 0 个 epoch 的速率逐位等于 base") failed:
FAILED: `0.11990451093250681 != 0.1199045109325068`
Total tests: 160, passed: 159, failed: 1.
```

还原后 `SHA256` 与破坏前一致（`sha_restored=True`）。

## 复跑（判据变强）

同 seed/预算复跑：`killed 7 / survived 1 / MS 0.875`；第 132 行 killed，第 85 行仍 survived
（等价，已判并写进测试文件头，不当作待补项）。

## 未改实现

库代码零改动：早退本来就是对的，缺的是一条把「`lr(0)` 逐位等于 `base`」写下来的判据。
