# S190 — `batch_size` 判据的第三份，也是最后一份

## 怎么找到的

S186 定的判据：覆盖率清单上**只有一道、没人测**的 `raise`，必须有用例守着。
清单上 `train/accum_validated.mbt` 的三条（`batch_size <= 0`、`micro_batch <= 0`、
`micro_batch > batch_size`）长期零覆盖。

同一族判据在本仓出现三次：

| 位置 | 谁测的 | 何时 |
| --- | --- | --- |
| `train_epoch_accum`（`accum.mbt:449` 附近） | S169 | `train/accum_batch_size_sprint169_wbtest.mbt` |
| `train_epoch_mse_accum`（`accum.mbt`） | S182 | `train/mse_accum_refusals_sprint182_wbtest.mbt` |
| `fit_validated_accum`（`accum_validated.mbt:47/52/57`） | **S190** | `train/accum_validated_batch_sprint190_wbtest.mbt` |

S45 已经测过 `fit_validated_accum` 的另外五条（平坦输入、`every <= 1`、负 epochs、目标数与
行数不符、切分后没有训练行），恰好跳过这三条。

**「和上面那个函数的同一件事」正是前两份长期零覆盖的原因，第三份也一样。**

## 判据顺序（本轮新钉住）

`batch_size` 单独判、且判在最前（`accum.mbt` 有长注释：`batch_size` 是「一批多大」，
`micro_batch` 是「把一批切成几份」，前者不合法时后者的比较没有意义）。

所以 `batch_size=0, micro_batch=0` 必须归咎于 batch。此前没有任何测试，改动两段顺序
不会被发现。

## 实测（七组）

| batch_size / micro_batch | 结果 |
| --- | --- |
| `0 / 1` | `InvalidArgument: batch_size must be positive, got 0` |
| `-3 / 1` | `InvalidArgument: batch_size must be positive, got -3` |
| `0 / 0` | `InvalidArgument: batch_size must be positive, got 0`（顺序证据） |
| `2 / 0` | `InvalidArgument: micro_batch must be positive, got 0` |
| `2 / 3` | `InvalidArgument: micro_batch 3 exceeds batch_size 2` |
| `4 / 2` | no error（合法切片，跑完一个 epoch） |
| `3 / 3` | no error（`>` 留下的边界：相等 = 不切片） |

## 结果

- `1325 → 1328` 测试全绿。
- 新增 `train/accum_validated_batch_sprint190_wbtest.mbt`（3 条测试 / 7 组断言）。
- 版本 `0.1.346`。
- 该族到此三份全部有用例守着；下一轮若再遇到 `batch_size` 判据，应当先 grep 家族而不是
  再补第四份。
