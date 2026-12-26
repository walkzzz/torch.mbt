# S188 — 三个 `optim` trait 也站在 `&Trait` 的位置，也全是 `pub`

## 怎么找到的

S187 修 `nn.Module` 时把一条规则说出口了：

> **凡是收 `&Trait` 的公开 API，它的 `Trait` 必须是 `pub(open)`。**

规则一旦写成句子，剩下的就不是发现而是核对。核对方法是固定的：**在另一个包**里写一行
`impl @x.Trait for LocalStruct`，看编译器报不报 4145（`Cannot implement trait ... readonly`）。
读声明不如写这一行可靠——`pub` 与 `pub(open)` 的差别只在包外可见。

核对结果（`Select-String '^pub trait '` 扫 `optim/ nn/ train/`）：

| trait | 文件 | 谁收它 |
| --- | --- | --- |
| `Optimizer` | `optim/stepper.mbt:16` | `fit`、`train_epoch`、`fit_accum`、`fit_validated_accum`、`fit_regression_accum`、`fit_plateau*`、`fit_early*` —— 所有训练入口 |
| `OptimizerState` | `optim/stateful.mbt:9` | 「把优化器存下来」的调用方 |
| `LrSchedule` | `optim/schedule_trait.mbt:12` | `fit(..., schedule=)` 及全部 `fit_*` 变体 |

三个都是 `pub trait`。**后果比 S187 的 `Module` 更常见**：写不了 `Module` 意味着做不了
自定义层；写不了 `Optimizer` 意味着 LAMB、Adafactor、任何非四选一的更新式都做不了，而
「换优化器」是训练代码里最常被换的东西。

## 处置

三处 `pub trait` → `pub(open) trait`，各自加注释写明**后果**（不是只写结论）。

## 走通，而不只是打开

解锁扩展点却不用它驱动，等于换一种方式关门。新增
`train/custom_optimizer_sprint188_wbtest.mbt`：在 `train` 包里定义

- `S188Opt`：朴素 `p.data[i] = p.data[i] - lr * g[i]`，`steps` / `seen` 两个计数器；
- `S188Plan`：`rate_at(step) = 0.5 + bias - 0.1 * step`。

交 `fit` 跑两个 epoch（一个 batch 含全部四行），四条断言：

| 断言 | 挡住的假通过 |
| --- | --- |
| `steps == 2` | `fit` 收下了优化器却从不 `step` |
| `lr == 0.4` | `schedule` 被接受但 `set_learning_rate` 从未被写回（epoch 1 是最后一个） |
| `seen == 4` | `step` 被调用了，但每次 `p.grad` 都是 `None`（两参数 × 两 epoch） |
| 参数值变化 | 步数与梯度计数都对，而更新式其实没写进 `data` |

## 差点写错的地方（这轮最有用的教训）

第一版 fixture 用 `Linear(2, 1)` + 全 0 目标。跑出来：

```
s188 lr=0.4 steps=2 seen=4 before=-0.6808784604072571 after=-0.6808784604072571
```

`steps` 与 `seen` 都对，**参数分毫未变**。第一反应是「`p.data` 写入没传播」——于是做
`@optim.SGD` 对照组，结果同样不动，且实测 `grad0 == 0`。

原因：`C == 1` 时 softmax 恒为 1，`cross_entropy` 恒 0，梯度恒 0。**不是优化器的问题，
是 fixture 的问题。** 换成 `Linear(2, 2)` + `[0,0,1,1]` 后 `before != after`。

由此得到两条：

1. **验证「step 被调用」不能只看步数。** 零梯度下步数照涨、`Some(g)` 照样命中——因为
   `grad` 数组存在，只是全 0。必须断言参数值变了。
2. `C == 1` 是无分类信号的**数学边界**，不是实现缺陷（单 logit + sigmoid 是合法二分类
   写法）。按 S184 的口径：留档，不加判据。已写进 `docs/limits.md`。

## 结果

- `1322 → 1325` 测试全绿（3 条 / 6 组断言）。
- `docs/limits.md` 新增「单类输出没有分类信号」一行，并写明**为什么不加判据**。
- 版本 `0.1.344`。

## 下一步（同类核对的剩余部分）

`pub trait` 已扫完 `optim/ nn/ train/`，只剩 `optim` 这两个已修 + `nn.Module`（S187）。
跨包还要看：`@core` 里是否有 trait 被公开 API 收；`@ir` 的 `Backend` 类接口是否 `pub(open)`
（`plan(backends)` 收后端列表，用户写不了自己的后端就是另一道关闭的门）。后者是下一个
自然的候选。
