# S177 证据 — 计数器接受小数，`to_int()` 静默截断

日期 2026-12-26。基线 0.1.332（1282/1282），本轮 0.1.333（1285/1285）。

## 为什么查到这里

0.1.332 刚把 `optim` / `train` / `plateau` 三处计数器读取点的范围判据抽进
`core.count_fits_int32`，抽出来之后才看出它只回答了「装得下吗」，没回答
「是不是整数」。`Double::to_int` 两种失真——**饱和**与**截断**——上一版只堵了前者。

## 探针（`optim/probe_fraction_sprint177_wbtest.mbt`，实测后删除）

```
adam steps=1.9 -> no error
  state_json = {"format":"mtorch-optimizer/1","kind":"adam","steps":1,...}
plateau seen=2.7 -> no error
  seen = 2
```

修复后同一探针：

```
adam steps=1.9 -> optimizer state records 1.9 steps
  state_json = {...,"steps":0,...}
plateau seen=2.7 -> plateau state records seen=2.7
  seen = 0
plateau seen=3e9 -> plateau state records seen=3000000000
```

最后一行是回归护栏：整数越界仍走范围那句，没有因为新判据把两类混成一句。

## 危害为什么不是「差一点无所谓」

- `optim`：`steps` 决定 Adam 的偏差修正。`1.9 → 1` 与真的第 1 步没有区别，写回时
  `1.9` 已消失，事后无法从任何文件看出状态被改过。
- `train`：`step` / `epoch` 直接进 `WarmupCosineLR` 的 `step / total`、`StepLR` 的
  `step / step_size`。0.5 差一格就可能跨过档位边界，学习率曲线静默错位，而损失
  仍然会降——只是降向另一条路径。
- `plateau`：`bad` 与 `patience` 比较，`2.7 → 2` 会让降档晚一个 epoch。

## 同族先例（为什么这不是「新增严格要求」）

`nn/embed.mbt:32`、`nn/gather.mbt:54`、`nn/loss.mbt:28` 三处在用索引前都判
`raw != raw.floor()`。计数器和索引是同一个约束：它必须是一个整的个数。

## 修复

`core/shape.mbt::count_fits_int32` 加第三段 `value == value.floor()`。三个读取点
（`optim/state.mbt::state_steps`、`train/training_state.mbt::peek_in` 两个、
`optim/plateau_state.mbt` 四个）无一行改动，它们本来就调这一个判据——这正是
0.1.332 把判据抽出来的回报。

## 判据表（`core/count_int32_sprint177_wbtest.mbt`）

合法：`0.0`、`1.0`、`2147483647.0`（上界闭合）。
越界：`2147483648.0`、`3.0e9`、`+inf`。
小数：`1.9`、`0.5`。
负：`-1.0`、`-inf`。
非数：`NaN`（所有比较为假，必须显式落在这里，不能因为「没有大于上界」而放过）。

## 方法论语料

第四次同形状。前三次是「判据没写」，这一次是「判据写了但只写了一半」——而且
是上一轮刚抽出来的那个判据。教训：**抽判据之后要再问一遍「这个名字承诺了几件事」**。
`fits` 承诺了两件（装得下、不丢信息），实现只做了一件。
