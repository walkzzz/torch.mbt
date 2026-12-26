# S175 · 检查点里两个计数器的半边判据

- 版本：0.1.331
- 发现阶段：pre-release
- 结论：修复并发布，1279/1279，门禁 29/29

## 一、S174 修了 optim 的 steps，train 的 step/epoch 是同一形状

S174 修完 optimizer 的 `steps`（`inf.to_int()` 饱和成 2147483647）之后，同族对照的
下一个自然落点是「还有谁把 Double 转 Int32」。`train/training_state.mbt::peek_in`
就是：

```moonbit
if step < 0.0 {
  raise @core.InvalidArgument("training state records \{step} steps")
}
if epoch < 0.0 { ... }
```

**上一轮只修了其中一处，两个文件判的是同一个量。**

## 二、探针实测（已删）

用 `save` 生成一份合法文档，把 `"step":0` 替换掉再 `peek`：

```
step=1e999  epoch=0      -> no error, peeked = 2147483647/0
step=0      epoch=1e999  -> no error, peeked = 0/2147483647
step=1e999  epoch=1e999  -> no error, peeked = 2147483647/2147483647
step=3e9    epoch=0      -> no error, peeked = 2147483647
step=-5     epoch=0      -> InvalidArgument: training state records -5 steps
```

`3e9` 这一条是新增的认知：它**有限、非负、是合法 JSON 数字**，`+inf` 不是唯一
漏网的形状。判据必须一起写上界。

## 三、危害

续训从「第 2147483647 步」开始。所有读这个位置的调度器：

- `WarmupCosineLR` 的 `step / total` → 进度远超 1，余弦已走完
- `StepLR` 的 `step / step_size` → 已经除到底

于是学习率曲线静默错位，训练照常往下跑，日志上看不出异常——只有 loss 曲线对不上，
而那通常是最后才被怀疑的地方。

## 四、修复

`train/training_state.mbt::peek_in`：两个计数器都改成 `0 <= x < 2^31`。负数沿用原句
`training state records \{step} steps` / `\{epoch} epochs`。

## 五、用例

`train/training_step_bounds_sprint175_wbtest.mbt` 三条：

1. `1e999` 在 `step` 与 `epoch` 上分别被拒，消息分开；
2. `3e9` 被拒（消息带原值 `3000000000`），`-5` 仍是原句；
3. 边界：`2147483647` 合法、`2147483648` 被拒——上界是严格小于。

## 六、教训

**「修一处」不等于「修一类」。** S174 的修复本身是对的，但它只覆盖了 optim 的
`steps`；`train` 的 `step`/`epoch` 用的是同一个 `to_int()`、同一个 `Int32`、同一个
半边判据，位置在另一个包里，上一轮的 deferred 也没提到它。同族对照要在**修完之后**
再扫一遍「谁还在用同一个转换」，而不是只在选题时扫一次。

另一条：`+inf` 不是唯一漏网形状。**任何有限但超出目标类型范围的值都会饱和**，
所以判据必须写上界，不能只写「非有限」。
