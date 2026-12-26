# S174 · 恢复路径不看缓冲里的值

- 版本：0.1.330
- 发现阶段：pre-release
- 结论：修复并发布，1276/1276，门禁 29/29

## 一、同族对照找出来的缺口

`state.mbt` 里 `check_buffer_layout` 数了「有几个数」，从没看「那几个数是什么」。
同族的 `RMSprop` 有一句自己的值判据：

```moonbit
if square_avg[i][j] < 0.0 {
  raise @core.InvalidArgument("optimizer state square_avg[\{i}][\{j}] is negative")
}
```

`Adam` 的 `v` 是**同一个二阶矩换个名字**，一句都没有。

## 二、探针实测（已删）

```
adam v=-1.0        -> accepted, p after step = NaN
adam v=1e999(inf)  -> accepted, p after step = 1        （更新量变 0，冻死）
adam v="NaN"       -> accepted, p after step = NaN
adam v="-Infinity" -> accepted, p after step = NaN
adam steps=1e999   -> accepted, steps 读回 = 2147483647
sgd velocity=inf   -> accepted, p after step = -Infinity
rmsprop square_avg=1e999 -> accepted
rmsprop square_avg=-1    -> optimizer state square_avg[0][0] is negative   （对照）
```

`"NaN"` / `"-Infinity"` 能进来，是因为 `state_buffers` 走 `@tensor.json_double`，
特意读张量编码器写出的字符串哨兵——**发散那一轮的检查点里正是这些**。

`steps=1e999` 进来后 `inf.to_int()` 饱和成 `2147483647`，之后 Adam 的偏差修正
恒为 1，步长永远等于第一步。

## 三、第一版修复撞了既有规格

第一版按「所有缓冲都要有限」写，两条既有测试立刻红：

- `optim/nonfinite_state_wbtest.mbt:17` moments that went non-finite survive a state round trip
- `optim/nonfinite_state_wbtest.mbt:36` a velocity buffer that went non-finite survives an SGD round trip

这是 S64 的规格，理由写在文件头：**发散之后 moment 是唯一的记录**，必须能读回。
规格与我的判据冲突，按不可协商规则第 5 条停下来，没有删测试。

## 四、最终修复：只判符号

`optim/state.mbt` 新增 `check_second_moment(buffers, key)`，逐元素判 `< 0.0`，
`v` 与 `square_avg` 共用；`RMSprop` 的内联扫描删掉，消息一字不变。

`optim/state.mbt` 新增 `state_steps(obj)`：`0 <= steps < 2^31`，否则
`optimizer state records \{steps} steps`（负数沿用原句）。

为什么只判符号：

- 负数**不可能**由 `step` 产生——平方梯度只加不减。它只能来自手改或别的工具。
- `NaN` / `+inf` 是发散的**真实痕迹**，S64 要求可读。`v = inf` 让下一步更新为 0，
  那是 Adam 在「这个矩开不出根」时的诚实表现，而不需要新的判据。
- `-Infinity` 落在 `< 0.0` 里被顺带挡住。

`m` 是一阶矩，有方向，判据不外溢。

## 五、用例

`optim/state_second_moment_sprint174_wbtest.mbt` 四条：

1. Adam 的 `v=-1.0` 与 RMSprop 的 `square_avg=-1.0` 报同一句话；
2. 负 `m` 仍被接受且读回来就是 `-0.5`（防止判据过界）；
3. `steps=1e999` 与 `steps=-1` 分别被拒，消息不同；
4. 发散的 `v=inf` 仍可读、续训后参数保持不动（钉住 S64 那一侧，防止后来者加 `finite` 把它破坏）。

## 六、教训

**「同族里谁判了、谁没判」是这一族缺陷唯一稳定的发现方式。** `RMSprop` 的
`square_avg` 判据就是 Adam `v` 的现成模板——同一物理量，两个名字，一处有门一处没门。
而修复必须同时回答反方向：**这条判据会不会把 S64 的规格挡住**。挡住就说明线画错了，
不是测试错了。
