# S173 · 学习率判据的两条旁路

- 版本：0.1.329
- 发现阶段：pre-release
- 结论：修复并发布，1272/1272，门禁 29/29

## 一、恢复路径不判 lr

`SGD::load_state_json` / `Adam::load_state_json` / `RMSprop::load_state_json` 里，
其它超参全部走 `require_close`（与构造值不一致即拒），只有 `lr` 是直接赋值：

```moonbit
self.lr = state_number(obj, "lr")
```

因为 scheduler 会改 `lr`，所以它不能要求与构造值相等。**可移动被当成了不必检查。**

探针（`optim/probe_state_lr_sprint173_wbtest.mbt`，修复后已删）：

```
state lr=-0.5       -> accepted, p after step = 1.5        （grad 为 +1.0，正学习率应得 0.5）
state lr=0.0        -> accepted, p after step = 1
state lr=1e999      -> accepted, p after step = -Infinity
state lr=0.5 legal  -> accepted, p after step = 0.5
```

`-0.5` 不是「小一点的学习率」，它让下一步朝着梯度的反方向走。

## 二、七个入口放过 +inf

`SGD::new`、`Adam::new`、`adamw`、`RMSprop::new` 与三个 `set_learning_rate`，
判据一律是 `!(lr > 0.0)`。这个写法对 `+inf` 为假：

```
SGD::new lr=-0.5    -> InvalidArgument: SGD learning rate must be positive
SGD::new lr=inf     -> accepted
Adam::new lr=inf    -> accepted
RMSprop::new lr=inf -> accepted
```

## 三、修复

`optim/state.mbt` 新增：

```moonbit
fn state_lr(obj : Json) -> Double raise @core.TorchError {
  let lr = state_number(obj, "lr")
  if !(lr >= 0.0 && lr < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "optimizer state records lr=\{lr}, which is not a usable learning rate")
  }
  lr
}
```

`0.0` 放行是刻意的：cosine 的 `min_lr = 0` 是合法终点，从那里续训是真实发生过的状态。

`optim/groups.mbt` 新增 `pub fn judge_learning_rate(lr, what)`：先 `lr > 0.0`
（保留 `must be positive` 原文），再 `lr < 1.0 / 0.0`（`must be finite`）。顺序刻意的，
0 与负数继续报上一句。

七处调用点：`sgd.mbt:32`、`sgd.mbt:82`、`adam.mbt:35`、`adam.mbt:73`、`adam.mbt:118`、
`rmsprop.mbt:41`、`rmsprop.mbt:85`。

## 四、修复后复跑

```
state lr=-0.5       -> InvalidArgument: optimizer state records lr=-0.5, which is not a usable learning rate
state lr=0.0        -> accepted（允许：cosine 的 min_lr=0 是合法终点）
state lr=1e999      -> InvalidArgument: optimizer state records lr=Infinity, which is not a usable learning rate
SGD::new lr=inf     -> InvalidArgument: SGD learning rate must be finite
Adam::new lr=inf    -> InvalidArgument: Adam learning rate must be finite
RMSprop::new lr=inf -> InvalidArgument: RMSprop learning rate must be finite
```

## 五、用例

`optim/lr_judgement_sprint173_wbtest.mbt` 三条：

1. 三个优化器的负 `lr` 恢复都被拒，`+inf` 同句被拒并回报 `Infinity`；
2. `0.0` 被接受且参数不动，对照组 `0.5` 证明那一步确实跑了（否则「冻住」也可能只是 step 没执行）；
3. 七个入口的 `+inf` 全被拒，且 `0.0` / `-0.5` 的消息仍是 `must be positive`。

## 六、顺带抓到的流程缺陷

`check_errors` 红了两次，都不是代码错：

1. 把消息搬进 `judge_learning_rate` 之后，`docs/errors.md` 里三行仍写着实现位置
   `optim/sgd.mbt` / `optim/rmsprop.mbt`，而消息已经只在 `optim/groups.mbt` 里。
   门判据是「文档行的第一条实现位置里必须能找到消息原文」——所以三行合并为一条参数化行
   `{what} learning rate must be positive`，位置 `optim/groups.mbt`。
2. `optimizer state records lr=\{lr}, ...` 在文档里写成 `lr={lr}`，`includes` 判不中。
   文档锚点必须带源码里的反斜杠。

教训：**把消息收进 helper 会改变「消息在哪」这个事实，而文档记的是文件位置。**
