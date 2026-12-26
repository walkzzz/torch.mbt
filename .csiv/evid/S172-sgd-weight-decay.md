# S172（0.1.328）SGD 不判 weight_decay：唯一漏掉的那份实现

## 缺陷

`SGD::new` 判 `lr`、判 `momentum`、判 `nesterov && momentum == 0`，
**不判 `weight_decay`**。

同族的另外三个都拒这一条：

```
Adam wd=-0.5    -> InvalidArgument: Adam weight decay must not be negative
RMSprop wd=-0.5 -> InvalidArgument: RMSprop weight decay must not be negative
AdamW wd=-0.5   -> InvalidArgument: AdamW weight decay must not be negative
SGD wd=-0.5     -> accepted          <-- 这一份漏了
SGD wd=NaN      -> accepted
```

## 危害（实测，不是推理）

`step` 里算的是 `grad = grad + weight_decay * p`。负系数不是「少正则一点」，
是把权重推向增长：

```
p = 1.0 的参数，set_grad([0.0]) 显式零梯度
SGD::new([p], 1.0, weight_decay=-0.5) 走一步
  -> p = 1.5
```

「正则」让权重长了 50%。同一个参数、同一个零梯度，`weight_decay = +0.5` 得 `0.5`
——同一个算式、相反方向。

`NaN` 更安静：它过 `self.weight_decay != 0.0` 这个判断（`NaN != 0.0` 为真），
第一步就把每个参数写成 `NaN`。而 `NaN` loss 通常被当成数据、学习率或初始化的问题
去找，根因在构造函数里。

## 为什么踩空

S166 那轮体检的结论是「optim 的浮点判据已全部正向写法」，依据是扫了
`Adam` / `AdamW` / `RMSprop` / scheduler 各处。`SGD` 那一处的问题不是
**写法**（`!()` 还是 `<=`），而是**那条判据根本不存在**——扫「现有判据的写法」
看不见「缺席的判据」。与 0.1.325 的 `accum` 一族同形：`batching` / `evaluate` /
`confusion` / `regress` 都有，只有 `accum` 没有。

## 修复

`optim/sgd.mbt::SGD::new`：

```
if !(weight_decay >= 0.0) {
  raise @core.InvalidArgument("SGD weight decay must not be negative")
}
```

正向写法（`!(x >= 0.0)` 而非 `x < 0.0`）：`NaN` 与两侧比较都为假，只有正向写法
才三档一起挡。判据位置在 `nesterov` 之后——四个超参按「必须为正 / 必须在区间内 /
必须与 momentum 相容 / 必须非负」各自一句，与 `Adam` 的顺序一致。

## 回归

`optim/sgd_weight_decay_sign_sprint172_wbtest.mbt` 2 条：

1. `-0.5` 与 `NaN` 都被拒，消息一致；`0.0` 与 `+0.5` 仍能构造
2. 同参数同零梯度、`+0.5` 让 `1.0` 变 `0.5` —— 正面钉住「符号决定方向」

第 2 条是这次的关键：只写「负值被拒」等于只钉了门，没钉住门后面那个方向。

## 证据

```
moon test --target native                     1269 / 1269（新增 2 条）
.mbti diff                                     无
docs/errors.md                                 +1 行
node scripts/check_errors.mjs                  rc=0
pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly   29 / 29（bump 之前）
moon publish 0.1.328                           Server status: 200 OK
```

## 踩坑

- optim 包内 wbtest 不能用 `@optim.` 前缀（4037 package not imported），写 `SGD::new`
- 自写 `let ps = fn() raise { [...] }` 再喂给 `optim_error` 撞 4118（错误类型不是
  `@core.TorchError`）——内联字面量即可
- `assert_true(\n  expr\n  == "..."\n)` 撞 4014（二元运算符起行）——先 `let m = ...`
  再断言
- `p.zero_grad()` 是 `grad = None`，optimizer 会**整条跳过**这个参数（`match p.grad
  { None => () }`），要造「零梯度」得用 `set_grad([0.0])`；`zero_grad_values()` 才是
  「把已存在的梯度清零」
