///|
/// S213: 第 0 个 epoch 的速率必须**逐位**等于 `base`。
///
/// 两个日程器都有 `if epoch <= 0 { return self.base }` 的早退。变异到 `<` 之后：
///
/// - `ExponentialLR` 仍返回 `base`：IEEE 754 规定 `pow(g, 0) == 1.0`（对任何 `g`，
///   含 NaN 之外的有限值），`base * 1.0 == base`，所以那一条是**等价变异体**——
///   这里照样钉住它，但结论不是「补了断言就不该存活」。
/// - `CosineAnnealingLR` 会走公式：`min_lr + (base - min_lr) * (1 + cos 0) / 2`，
///   而 `cos 0 == 1.0`、`* 2 / 2` 是精确的，于是它退化成 `min_lr + (base - min_lr)`
///   ——这在部分 `(base, min_lr)` 上**不是** `base`，差 1 ulp。下面的两组数就是
///   实测出来的 1-ulp 对（一个偏大、一个偏小），所以这条用例能把它分开。
///
/// 训练循环几乎都从 epoch 0 开始，「第一步的速率」比后面任何一步都更容易被看见：
/// 1 ulp 不可见，但「lr(0) 与 base 逐位相同」是这条早退承诺的全部内容。
test "第 0 个 epoch 的速率逐位等于 base" {
  // 公式会给出 base + 1 ulp 的那一组
  let above = CosineAnnealingLR::new(
    0.1199045109325068,
    t_max=10,
    min_lr=0.05731828245026754,
  )
  assert_eq(above.lr(0), 0.1199045109325068)
  // 公式会给出 base - 1 ulp 的那一组
  let below = CosineAnnealingLR::new(
    0.7320846591262061,
    t_max=4,
    min_lr=0.09635513716836891,
  )
  assert_eq(below.lr(0), 0.7320846591262061)
  // 负 epoch 与 0 同口径：早退，不外推
  assert_eq(above.lr(-3), 0.1199045109325068)
  assert_eq(below.lr(-1), 0.7320846591262061)
  // 指数日程器的 0/负 epoch 同一条承诺（对 `<` 不敏感，见文件头）
  let exp = ExponentialLR::new(0.25, gamma=0.5)
  assert_eq(exp.lr(0), 0.25)
  assert_eq(exp.lr(-2), 0.25)
  // 走过 epoch 0 之后必须真的开始衰减，否则上面几条可以由「永远返回 base」满足
  assert_true(exp.lr(1) < 0.25)
  assert_true(above.lr(1) < 0.1199045109325068)
}
