///|
/// S238: RMSprop 的两格 —— `alpha` 的下界 `0` 是合法值，`eps` 是**加**在分母上。
///
/// `optim/rmsprop.mbt`
///
/// ```text
/// :42   if !(alpha >= 0.0 && alpha < 1.0)                    // alpha = 0 合法
/// :121  let update = grad / (avg[i].sqrt() + self.eps)        // eps 是加法项
/// ```
///
/// `:42` 的 `>=` 改成 `>` 之后存活：`alpha = 0` 从「合法下界」变成「被拒」，
/// 而既有用例的 `alpha` 都是 0.99 / 0.5 —— 中间值，两个端点都没碰过。
///
/// `:121` 的 `+` 改成 `-` 之后存活：既有断言是「第一步的步长与梯度尺度无关」
/// 与「稳定后每步走 `lr`」。这两条在 `eps` 的符号上都不敏感 ——
/// 它们把 `eps` 与 `sqrt(avg)` 的相对大小当作噪声（`eps = 1e-8`，容差 `1e-5`），
/// 于是 `+` 与 `-` 都满足。要杀它只能把 `eps` 调大到两项可比、再用闭式比对。

///|
fn s238_rmsprop_step(
  alpha : Double,
  eps : Double,
  grad : Double,
) -> Double raise @core.TorchError {
  let w = scalar_param(1.0)
  let opt = RMSprop::new(
    [w],
    lr=1.0,
    alpha~,
    eps~,
    momentum=0.0,
    weight_decay=0.0,
  )
  w.set_grad([grad])
  opt.step()
  w.data[0]
}

///|
fn s238_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    e => e.to_str()
  }
}

///|
test "alpha = 0 is the legal lower bound, alpha = 1 and -0.1 are not" {
  // alpha = 0：平均量退化为 `g^2`，一步之后 w = 1 - lr / (|g| + eps)。
  // `>= 0` 改成 `> 0` 之后这里会先抛 InvalidArgument。
  let w = s238_rmsprop_step(0.0, 0.5, 1.0)
  assert_true(
    (w - (1.0 - 1.0 / 1.5)).abs() < 1.0e-6,
    msg="alpha = 0 moved the weight to \{w}, expected 0.3333",
  )
  // 两个非法端点仍被拒：上界 1.0 与负值。
  let bad = scalar_param(1.0)
  assert_true(
    s238_err(() => {
      ignore(
        RMSprop::new(
          [bad],
          lr=1.0,
          alpha=1.0,
          eps=1.0e-8,
          momentum=0.0,
          weight_decay=0.0,
        ),
      )
    }) ==
    "InvalidArgument: RMSprop alpha must be in [0, 1)",
    msg="alpha = 1 was not refused",
  )
  assert_true(
    s238_err(() => {
      ignore(
        RMSprop::new(
          [bad],
          lr=1.0,
          alpha=-0.1,
          eps=1.0e-8,
          momentum=0.0,
          weight_decay=0.0,
        ),
      )
    }) ==
    "InvalidArgument: RMSprop alpha must be in [0, 1)",
    msg="alpha = -0.1 was not refused",
  )
}

///|
test "eps enters the denominator as a sum, not a difference" {
  // 把 eps 调大到与 sqrt(avg) 可比，闭式才有分辨力：
  // avg = g^2（alpha = 0）、sqrt(avg) = |g| = 1，于是 update = 1 / (1 ± eps)。
  let plus = s238_rmsprop_step(0.0, 0.5, 1.0)
  assert_true(
    (plus - (1.0 - 1.0 / 1.5)).abs() < 1.0e-6,
    msg="eps = 0.5 gave \{plus}, expected 1 - 1/1.5",
  )
  // 同一个 eps、换一个梯度方向：|g| = 2 时 update = 2 / (2 + 0.5) = 0.8。
  let big = s238_rmsprop_step(0.0, 0.5, 2.0)
  assert_true(
    (big - (1.0 - 2.0 / 2.5)).abs() < 1.0e-6,
    msg="eps = 0.5, g = 2 gave \{big}, expected 1 - 0.8",
  )
  // 与「减」的版本直接对照：1 / (1 - 0.5) = 2，会把权重推到 -1，
  // 这两个数不接近，任何容差都分得开。
  assert_true(
    (plus - -1.0).abs() > 1.0,
    msg="the additive and subtractive denominators are indistinguishable",
  )
}
