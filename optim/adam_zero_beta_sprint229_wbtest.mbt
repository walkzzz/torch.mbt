///|
/// S229: `beta1 = 0` / `beta2 = 0` 是合法配置，但从来没有被构造过。
///
/// `Adam::new` 与 `adamw` 守的是半开区间 `[0, 1)`：
///
/// ```text
/// if !(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0)
/// ```
///
/// 既有用例（`optim/ctor_guard_wbtest.mbt:61`）只压了两端里的一端：`beta1 = 1.0`
/// 与 `beta2 = 1.5` 必须被拒。**下界 `0` 这个合法的端点从未被构造** —— 于是把
/// `>=` 改成 `>`（拒绝 `beta = 0`）没有任何用例会红，而 `beta1 = 0` 是「不要动量」
/// 这个常见配置。
///
/// 这一条同时钉住两件事：
///
/// - **接受面**：`beta1 = 0` / `beta2 = 0` 的 Adam 与 AdamW 都构造得出来；
/// - **行为面**：`beta = 0` 时 `m = g`、`v = g²`，偏差修正 `1 - 0^t = 1`，
///   于是第一步的更新就是 `lr·g / (|g| + eps)`，与 t 无关 —— 第二步的更新一模一样。
///
/// 取 `eps = 0.5`（沿 `eps > 0` 的合法面）让手算值全是精确二进制小数。

///|
fn zero_beta_param() -> @tensor.Tensor raise {
  let p = @tensor.Tensor::from_data([1.0], [1], requires_grad=true)
  p.set_grad([0.5])
  p
}

///|
test "adam and adamw accept beta of exactly zero, and the update ignores t" {
  // Adam：p = 1.0，g = 0.5，lr = 0.1，beta1 = beta2 = 0，eps = 0.5。
  //   m = 0·0 + 1·0.5 = 0.5，v = 0.25，bias1 = 1 - 0^t = 1，bias2 = 1
  //   m_hat = 0.5，v_hat = 0.25，denom = 0.5 + 0.5 = 1，update = 0.1·0.5 = 0.05
  let p = zero_beta_param()
  let opt = Adam::new([p], lr=0.1, beta1=0.0, beta2=0.0, eps=0.5)
  opt.step()
  assert_true(
    (p.get1(0) - 0.95).abs() < 1.0e-6,
    msg="after one step p = \{p.get1(0)}, want 0.95",
  )
  // 第二步的 m/v 与第一步相同（beta = 0 时两个累加器都不带旧值），偏差修正仍是 1，
  // 所以更新量不变；若把 `1 - beta^t` 写成 `beta^t`，这一步会与第一步不同。
  opt.step()
  assert_true(
    (p.get1(0) - 0.90).abs() < 1.0e-6,
    msg="after two steps p = \{p.get1(0)}, want 0.90",
  )
}

///|
test "adamw with beta of zero behaves like adam when decay is zero" {
  let p = zero_beta_param()
  let opt = adamw([p], lr=0.1, beta1=0.0, beta2=0.0, eps=0.5, weight_decay=0.0)
  opt.step()
  assert_true(
    (p.get1(0) - 0.95).abs() < 1.0e-6,
    msg="after one step p = \{p.get1(0)}, want 0.95",
  )
  // 负的 beta 仍然要被拒 —— 下界收紧不能顺手把「负值合法化」。
  let msg = try {
    ignore(Adam::new([p], lr=0.1, beta1=-0.1))
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
  assert_eq(msg, "Adam betas must be in [0, 1)")
}
