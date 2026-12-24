///|
/// S83: every range test in the optimizer package was written as
/// "reject if out of range", and `NaN` is not out of range -- every comparison
/// against it is false. So `SGD::new(ps, 0.1, momentum=0.0 / 0.0)` built an
/// optimizer whose momentum buffer is `NaN` after the first step, and since the
/// update is `p = p - lr * v`, one step is enough to make every parameter `NaN`.
///
/// The same shape appears five times in `RMSprop::new`, twice in `SGD::new`,
/// twice in `Adam::new`, and in all three `set_learning_rate`s. S82 fixed this
/// on `BatchNorm2d::new` by writing the range positively (`!(x >= lo && x <= hi)`
/// is true for `NaN`); this round does the same for the optimizers.
///
/// `Adam` was a step further back: `eps` and `weight_decay` were not checked at
/// all, so `Adam::new(ps, lr=0.1, eps=-1.0)` divided by a negative epsilon and
/// `weight_decay=-1.0` rewarded the weights for growing.

///|
test "SGD refuses a NaN rate instead of poisoning every parameter" {
  let ps = opt_params()
  assert_eq(
    optim_error(() => ignore(SGD::new(ps, 0.0 / 0.0))),
    "SGD learning rate must be positive",
  )
  let opt = SGD::new(ps, 0.1, momentum=0.9)
  assert_eq(
    optim_error(() => opt.set_learning_rate(0.0 / 0.0)),
    "SGD learning rate must be positive",
  )
  // The refusal must leave the live rate alone.
  assert_eq(opt.learning_rate(), 0.1)
}

///|
test "SGD refuses a NaN momentum, which the [0, 1) test used to let through" {
  let ps = opt_params()
  assert_eq(
    optim_error(() => ignore(SGD::new(ps, 0.1, momentum=0.0 / 0.0))),
    "SGD momentum must be in [0, 1)",
  )
  // The bounds themselves are unchanged: 0.0 is in.
  let mut built = 0
  try {
    ignore(SGD::new(ps, 0.1, momentum=0.0))
    built = built + 1
  } catch {
    _ => ()
  }
  assert_eq(built, 1)
}

///|
test "RMSprop refuses a NaN in each of its five bounds" {
  let ps = opt_params()
  let nan = 0.0 / 0.0
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, lr=nan))),
    "RMSprop learning rate must be positive",
  )
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, alpha=nan))),
    "RMSprop alpha must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, eps=nan))),
    "RMSprop epsilon must be positive",
  )
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, weight_decay=nan))),
    "RMSprop weight decay must not be negative",
  )
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, momentum=nan))),
    "RMSprop momentum must be in [0, 1)",
  )
  let rms = RMSprop::new(ps, lr=0.01)
  assert_eq(
    optim_error(() => rms.set_learning_rate(nan)),
    "RMSprop learning rate must be positive",
  )
  assert_eq(rms.learning_rate(), 0.01)
}

///|
test "Adam refuses a NaN rate or beta, and now checks eps and weight decay" {
  let ps = opt_params()
  let nan = 0.0 / 0.0
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=nan))),
    "Adam learning rate must be positive",
  )
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=0.1, beta1=nan))),
    "Adam betas must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=0.1, beta2=nan))),
    "Adam betas must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=0.1, eps=-1.0))),
    "Adam epsilon must be positive",
  )
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=0.1, eps=nan))),
    "Adam epsilon must be positive",
  )
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=0.1, weight_decay=-0.5))),
    "Adam weight decay must not be negative",
  )
  assert_eq(
    optim_error(() => ignore(adamw(ps, lr=0.1, weight_decay=nan))),
    "AdamW weight decay must not be negative",
  )
  // AdamW had no bound checks of its own beyond the rate.
  assert_eq(
    optim_error(() => ignore(adamw(ps, lr=0.1, beta1=1.0))),
    "AdamW betas must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(adamw(ps, lr=0.1, eps=-1.0))),
    "AdamW epsilon must be positive",
  )
  let adam = Adam::new(ps, lr=0.01)
  assert_eq(
    optim_error(() => adam.set_learning_rate(nan)),
    "Adam learning rate must be positive",
  )
  assert_true((adam.learning_rate() - 0.01).abs() < 1.0e-15)
}

///|
test "the clipping bounds refuse NaN too" {
  let ps = opt_params()
  assert_eq(
    optim_error(() => ignore(clip_grad_norm(ps, 0.0 / 0.0))),
    "clip_grad_norm requires a positive max_norm",
  )
  assert_eq(
    optim_error(() => ignore(clip_grad_value(ps, 0.0 / 0.0))),
    "clip_grad_value requires a positive max_value",
  )
}

///|
test "the ordinary values still build" {
  let ps = opt_params()
  ignore(SGD::new(ps, 0.1, momentum=0.9))
  ignore(SGD::new(ps, 0.1, momentum=0.0))
  ignore(RMSprop::new(ps, lr=0.01))
  ignore(Adam::new(ps, lr=0.01))
  ignore(adamw(ps, lr=0.01))
}
