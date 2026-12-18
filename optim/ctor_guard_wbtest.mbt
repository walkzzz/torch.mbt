///|
/// Every optimizer in the package refuses its own invalid hyperparameters, and
/// those refusals are the only place the rounding rules are written down: a
/// momentum of exactly `1.0` is out, a beta of exactly `1.0` is out, an epsilon
/// of `0` is out. Until now the constructors had only ever been called with
/// valid values, so every one of those messages was untested - a copy-paste of
/// the wrong bound would have gone unnoticed.
///
/// The clipping helpers are in the same position: a non-positive `max_norm` has
/// to be refused rather than silently turned into a division by zero.
fn optim_error(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
fn opt_params() -> Array[@tensor.Tensor] raise @core.TorchError {
  [@tensor.ones([2, 2], requires_grad=true)]
}

///|
test "sgd refuses its three bounds and its setter refuses the same rate" {
  let ps = opt_params()
  assert_eq(
    optim_error(() => ignore(SGD::new(ps, 0.0))),
    "SGD learning rate must be positive",
  )
  assert_eq(
    optim_error(() => ignore(SGD::new(ps, -0.1))),
    "SGD learning rate must be positive",
  )
  // The upper bound is inclusive-exclusive: 1.0 is out, 0.999 is in.
  assert_eq(
    optim_error(() => ignore(SGD::new(ps, 0.1, momentum=1.0))),
    "SGD momentum must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(SGD::new(ps, 0.1, momentum=-0.5))),
    "SGD momentum must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(SGD::new(ps, 0.1, nesterov=true))),
    "Nesterov momentum requires a non-zero momentum",
  )
  let opt = SGD::new(ps, 0.1, momentum=0.9)
  assert_eq(
    optim_error(() => opt.set_learning_rate(0.0)),
    "SGD learning rate must be positive",
  )
  // The refusal must leave the live rate alone.
  assert_eq(opt.learning_rate(), 0.1)
}

///|
test "adam and adamw refuse a bad rate and a beta of one" {
  let ps = opt_params()
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=0.0))),
    "Adam learning rate must be positive",
  )
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=0.1, beta1=1.0))),
    "Adam betas must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(Adam::new(ps, lr=0.1, beta2=1.5))),
    "Adam betas must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(adamw(ps, lr=-1.0))),
    "AdamW learning rate must be positive",
  )
  let adam = Adam::new(ps, lr=0.01)
  assert_eq(
    optim_error(() => adam.set_learning_rate(0.0)),
    "Adam learning rate must be positive",
  )
  assert_true((adam.learning_rate() - 0.01).abs() < 1.0e-15)
}

///|
test "rmsprop refuses all five of its hyperparameters" {
  let ps = opt_params()
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, lr=0.0))),
    "RMSprop learning rate must be positive",
  )
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, alpha=1.0))),
    "RMSprop alpha must be in [0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, eps=0.0))),
    "RMSprop epsilon must be positive",
  )
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, weight_decay=-0.1))),
    "RMSprop weight decay must not be negative",
  )
  assert_eq(
    optim_error(() => ignore(RMSprop::new(ps, momentum=1.0))),
    "RMSprop momentum must be in [0, 1)",
  )
  let rms = RMSprop::new(ps, lr=0.01)
  assert_eq(
    optim_error(() => rms.set_learning_rate(0.0)),
    "RMSprop learning rate must be positive",
  )
}

///|
test "both clipping helpers refuse a non-positive bound before touching a gradient" {
  let p = @tensor.ones([2, 2], requires_grad=true)
  let ps = [p]
  assert_eq(
    optim_error(() => ignore(clip_grad_norm(ps, 0.0))),
    "clip_grad_norm requires a positive max_norm",
  )
  assert_eq(
    optim_error(() => ignore(clip_grad_norm(ps, -1.0))),
    "clip_grad_norm requires a positive max_norm",
  )
  assert_eq(
    optim_error(() => ignore(clip_grad_value(ps, 0.0))),
    "clip_grad_value requires a positive max_value",
  )
  // No gradient has been written, and the refusal must not fabricate one.
  assert_true(p.grad is None)
}

///|
test "the plateau scheduler refuses a non-positive base and a factor of one" {
  assert_eq(
    optim_error(() => ignore(ReduceLROnPlateau::new(0.0))),
    "plateau base learning rate must be positive",
  )
  assert_eq(
    optim_error(() => ignore(ReduceLROnPlateau::new(0.1, factor=1.0))),
    "plateau factor must be in (0, 1)",
  )
  assert_eq(
    optim_error(() => ignore(ReduceLROnPlateau::new(0.1, patience=-1))),
    "plateau patience must not be negative",
  )
}
