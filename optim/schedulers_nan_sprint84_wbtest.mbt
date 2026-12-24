///|
/// S84: the same shape as S83, in the schedulers and the `lr_scale` helpers.
/// `base <= 0.0`, `gamma <= 0.0 || gamma > 1.0`, `factor <= 0.0 || factor >= 1.0`
/// and `scale <= 0.0` are all false for `NaN`, so a `NaN` base rate or a `NaN`
/// gamma built a scheduler that multiplies the learning rate by `NaN` on its
/// first step -- after which no rate can be recovered.
fn sched_error(f : () -> Unit raise @core.TorchError) -> String {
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
fn sched_params() -> Array[@tensor.Tensor] raise @core.TorchError {
  [@tensor.ones([2]), @tensor.ones([3])]
}

///|
test "StepLR and ExponentialLR refuse a NaN base rate" {
  assert_eq(
    sched_error(() => ignore(StepLR::new(0.0 / 0.0, step_size=2))),
    "StepLR base learning rate must be positive",
  )
  assert_eq(
    sched_error(() => ignore(ExponentialLR::new(0.0 / 0.0, gamma=0.9))),
    "ExponentialLR base learning rate must be positive",
  )
}

///|
test "the two gamma bounds refuse NaN" {
  assert_eq(
    sched_error(() => ignore(StepLR::new(0.1, step_size=2, gamma=0.0 / 0.0))),
    "StepLR gamma must be in (0, 1]",
  )
  assert_eq(
    sched_error(() => ignore(ExponentialLR::new(0.1, gamma=0.0 / 0.0))),
    "ExponentialLR gamma must be in (0, 1]",
  )
}

///|
test "the plateau scheduler refuses a NaN base and a NaN factor" {
  assert_eq(
    sched_error(() => ignore(ReduceLROnPlateau::new(0.0 / 0.0))),
    "plateau base learning rate must be positive",
  )
  assert_eq(
    sched_error(() => ignore(ReduceLROnPlateau::new(0.1, factor=0.0 / 0.0))),
    "plateau factor must be in (0, 1)",
  )
}

///|
test "the lr_scale helpers refuse NaN instead of scaling by it" {
  let ps = sched_params()
  assert_eq(
    sched_error(() => ignore(uniform_lr_scale(ps, 0.0 / 0.0))),
    "lr_scale entries must be positive, got NaN",
  )
  let groups : Array[(Int32, Double)] = [(1, 0.5), (1, 0.0 / 0.0)]
  assert_eq(
    sched_error(() => ignore(grouped_lr_scale(ps, groups))),
    "lr_scale entries must be positive, got NaN",
  )
}

///|
test "the ordinary values still build" {
  ignore(StepLR::new(0.1, step_size=2))
  ignore(StepLR::new(0.1, step_size=2, gamma=1.0))
  ignore(ExponentialLR::new(0.1, gamma=0.5))
  ignore(ReduceLROnPlateau::new(0.1, factor=0.1))
  let ps = sched_params()
  let scales = uniform_lr_scale(ps, 1.0)
  assert_eq(scales.length(), 2)
}
