///|
/// The schedules already had a "does it raise" test for some of their guards, but
/// three constructors had guards that no test ever reached, and none of the
/// existing checks read the message.  A guard that raises the wrong reason is a
/// guard that will be "fixed" by the next person who trips over it.
test "the remaining schedule guards raise with their own message" {
  let bad_gamma = try {
    ignore(StepLR::new(0.1, step_size=2, gamma=0.0))
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(bad_gamma, "StepLR gamma must be in (0, 1]")
  let bad_base = try {
    ignore(ExponentialLR::new(0.0, gamma=0.5))
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(bad_base, "ExponentialLR base learning rate must be positive")
  let bad_ratio = try {
    ignore(ExponentialLR::new(0.1, gamma=1.5))
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(bad_ratio, "ExponentialLR gamma must be in (0, 1]")
  let bad_span = try {
    ignore(CosineAnnealingLR::new(0.1, t_max=0))
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(bad_span, "CosineAnnealingLR t_max must be at least 1")
}

///|
/// `gamma == 1` is the boundary the message advertises as legal: no decay, and it
/// has to keep working rather than be refused by an off-by-one comparison.
test "a gamma of one is accepted and leaves the rate alone" {
  let flat = StepLR::new(0.2, step_size=3, gamma=1.0)
  assert_true(flat.lr(0) == 0.2)
  assert_true(flat.lr(7) == 0.2)
  let exp = ExponentialLR::new(0.2, gamma=1.0)
  assert_true(exp.lr(5) == 0.2)
}
