///|
/// S67: the optimiser constructors and accessors no training script reaches.
///
/// Six uncovered lines in `optim/`, each one a different reason:
///   * `CosineAnnealingLR::new(base <= 0)` and the two `WarmupCosineLR::new`
///     guards (`base <= 0`, `warmup < 1`): the schedules are always built with a
///     positive rate and a sane warmup in a normal run, so the refusal branches
///     are only walked by a caller who made a configuration mistake.
///   * `ReduceLROnPlateau::new(patience < 0)` and `cooldown < 0`: same story for
///     the plateau.
///   * `ReduceLROnPlateau::base_lr()`: the rate the schedule started at, which no
///     caller had asked for because `lr()` gives the current one.
///   * `RMSprop::params()`: the list the optimizer was built on, returned by
///     value -- never called by any test.
///   * `LrSchedule for WarmupCosineLR`: every other schedule had at least one
///     trait-dispatch call; the warmup-cosine one was only ever called by name.
///   * `plateau_number`: the error arm for a document that carries the format
///     tag but is missing a numeric field.

///|
/// `NaN` for the positive-form checks: `NaN > 0.0` is false, so a guard written
/// as `!(base > 0.0)` must refuse it, while an out-of-range test would let it in.
fn nan_rate() -> Double {
  0.0 / 0.0
}

///|
test "the cosine schedules refuse a non-positive or NaN base and a short warmup" {
  let zero_cos = try {
    ignore(CosineAnnealingLR::new(0.0, t_max=10))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    zero_cos, "InvalidArgument: CosineAnnealingLR base learning rate must be positive",
  )
  let nan_cos = try {
    ignore(CosineAnnealingLR::new(nan_rate(), t_max=10))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    nan_cos, "InvalidArgument: CosineAnnealingLR base learning rate must be positive",
  )
  let zero_warm = try {
    ignore(WarmupCosineLR::new(0.0, warmup=2, t_max=10))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    zero_warm, "InvalidArgument: WarmupCosineLR base learning rate must be positive",
  )
  let short_warm = try {
    ignore(WarmupCosineLR::new(0.1, warmup=0, t_max=10))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    short_warm, "InvalidArgument: WarmupCosineLR warmup must be at least 1",
  )
  // The refusals are not to be confused with a valid warmup of one epoch.
  let ok = WarmupCosineLR::new(0.1, warmup=1, t_max=4)
  assert_eq(ok.lr(0), 0.1)
}

///|
test "the plateau refuses a negative patience and remembers the base rate it started at" {
  let neg = try {
    ignore(ReduceLROnPlateau::new(0.1, patience=-1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(neg, "InvalidArgument: plateau patience must not be negative")
  let neg_cool = try {
    ignore(ReduceLROnPlateau::new(0.1, cooldown=-1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(neg_cool, "InvalidArgument: plateau cooldown must not be negative")
  let s = ReduceLROnPlateau::new(0.2, factor=0.5, patience=1)
  assert_eq(s.base_lr(), 0.2)
  assert_eq(s.lr(), 0.2)
  // Two bad epochs in a row (patience is one) halve the current rate; the base
  // stays what it was, so a caller can still say where the schedule began.
  ignore(s.observe(1.0))
  ignore(s.observe(1.0))
  ignore(s.observe(1.0))
  assert_true(s.lr() < 0.2)
  assert_eq(s.base_lr(), 0.2)
}

///|
test "RMSprop returns the parameter list it was built on" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let b = @tensor.Tensor::from_data([3.0], [1])
  let opt = RMSprop::new([a, b], lr=0.01)
  let params = opt.params()
  assert_eq(params.length(), 2)
  assert_eq(params[0].data[0], 1.0)
  assert_eq(params[1].data[0], 3.0)
  // Same tensors, not copies: a write through the list is seen by the tensor the
  // caller still holds (and by `step`, which reads the same buffers).
  params[0].data[0] = 1.5
  assert_eq(a.data[0], 1.5)
}

///|
test "WarmupCosineLR answers through the LrSchedule trait the same as by name" {
  let s = WarmupCosineLR::new(0.1, warmup=2, t_max=6)
  let as_trait : &LrSchedule = s
  for step in [-1, 0, 1, 2, 3, 5, 9] {
    assert_eq(as_trait.rate_at(step), s.lr(step))
  }
  // And the trait value is a pure function of the step: the same step asked
  // twice gives the same rate.
  assert_eq(as_trait.rate_at(2), as_trait.rate_at(2))
}

///|
test "a plateau document with the format tag but no numeric field is refused by name" {
  let missing = try {
    ReduceLROnPlateau::new(0.1).load_state_json(
      "{\"format\":\"mtorch-plateau/1\"}",
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(missing, "IoError: plateau state has no numeric field base")
}
