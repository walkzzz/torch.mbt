///|
/// S82: the two hyperparameters of `BatchNorm2d::new` have a range, and nothing
/// checked it. S81 stopped a `NaN` that arrived through the *data* (an empty
/// batch divided zero by zero); this is the same number arriving through the
/// *constructor*, one step earlier and reachable from every caller.
///
/// Measured on 0.1.230 before the guard:
///
/// - `momentum = 2.0` folds `(1 - m) * old + m * mu` = `-old + 2 * mu`, which
///   overshoots and flips sign: `[1, 3]` -> 4.0, then `[5, 5]` -> 6.0, then
///   `[1, 1]` -> -4.0. The running mean walks away from the data in alternating
///   directions until it overflows.
/// - `momentum = -0.5` points the estimate the opposite way: `[1, 3]` folds to
///   -1.0, a mean the batch never had.
/// - `momentum = NaN` injects `NaN` in a single step -- exactly the one-way
///   pollution S81 closed on the data side.
/// - `eps = -1.0` makes `sqrt(running_var + eps)` imaginary; `ops.sqrt` reports
///   that honestly as `NaN`, so eval divides zero by zero and the whole layer
///   comes out `NaN`.
/// - `eps = NaN` does the same through the denominator directly.
///
/// `eps = 0.0` stays legal: it is the value three earlier rounds use to pin the
/// exact arithmetic (`eps` is an underflow guard, not a requirement), and the
/// reference implementation accepts it too. The bounds are `momentum in [0, 1]`
/// and `eps >= 0`, both finite; `!(x >= lo)` also rejects `NaN` without a
/// separate branch.

///|
test "momentum above one is refused instead of overshooting" {
  let msg = try {
    ignore(BatchNorm2d::new(1, momentum=1.5))
    ""
  } catch {
    e => e.to_str()
  }
  // Before: the layer was built and every fold overshot by half a step.
  assert_eq(
    msg, "InvalidArgument: BatchNorm2d momentum must be in [0, 1], got 1.5",
  )
}

///|
test "a negative momentum is refused instead of pointing the estimate backwards" {
  let msg = try {
    ignore(BatchNorm2d::new(1, momentum=-0.1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: BatchNorm2d momentum must be in [0, 1], got -0.1",
  )
}

///|
test "a NaN momentum is refused instead of poisoning the mean" {
  let msg = try {
    ignore(BatchNorm2d::new(1, momentum=0.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: BatchNorm2d momentum must be in [0, 1], got NaN",
  )
}

///|
test "a negative eps is refused instead of making the denominator imaginary" {
  let msg = try {
    ignore(BatchNorm2d::new(1, eps=-1.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: BatchNorm2d eps must be finite and non-negative, got -1",
  )
}

///|
test "a NaN eps is refused for the same reason" {
  let msg = try {
    ignore(BatchNorm2d::new(1, eps=0.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: BatchNorm2d eps must be finite and non-negative, got NaN",
  )
}

///|
test "BatchNorm1d inherits both bounds" {
  let bad_momentum = try {
    ignore(BatchNorm1d::new(2, momentum=2.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    bad_momentum, "InvalidArgument: BatchNorm2d momentum must be in [0, 1], got 2",
  )
  let bad_eps = try {
    ignore(BatchNorm1d::new(2, eps=-0.5))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    bad_eps, "InvalidArgument: BatchNorm2d eps must be finite and non-negative, got -0.5",
  )
}

///|
test "the bounds are closed: zero and one still build, and fold as before" {
  // `eps = 0.0` is what S77/S81 pin the exact arithmetic with.
  let frozen = BatchNorm2d::new(1, eps=0.0, momentum=0.0)
  frozen.update_running(@tensor.Tensor::from_data([1.0, 3.0], [1, 1, 1, 2]))
  assert_eq(frozen.running_mean.data[0], 0.0)
  // `momentum = 1.0` replaces the statistic, as S77 expects.
  let replace = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  replace.update_running(@tensor.Tensor::from_data([1.0, 3.0], [1, 1, 1, 2]))
  assert_eq(replace.running_mean.data[0], 2.0)
  assert_eq(replace.running_var.data[0], 2.0)
  // The defaults are inside the bounds too.
  let plain = BatchNorm2d::new(3)
  assert_eq(plain.eps, 1.0e-5)
  assert_eq(plain.momentum, 0.1)
}
