///|
test "fast_tanh tracks the reference over the whole range" {
  let mut worst = 0.0
  for i in 0..<=400 {
    let x = -12.0 + i.to_double() * 0.06
    let err = (fast_tanh(x) - @math.tanh(x)).abs()
    if err > worst {
      worst = err
    }
  }
  assert_true(worst < 1.0e-7, msg="tanh worst=\{worst}")
}

///|
test "fast_tanh hits the exact special values" {
  assert_true(fast_tanh(0.0) == 0.0)
  // Sign symmetry, including past the saturation threshold.
  assert_true(fast_tanh(-3.0) == -fast_tanh(3.0))
  assert_true(fast_tanh(25.0) == 1.0)
  assert_true(fast_tanh(-25.0) == -1.0)
  // tanh(9) = 1 - 3e-8, so the exponential branch must not saturate early.
  assert_true(fast_tanh(9.0) < 1.0)
  let nan = fast_tanh(@double.not_a_number)
  assert_true(nan != nan)
}

///|
test "fast_pow matches the reference on the operator range" {
  let mut worst = 0.0
  for i in 0..<=60 {
    let x = 0.05 + i.to_double() * 0.2
    for p in [0.5, 1.0, 1.5, 2.0, 3.0, 2.5, 4.0, -1.0] {
      let got = fast_pow(x, p)
      let want = @math.pow(x, p)
      let rel = ((got - want) / want).abs()
      if rel > worst {
        worst = rel
      }
    }
  }
  assert_true(worst < 1.0e-9, msg="pow worst=\{worst}")
}

///|
test "fast_pow keeps the IEEE special cases" {
  assert_true(fast_pow(0.0, 0.0) == 1.0)
  assert_true(fast_pow(2.0, 0.0) == 1.0)
  assert_true(fast_pow(0.0, 2.0) == 0.0)
  let inf = fast_pow(0.0, -1.0)
  assert_true(inf > 1.0e308)
  // Negative base: delegated to the reference implementation.
  assert_true((fast_pow(-2.0, 2.0) - 4.0).abs() < 1.0e-12)
  let nan = fast_pow(@double.not_a_number, 2.0)
  assert_true(nan != nan)
}
