///|
/// Relative error of an exponential kernel against the reference over
/// `[lo, hi]`.
fn check_exp_range(
  lo : Double,
  hi : Double,
  step : Double,
  tol : Double,
  f : (Double) -> Double,
) -> Unit raise {
  let mut x = lo
  while x <= hi {
    let got = f(x)
    let want = @math.exp(x)
    if want == 0.0 {
      assert_true(got == 0.0)
    } else {
      assert_true(((got - want) / want).abs() < tol)
    }
    x = x + step
  }
}

///|
test "fast_exp matches the reference" {
  check_exp_range(-40.0, 40.0, 0.37, 2.0e-11, fast_exp)
  check_exp_range(-700.0, 700.0, 13.7, 2.0e-11, fast_exp)
  // Subnormal results: both must agree on whether the value survives.
  let tiny = fast_exp(-745.0)
  assert_true(tiny > 0.0)
  let want = @math.exp(-745.0)
  assert_true(((tiny - want) / want).abs() < 1.0e-9)
}

///|
test "approx_exp stays within f32 resolution" {
  check_exp_range(-80.0, 20.0, 0.23, 1.0e-6, approx_exp)
  check_exp_range(-700.0, 700.0, 17.3, 1.0e-6, approx_exp)
  assert_true(approx_exp(-745.0) > 0.0)
}

///|
test "exponentials agree on special cases" {
  for f in [fast_exp, approx_exp] {
    assert_true(f(0.0) == 1.0)
    assert_true(f(@double.infinity) == @double.infinity)
    assert_true(f(@double.neg_infinity) == 0.0)
    assert_true(f(1000.0) == @double.infinity)
    assert_true(f(-1000.0) == 0.0)
    let nan = f(@double.not_a_number)
    assert_true(nan != nan)
  }
  // exp(ln 2) = 2 to rounding level.
  assert_true((fast_exp(ln2) - 2.0).abs() < 1.0e-15)
}
