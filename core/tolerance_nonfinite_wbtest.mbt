///|
/// S65: `Tolerance::allows` is the same comparison as `Tensor::allclose`, one
/// element at a time, and it had the same two holes.
///
/// A tolerance says "this many ulps of rounding is acceptable". Between two
/// infinities there is no rounding to allow: they are equal or they are not. The
/// formula `|actual - expected| <= atol + rtol * |expected|` gets both answers
/// wrong when `expected` is infinite — the budget becomes infinite too, so even
/// `-inf` is "allowed" against `+inf`, and two equal infinities produce a `NaN`
/// difference that no comparison accepts.
///
/// `gradcheck` and the low-precision suites read this function, and S64 made
/// divergent values storable, so "how far off is this?" has to answer for them.

///|
fn tolerance_infinity() -> Double {
  let one : Double = 1.0
  let zero : Double = 0.0
  one / zero
}

///|
fn tolerance_nan() -> Double {
  let zero : Double = 0.0
  zero / zero
}

///|
test "an infinity is within tolerance of itself and of nothing else" {
  let inf = tolerance_infinity()
  let tol = F32.tolerance()
  assert_true(tol.allows(inf, inf))
  assert_true(tol.allows(-inf, -inf))
  assert_true(!tol.allows(inf, -inf))
  assert_true(!tol.allows(-inf, inf))
  assert_true(!tol.allows(inf, 1.0))
  assert_true(!tol.allows(1.0, inf))
}

///|
test "a NaN is never within tolerance, including of itself" {
  let nan = tolerance_nan()
  let tol = F32.tolerance()
  assert_true(!tol.allows(nan, nan))
  assert_true(!tol.allows(nan, 1.0))
  assert_true(!tol.allows(1.0, nan))
  assert_true(!F32.within(nan, nan))
}

///|
test "finite values keep the documented band" {
  let tol = F32.tolerance()
  assert_true(tol.allows(1.0, 1.0 + 5.0e-5))
  assert_true(!tol.allows(1.0, 1.0 + 5.0e-3))
  assert_true(tol.allows(0.0, 5.0e-6))
  assert_true(!tol.allows(0.0, 5.0e-4))
  // Integer dtypes carry no slack, and an infinity is still equal to itself there.
  let exact = I32.tolerance()
  assert_true(exact.allows(3.0, 3.0))
  assert_true(!exact.allows(3.0, 3.0000001))
  assert_true(exact.allows(tolerance_infinity(), tolerance_infinity()))
}

///|
test "the worst error over an infinite pair is not a small number" {
  let inf = tolerance_infinity()
  let nan = tolerance_nan()
  let worst = max_relative_error([inf], [1.0])
  assert_true(worst == inf)
  let nan_worst = max_relative_error([nan], [1.0])
  assert_true(nan_worst == inf)
  // Identical values still report zero.
  assert_true(max_relative_error([1.0, inf], [1.0, inf]) == 0.0)
}
