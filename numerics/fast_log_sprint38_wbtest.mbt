///|
/// S38: the IEEE special cases of `fast_ln`, and subnormal inputs.
///
/// `fast_ln` reads the exponent field directly, which is what makes it cheap and
/// also what makes the degenerate inputs worth pinning: a bit-level
/// implementation that forgets one of them returns a plausible number instead of
/// a signal. The five cases are the ones IEEE-754 defines, and each has a
/// different consumer -- `ln(0) = -inf` propagates into a loss that becomes
/// `-inf`, `ln(x < 0) = NaN` must stay a NaN rather than a clamped `-inf`, and
/// `ln(+inf) = +inf` has to survive a reduction.
///
/// The subnormal case is the one a naive reduction gets wrong in a silent way:
/// with `biased == 0` the exponent field carries no information, so `ln` of
/// `1e-320` would come back as `ln(mantissa)`, roughly `-0.69`, instead of
/// `-736.8`. The fix is to scale by `2^54` first, and the test checks the value
/// that would be wrong.

///|
test "the degenerate inputs follow IEEE-754 rather than returning a number" {
  // NaN in, NaN out: written as a comparison so the compiler cannot fold it.
  let not_a_number = 0.0 / 0.0
  let nan_out = fast_ln(not_a_number)
  assert_true(nan_out != nan_out)
  // ln(0) is -inf, and it must be the negative infinity, not the largest finite.
  assert_eq(fast_ln(0.0), @double.neg_infinity)
  // A negative argument is NaN, not -inf: clamping would hide a sign error.
  let negative = fast_ln(-2.0)
  assert_true(negative != negative)
  // ln(+inf) is +inf.
  assert_eq(fast_ln(@double.infinity), @double.infinity)
}

///|
test "a subnormal input keeps its exponent instead of collapsing to ln(mantissa)" {
  let tiny = 1.0e-320
  let actual = fast_ln(tiny)
  let expected = @math.ln(tiny)
  // The value a missing subnormal branch would produce: the mantissa alone.
  let collapsed = @math.ln(1.5)
  assert_true((actual - collapsed).abs() > 700.0)
  assert_true(((actual - expected) / expected).abs() < 1.0e-9)
}

///|
test "normal inputs match the platform logarithm to the documented accuracy" {
  // Both sides of 1.0, both sides of sqrt(2) (where the reduction halves the
  // mantissa), and a value large enough to exercise a big exponent.
  let samples = [0.5, 0.75, 1.0, 1.2, 1.4142135623730951, 2.0, 10.0, 1.0e6]
  for x in samples {
    let actual = fast_ln(x)
    let expected = @math.ln(x)
    let scale = if expected.abs() > 1.0 { expected.abs() } else { 1.0 }
    assert_true(((actual - expected) / scale).abs() < 1.0e-11)
  }
}
