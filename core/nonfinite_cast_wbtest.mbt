///|
/// S64: every dtype has to be able to hold an infinity.
///
/// `DType::cast_value` is the single place where storage precision is enforced,
/// and `F16` / `BF16` enforced it by rounding the mantissa of `|value|` with a step
/// derived from `log2`. For an infinity `log2` is an infinity again, so the step
/// became an infinity, `inf / inf` became `NaN`, and a tensor that overflowed in a
/// low-precision format reported "not a number" while the identical computation in
/// `F32` reported an infinity. An overflow and a `0 * inf` are different events and
/// a dtype must not be the thing that decides which one the caller sees.

///|
fn probe_infinity() -> Double {
  let one : Double = 1.0
  let zero : Double = 0.0
  one / zero
}

///|
fn probe_nan() -> Double {
  let zero : Double = 0.0
  zero / zero
}

///|
test "every float dtype keeps an infinity" {
  let inf = probe_infinity()
  assert_true(F16.cast_value(inf) == inf)
  assert_true(F16.cast_value(-inf) == -inf)
  assert_true(BF16.cast_value(inf) == inf)
  assert_true(BF16.cast_value(-inf) == -inf)
  assert_true(F32.cast_value(inf) == inf)
}

///|
test "every float dtype keeps a NaN" {
  let nan = probe_nan()
  for dtype in [F16, F32, BF16] {
    let cast = dtype.cast_value(nan)
    assert_true(cast != cast)
  }
}

///|
test "the exponent range is not clamped, only the mantissa is rounded" {
  // Documented in `docs/limits.md`: a value far outside the format's exponent
  // range keeps its magnitude instead of flushing to zero or overflowing. Pinned
  // here so the limitation is a decision a later change cannot quietly move.
  let tiny = F16.cast_value(1.0e-9)
  assert_true(tiny == 1.000444171950221e-9)
  let large = BF16.cast_value(1.0e39)
  assert_true(large > 9.0e38)
  assert_true(large < 1.1e39)
}
