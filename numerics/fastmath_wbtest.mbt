///|
/// Relative error against the reference `@math.ln` over several decades.
fn check_relative(x : Double) -> Unit raise {
  let reference = @math.ln(x)
  let actual = fast_ln(x)
  if reference.abs() < 1.0e-300 {
    // ln(1) = 0 exactly; a relative error is meaningless there.
    assert_true(actual.abs() < 1.0e-15, msg="fast_ln(1) = \{actual}")
    return
  }
  let rel = ((actual - reference) / reference).abs()
  assert_true(
    rel < 1.0e-10,
    msg="fast_ln(\{x}) = \{actual}, reference \{reference}, rel \{rel}",
  )
}

///|
test "fast_ln matches the reference" {
  // Dense sweep inside [0.5, 2) where the series is used directly.
  let mut x = 0.5
  while x < 2.0 {
    check_relative(x)
    x = x + 0.013
  }
  // Every decade, plus the exact powers of two and their neighbours.
  let mut e = -300
  while e <= 300 {
    let base = @math.exp(e.to_double())
    check_relative(base)
    check_relative(base * 1.0000001)
    check_relative(base * 0.9999999)
    check_relative(base * 1.5)
    e = e + 50
  }
  check_relative(1.0 + 1.0e-12)
  check_relative(1.0 - 1.0e-12)
  check_relative(1.0e-300)
  check_relative(1.0e300)
}

///|
test "fast_ln special cases" {
  assert_true(fast_ln(1.0) == 0.0)
  assert_true((fast_ln(@math.exp(1.0)) - 1.0).abs() < 1.0e-12)
  assert_true(fast_ln(0.0) == @double.neg_infinity)
  assert_true(fast_ln(-1.0) != fast_ln(-1.0)) // NaN
  assert_true(fast_ln(@double.infinity) == @double.infinity)
  // Subnormal inputs keep their exponent instead of collapsing to one binade.
  assert_true(
    (fast_ln(@double.min_positive) - @math.ln(@double.min_positive)).abs() <
    1.0e-9,
  )
  let tiny = @double.min_positive * 3.0
  assert_true((fast_ln(tiny) - @math.ln(tiny)).abs() < 1.0e-9)
}

///|

///|
/// Compare the turn-based kernels against the reference implementation.
fn check_turns(t : Double) -> Unit raise {
  let angle = 2.0 * @math.PI * t
  let ref_s = @math.sin(angle)
  let ref_c = @math.cos(angle)
  assert_true(
    (sin_turns(t) - ref_s).abs() < 1.0e-9,
    msg="sin(2pi*\{t}) = \{sin_turns(t)}, reference \{ref_s}",
  )
  assert_true(
    (cos_turns(t) - ref_c).abs() < 1.0e-9,
    msg="cos(2pi*\{t}) = \{cos_turns(t)}, reference \{ref_c}",
  )
  assert_true(
    (fast_sin_turns(t) - ref_s).abs() < 1.0e-9,
    msg="fast_sin(2pi*\{t}) = \{fast_sin_turns(t)}, reference \{ref_s}",
  )
  assert_true(
    (fast_cos_turns(t) - ref_c).abs() < 1.0e-9,
    msg="fast_cos(2pi*\{t}) = \{fast_cos_turns(t)}, reference \{ref_c}",
  )
}

///|
/// Dense sweep over one turn, then wrapped and negative inputs, plus the exact
/// quadrant boundaries.
test "turn-based sin/cos match the reference" {
  for i in 0..<400 {
    check_turns(i.to_double() / 400.0)
  }
  for i in 0..<400 {
    check_turns(i.to_double() / 400.0 + 3.0)
  }
  for i in 0..<400 {
    check_turns(i.to_double() / 400.0 - 1.75)
  }
  for t in [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.9999999] {
    check_turns(t)
  }
}
