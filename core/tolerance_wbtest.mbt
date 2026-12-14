///|
test "the documented tolerance matrix is what the code uses" {
  let f32 = DType::F32.tolerance()
  assert_true(f32.rtol() == 1.0e-4)
  assert_true(f32.atol() == 1.0e-5)
  let f16 = DType::F16.tolerance()
  assert_true(f16.rtol() == 1.0e-2)
  assert_true(f16.atol() == 1.0e-3)
  let bf16 = DType::BF16.tolerance()
  assert_true(bf16.rtol() == 5.0e-2)
  assert_true(bf16.atol() == 5.0e-3)
  // Integer and boolean maths is exact: no slack.
  for dt in [DType::I32, DType::I64, DType::BOOL] {
    let t = dt.tolerance()
    assert_true(t.rtol() == 0.0)
    assert_true(t.atol() == 0.0)
  }
}

///|
test "allows combines the relative and absolute terms" {
  let t = Tolerance::new(1.0e-2, 1.0e-3)
  assert_true(t.allows(1.0, 1.0))
  // 1e-2 of relative slack on 10 is 0.1, so 0.05 is inside and 0.2 is not.
  assert_true(t.allows(10.0, 10.005))
  assert_true(t.allows(10.0, 10.05))
  assert_true(!t.allows(10.0, 10.2))
  // Near zero the absolute floor decides.
  assert_true(t.allows(0.0, 5.0e-4))
  assert_true(!t.allows(0.0, 2.0e-3))
  // The band is one-sided in the mean but symmetric in the difference.
  assert_true(t.allows(10.0, 9.995))
}

///|
test "integer tolerances reject any drift" {
  assert_true(DType::I32.within(7.0, 7.0))
  assert_true(!DType::I32.within(7.0, 7.0 + 1.0e-12))
  assert_true(!DType::BOOL.within(1.0, 0.0))
}

///|
test "cast_value stays inside the band for every float dtype" {
  // Magnitudes spanning the useful range: tiny, unit, and large.
  let probes : Array[Double] = [1.0e-3, 0.1, 0.5, 1.0, 3.14159, 10.0, 1.0e3]
  for dt in [DType::F32, DType::F16, DType::BF16] {
    let t = dt.tolerance()
    for v in probes {
      let rounded = dt.cast_value(v)
      assert_true(
        t.allows(v, rounded),
        msg="\{dt.to_str()} rounding of \{v} gave \{rounded}",
      )
      // And it is idempotent: casting a rounded value changes nothing.
      assert_true(dt.cast_value(rounded) == rounded)
    }
  }
}

///|
test "max_relative_error reports the worst element" {
  let expected : Array[Double] = [1.0, 10.0, 100.0]
  let actual : Array[Double] = [1.0, 10.0, 101.0]
  let err = max_relative_error(expected, actual)
  assert_true((err - 0.01).abs() < 1.0e-12)
  // Values below one are compared against a floor of 1.0, so absolute error.
  let small_err = max_relative_error([0.0], [0.5])
  assert_true((small_err - 0.5).abs() < 1.0e-12)
  let caught = try {
    let _ = max_relative_error([1.0], [1.0, 2.0])
    false
  } catch {
    InvalidArgument(_) => true
    _ => false
  }
  assert_true(caught)
}
