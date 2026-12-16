///|
test "max_abs_diff reports the largest element gap" {
  let a = Tensor::from_data([1.0, -2.0, 3.5], [3])
  let b = Tensor::from_data([1.0, -2.5, 2.0], [3])
  assert_true(a.max_abs_diff(b) == 1.5)
  assert_true(a.max_abs_diff(a) == 0.0)
}

///|
test "allclose uses both an absolute and a relative floor" {
  let reference = Tensor::from_data([1000.0, 0.0, -0.001], [3])
  // A gap of 0.5 is large absolutely but tiny next to 1000.
  let scaled = Tensor::from_data([1000.5, 0.0, -0.001], [3])
  assert_true(reference.allclose(scaled, atol=1.0e-6, rtol=1.0e-3))
  // The same absolute gap against a value of zero has no relative slack.
  let near_zero = Tensor::from_data([1000.0, 0.5, -0.001], [3])
  assert_false(reference.allclose(near_zero, atol=1.0e-6, rtol=1.0e-3))
  // A loose absolute tolerance accepts it again.
  assert_true(reference.allclose(near_zero, atol=1.0))
}

///|
/// NaN must never be close to anything, including itself: a comparison that
/// ignores it turns a diverged run into an archived reference.
test "NaN is never close" {
  let nan = Tensor::from_data([1.0, 0.0 / 0.0], [2])
  assert_false(nan.allclose(nan))
  let finite = Tensor::from_data([1.0, 0.0], [2])
  assert_false(nan.allclose(finite))
}

///|
/// Shape and dtype mismatches are errors: broadcasting or casting would answer a
/// different question than the caller asked.
test "layout mismatches are errors rather than best effort" {
  let a = Tensor::from_data([1.0, 2.0], [2])
  let short = Tensor::from_data([1.0], [1])
  let i32 = Tensor::from_data([1.0, 2.0], [2], dtype=@core.DType::I32)
  let mut raised = false
  ignore(a.allclose(short)) catch {
    _ => raised = true
  }
  assert_true(raised)
  let mut raised2 = false
  ignore(a.max_abs_diff(i32)) catch {
    _ => raised2 = true
  }
  assert_true(raised2)
}
