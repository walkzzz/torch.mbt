///|
/// S65: the two comparison primitives have to survive a diverged tensor.
///
/// S64 made a tensor that holds `NaN` or `±inf` storable and loadable, which is
/// exactly the tensor a run produces when it blows up. Comparing it is the first
/// thing anybody does afterwards — "is this checkpoint the one I saved?" — and both
/// primitives answered the wrong question:
///
///   `allclose([inf], [inf])` is `false`   identical infinities are "different",
///   `allclose([-inf], [inf])` is `true`   opposite infinities are "identical",
///   `max_abs_diff([NaN], [1.0])` is `0`   a NaN position is no difference at all.
///
/// The mechanism is the same one line in each: `|a - b| <= atol + rtol * |b|`.
/// With an infinite `b` the budget on the right is itself infinite, so anything
/// passes; with two equal infinities the difference is `NaN`, so nothing does. A
/// tolerance is a statement about *rounding*, and there is no rounding between
/// infinities — they are simply equal or they are not.

///|
fn nonfinite_infinity() -> Double {
  let one : Double = 1.0
  let zero : Double = 0.0
  one / zero
}

///|
fn nonfinite_nan() -> Double {
  let zero : Double = 0.0
  zero / zero
}

///|
test "identical infinities are close to each other" {
  let inf = nonfinite_infinity()
  let a = Tensor::from_data([inf, -inf, 2.5], [3])
  let b = Tensor::from_data([inf, -inf, 2.5], [3])
  assert_true(a.allclose(b))
  assert_true(b.allclose(a))
}

///|
test "opposite infinities are not close" {
  let inf = nonfinite_infinity()
  let a = Tensor::from_data([-inf], [1])
  let b = Tensor::from_data([inf], [1])
  assert_true(!a.allclose(b))
  assert_true(!b.allclose(a))
  // A finite value is not close to an infinity either, in either direction.
  let c = Tensor::from_data([1.0], [1])
  assert_true(!c.allclose(b))
  assert_true(!b.allclose(c))
}

///|
test "a NaN never counts as close, not even to itself" {
  let nan = nonfinite_nan()
  let a = Tensor::from_data([nan], [1])
  let b = Tensor::from_data([nan], [1])
  assert_true(!a.allclose(b))
  let c = Tensor::from_data([1.0], [1])
  assert_true(!a.allclose(c))
}

///|
test "a NaN position is an infinite difference, not a zero one" {
  let nan = nonfinite_nan()
  let a = Tensor::from_data([nan, 1.0], [2])
  let b = Tensor::from_data([1.0, 1.0], [2])
  let diff = a.max_abs_diff(b)
  assert_true(diff == nonfinite_infinity())
  // Same shape, same place: the NaN is still not a zero difference.
  let c = Tensor::from_data([nan, 1.0], [2])
  assert_true(a.max_abs_diff(c) == nonfinite_infinity())
}

///|
test "identical infinities have a zero difference and finite ones keep rounding" {
  let inf = nonfinite_infinity()
  let a = Tensor::from_data([inf], [1])
  assert_true(a.max_abs_diff(Tensor::from_data([inf], [1])) == 0.0)
  let b = Tensor::from_data([1.0], [1])
  let c = Tensor::from_data([1.0 + 1.0e-7], [1])
  assert_true(b.allclose(c, atol=1.0e-5, rtol=1.0e-5))
  assert_true(!b.allclose(c, atol=0.0, rtol=0.0))
}
