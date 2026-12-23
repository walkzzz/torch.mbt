///|
/// S62: NaN decides a reduction on its own, not by where it happens to sit.
///
/// `NaN > m` and `NaN < m` are both false, so a comparison-only scan kept the NaN
/// when it sat at `data[0]` and skipped it anywhere else: the same three numbers in
/// a different order reported a different maximum, and `argmax` pointed at whichever
/// position happened to hold the NaN. `softmax` never had this ambiguity -- a NaN
/// enters its `exp` and the row sum, so the result was NaN from any position -- which
/// is why the scans below now follow the same rule instead of the accidental one.
///
/// `max_pool2d` had the same defect one level down: its window scan started from a
/// `-1.0e308` constant rather than from the window's first element, so a window of
/// nothing but NaN pooled to `-inf` (a clamp where the rest of the library
/// propagates) and the backward pass pushed gradient at element 0, which was never
/// the maximum.

///|
test "max and min report NaN from any position" {
  let orders : Array[Array[Double]] = [
    [0.0 / 0.0, 5.0, 1.0],
    [5.0, 0.0 / 0.0, 1.0],
    [5.0, 1.0, 0.0 / 0.0],
  ]
  for data in orders {
    let t = @tensor.Tensor::from_data(data, [3])
    assert_true(t.max_value().is_nan())
    assert_true(t.min_value().is_nan())
    assert_true(max(t).sum_all().is_nan())
    assert_true(min(t).sum_all().is_nan())
  }
}

///|
test "argmax points at the NaN, whichever column holds it" {
  let leading = @tensor.Tensor::from_data([0.0 / 0.0, 5.0, 1.0], [3])
  let middle = @tensor.Tensor::from_data([5.0, 0.0 / 0.0, 1.0], [3])
  let trailing = @tensor.Tensor::from_data([5.0, 1.0, 0.0 / 0.0], [3])
  assert_eq(argmax(leading).sum_all(), 0.0)
  assert_eq(argmax(middle).sum_all(), 1.0)
  assert_eq(argmax(trailing).sum_all(), 2.0)
}

///|
/// The NaN rule must not disturb the finite answers it was added next to.
test "finite maxima, minima and argmax are unchanged" {
  let t = @tensor.Tensor::from_data([-3.0, -1.5, -7.0], [3])
  assert_eq(t.max_value(), -1.5)
  assert_eq(t.min_value(), -7.0)
  assert_eq(max(t).sum_all(), -1.5)
  assert_eq(min(t).sum_all(), -7.0)
  assert_eq(argmax(t).sum_all(), 1.0)
}

///|
test "a window made only of NaN pools to NaN, not to a clamped -inf" {
  let nan = 0.0 / 0.0
  let t = @tensor.Tensor::from_data([nan, nan, nan, nan], [1, 1, 2, 2])
  let y = max_pool2d(t, 2)
  assert_eq(y.shape, [1, 1, 1, 1])
  assert_true(y.data[0].is_nan())
}

///|
test "a NaN in any corner of the window wins the pooling comparison" {
  let nan = 0.0 / 0.0
  for nan_at in 0..<4 {
    let data : Array[Double] = []
    for i in 0..<4 {
      data.push(if i == nan_at { nan } else { 1.0 })
    }
    let y = max_pool2d(@tensor.Tensor::from_data(data, [1, 1, 2, 2]), 2)
    if !y.data[0].is_nan() {
      fail("NaN at window position \{nan_at} pooled to \{y.data[0]}")
    }
  }
}

///|
/// `-inf` is a real value and must survive pooling untouched: the old sentinel sat
/// at exactly that magnitude, so this is the case that proves it is gone rather than
/// merely moved.
test "an all -inf window stays -inf" {
  let neg_inf = -1.0 / 0.0
  let t = @tensor.Tensor::from_data([neg_inf, neg_inf, neg_inf, neg_inf], [
    1, 1, 2, 2,
  ])
  let y = max_pool2d(t, 2)
  assert_eq(y.data[0], neg_inf)
  assert_eq(max(t).sum_all(), neg_inf)
  assert_eq(argmax(t).sum_all(), 0.0)
}

///|
/// Ties keep the first maximum in row-major window order, and the backward pass has
/// to send the gradient to that same element -- a split or a "last one" would make
/// the forward value and the gradient describe different elements.
test "an all-equal window keeps its first element and the gradient with it" {
  let x = @tensor.Tensor::from_data(
    [2.0, 2.0, 2.0, 2.0],
    [1, 1, 2, 2],
    requires_grad=true,
  )
  let y = max_pool2d(x, 2)
  assert_eq(y.data[0], 2.0)
  sum(y).backward()
  assert_eq(x.grad.unwrap(), [1.0, 0.0, 0.0, 0.0])
}

///|
/// `Infinity` is the case the NaN accumulator cannot tell apart from a NaN
/// (`Inf - Inf` is a NaN), so it is the one that proves the cold path falls back to
/// the maximum it already computed instead of inventing a NaN.
test "an all-inf window stays inf, and inf next to a NaN gives NaN" {
  let inf = 1.0 / 0.0
  let nan = 0.0 / 0.0
  let all_inf = @tensor.Tensor::from_data([inf, inf, inf, inf], [1, 1, 2, 2])
  assert_eq(max_pool2d(all_inf, 2).data[0], inf)
  assert_eq(max(all_inf).sum_all(), inf)
  let mixed = @tensor.Tensor::from_data([inf, 1.0, 2.0, nan], [1, 1, 2, 2])
  assert_true(max_pool2d(mixed, 2).data[0].is_nan())
  assert_true(max(mixed).sum_all().is_nan())
  assert_eq(argmax(mixed).sum_all(), 3.0)
}
