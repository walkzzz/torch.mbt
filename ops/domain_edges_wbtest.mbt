///|
/// S63: a domain error should say so, not turn into a plausible number.
///
/// `sqrt` carried `if x <= 0.0 { 0.0 }` -- a guard written for the *gradient* at
/// zero, since `0.5 / sqrt(0)` is infinite. It also swallowed the entire negative
/// half of the domain: `sqrt(-1)` and `sqrt(-4)` returned `0`, so a parameter that
/// diverged into the negative silently became zero at every square root instead of
/// producing a NaN someone could see. `sqrt(NaN)` already returned NaN, so the
/// function disagreed with itself about which non-numbers it reports.
///
/// `relu` had the mirror problem at the other end: `if x > 0.0 { x } else { 0.0 }`
/// sends NaN down the `else` branch, so `relu(NaN)` was `0` while `max`, `min`,
/// `argmax` and `max_pool2d` all propagate a NaN (S62). `relu` is `max(x, 0)`, and
/// the one activation every model uses was the one place a NaN could disappear.
test "sqrt reports a negative input as NaN instead of clamping it to zero" {
  let x = @tensor.Tensor::from_data([-4.0, -1.0, -0.0, 0.0, 4.0], [5])
  let y = sqrt(x)
  assert_true(y.data[0].is_nan())
  assert_true(y.data[1].is_nan())
  assert_eq(y.data[2], 0.0)
  assert_eq(y.data[3], 0.0)
  assert_eq(y.data[4], 2.0)
}

///|
test "sqrt keeps its zero-slope at the origin and its NaN downstream" {
  let x = @tensor.Tensor::from_data([-1.0, 0.0, 4.0], [3], requires_grad=true)
  let y = sqrt(x)
  sum(y).backward()
  match x.grad {
    Some(g) => {
      assert_true(g[0].is_nan())
      assert_eq(g[1], 0.0)
      assert_true((g[2] - 0.25).abs() < 1.0e-12)
    }
    None => fail("sqrt produced no gradient")
  }
}

///|
test "sqrt still passes a NaN and the infinities through" {
  let x = @tensor.Tensor::from_data([0.0 / 0.0, 1.0 / 0.0], [2])
  let y = sqrt(x)
  assert_true(y.data[0].is_nan())
  assert_true(y.data[1] > 1.0e308)
}

///|
test "relu propagates NaN, and keeps the gradient consistent with the value" {
  let x = @tensor.Tensor::from_data(
    [0.0 / 0.0, -1.0, 0.0, 2.0],
    [4],
    requires_grad=true,
  )
  let y = relu(x)
  assert_true(y.data[0].is_nan())
  assert_eq(y.data[1], 0.0)
  assert_eq(y.data[2], 0.0)
  assert_eq(y.data[3], 2.0)
  sum(y).backward()
  match x.grad {
    Some(g) => {
      assert_true(g[0].is_nan())
      assert_eq(g[1], 0.0)
      assert_eq(g[2], 0.0)
      assert_eq(g[3], 1.0)
    }
    None => fail("relu produced no gradient")
  }
}

///|
test "relu keeps +inf and an all-finite batch untouched" {
  let x = @tensor.Tensor::from_data([1.0 / 0.0, -1.0 / 0.0, 0.5], [3])
  let y = relu(x)
  assert_true(y.data[0] > 1.0e308)
  assert_eq(y.data[1], 0.0)
  assert_eq(y.data[2], 0.5)
}
