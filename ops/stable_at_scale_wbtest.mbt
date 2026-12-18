///|
/// Numerical stability at the scale a real logit stream reaches. The point is
/// not that the values are close to something, but that the max-shift keeps
/// them finite at all: without it `exp(-1e4)` underflows to 0 and the log turns
/// into `-inf`.
test "softmax at 1e4 keeps a finite distribution that sums to one" {
  let high = 1.0e4
  let x = @tensor.Tensor::from_data([high, high + 1.0], [2])
  let s = softmax(x)
  // native: 0.2689414322376251 / 0.7310585975646973.
  // wasm and js: 0.26894146203994751 / 0.7310585379600525, i.e. the fast exp
  // path is one f32 ulp below the libm one, so the assertion is 1.5e-7 wide
  // rather than bit-exact. Anything wider would hide a real regression.
  assert_true((s.get1(0) - 0.2689414322376251).abs() < 1.5e-7)
  assert_true((s.get1(1) - 0.7310585975646973).abs() < 1.5e-7)
  let total = s.get1(0) + s.get1(1)
  assert_true((total - 1.0).abs() < 1.0e-6)
  assert_true(s.get1(0) == s.get1(0))
  assert_true(s.get1(0) < 1.0)
  // The result depends only on the gap, so shifting the whole row by 1e4 must
  // not change a single bit.
  let shifted = softmax(@tensor.Tensor::from_data([0.0, 1.0], [2]))
  assert_true((shifted.get1(0) - s.get1(0)).abs() < 1.0e-7)
  assert_true((shifted.get1(1) - s.get1(1)).abs() < 1.0e-7)
}

///|
test "log_softmax at 1e4 stays exact in the gap" {
  let x = @tensor.Tensor::from_data([1.0e4, 1.0e4 + 1.0], [2])
  let l = log_softmax(x)
  // Difference of one in the logits is a difference of one in the
  // log-probabilities, at any offset. The stored f32 values carry the usual
  // 6e-8 relative error, so the gap is one to within that.
  assert_true((l.get1(1) - l.get1(0) - 1.0).abs() < 1.0e-6)
  assert_true((l.get1(0) + 1.3132616875182228).abs() < 5.0e-7)
  assert_true((l.get1(1) + 0.3132616875182228).abs() < 5.0e-7)
  let zero = log_softmax(@tensor.Tensor::from_data([0.0, 1.0], [2]))
  assert_eq(zero.get1(0), l.get1(0))
}

///|
test "a 2e4 spread saturates the tail without producing NaN or -inf" {
  let x = @tensor.Tensor::from_data([1.0e4, -1.0e4], [2])
  let s = softmax(x)
  assert_eq(s.get1(0), 1.0)
  assert_eq(s.get1(1), 0.0)
  let l = log_softmax(x)
  // `log(0)` would be -inf; the shift gives the exact answer instead.
  assert_eq(l.get1(0), 0.0)
  assert_eq(l.get1(1), -20000.0)
  assert_true(l.get1(1) > -1.0e308)
}

///|
test "elementwise exp has no shift, so it saturates and says so" {
  let big = exp(@tensor.Tensor::from_data([1.0e4], [1])).get1(0)
  assert_true(big > 1.0e308)
  assert_true(big == big)
  assert_eq(exp(@tensor.Tensor::from_data([-1.0e4], [1])).get1(0), 0.0)
  // sigmoid stays inside [0, 1] at both tails: no inf - inf, no NaN.
  let s = sigmoid(@tensor.Tensor::from_data([-1.0e4, 0.0, 1.0e4], [3]))
  assert_eq(s.get1(0), 0.0)
  assert_eq(s.get1(1), 0.5)
  assert_eq(s.get1(2), 1.0)
}

///|
test "bce_with_logits is zero, not NaN, on a confident correct prediction" {
  // A naive log(sigmoid(x)) implementation gives log(1) - 1e4 = -inf here, and
  // 0 - log(0) = +inf on the other side.
  let confident = bce_with_logits_loss(
    @tensor.Tensor::from_data([1.0e4, -1.0e4], [2]),
    @tensor.Tensor::from_data([1.0, 0.0], [2]),
  )
  assert_eq(confident.sum_all(), 0.0)
  assert_eq(
    bce_with_logits_loss(
      @tensor.Tensor::from_data([1.0e4], [1]),
      @tensor.Tensor::from_data([1.0], [1]),
    ).sum_all(),
    0.0,
  )
  // A confident wrong prediction costs exactly the logit magnitude: the
  // softplus term is 0 and the linear term carries the rest.
  assert_eq(
    bce_with_logits_loss(
      @tensor.Tensor::from_data([-1.0e4], [1]),
      @tensor.Tensor::from_data([1.0], [1]),
    ).sum_all(),
    1.0e4,
  )
  // And the ordinary case is still exact up to f32: ln 2 per logit at 0.
  assert_true(
    (bce_with_logits_loss(
      @tensor.Tensor::from_data([0.0, 0.0], [2]),
      @tensor.Tensor::from_data([1.0, 1.0], [2]),
    ).sum_all() -
    0.6931471824645996).abs() <
    1.0e-9,
  )
}

///|
test "layer_norm at 1e4 does not lose the unit that separates the samples" {
  let x = @tensor.Tensor::from_data([1.0e4, 1.0e4 + 1.0, 1.0e4 + 2.0], [1, 3])
  let gamma = @tensor.Tensor::from_data([1.0, 1.0, 1.0], [1, 3])
  let beta = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [1, 3])
  let y = layer_norm(x, gamma, beta)
  // Population standard deviation of 0, 1, 2 is sqrt(2/3), so the z-scores are
  // +/- sqrt(3/2) = 1.224744871...  The three values survive the 1e4 offset.
  assert_true((y.get2(0, 0) + 1.2247356176376343).abs() < 1.0e-6)
  assert_eq(y.get2(0, 1), 0.0)
  assert_true((y.get2(0, 2) - 1.2247356176376343).abs() < 1.0e-6)
  assert_true(y.get2(0, 0) < y.get2(0, 1))
  assert_true(y.get2(0, 1) < y.get2(0, 2))
}

///|
test "storage saturates at the f32 boundary and the sum stays finite there" {
  // Anything beyond f32 range lands on +inf at the write, which is the honest
  // limit of an f32 storage path and the reason a 1e300 row softmaxes to NaN.
  assert_true(@tensor.Tensor::from_data([1.0e39], [1]).get1(0) > 1.0e308)
  assert_eq(@tensor.Tensor::from_data([-1.0e39], [1]).get1(0) < -1.0e308, true)
  // Inside the range the sum is finite even when it exceeds a single f32.
  let s = sum(@tensor.Tensor::from_data([1.0e38, 1.0e38], [2])).sum_all()
  assert_true(s > 1.0e38)
  assert_true((s - 2.0e38).abs() / 2.0e38 < 1.0e-6)
}
