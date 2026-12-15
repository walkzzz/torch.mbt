///|
/// `check_grad` (numeric versus analytic) lives in `ops_wbtest.mbt`; the tests
/// here use it for the probability form and check the logits form against the
/// closed-form gradient, since its whole reason to exist is numerical behaviour
/// the probability form cannot reach.

///|
test "bce_loss matches the hand-computed value and gradient" {
  let pred = @tensor.Tensor::from_data([0.9, 0.1, 0.5], [3], requires_grad=true)
  let target = @tensor.Tensor::from_data([1.0, 0.0, 1.0], [3])
  let loss = bce_loss(pred, target)
  // Two positives and one negative: the mean of -ln(0.9), -ln(0.9), -ln(0.5).
  // The tolerance is 1e-6 rather than machine epsilon because the loss is stored
  // in the tensor's dtype, which is F32 here.
  let expected = (0.0 - @math.ln(0.9) - @math.ln(0.9) - @math.ln(0.5)) / 3.0
  assert_true((loss.data[0] - expected).abs() < 1.0e-6)
  loss.backward()
  let grad = match pred.grad {
    Some(g) => g
    None => abort("bce_loss produced no gradient")
  }
  // (p - t) / (p (1 - p)) / n: the first two are symmetric, the third is not.
  assert_true((grad[0] - (0.9 - 1.0) / (0.9 * 0.1) / 3.0).abs() < 1.0e-6)
  assert_true((grad[1] - (0.1 - 0.0) / (0.1 * 0.9) / 3.0).abs() < 1.0e-6)
  assert_true((grad[2] - (0.5 - 1.0) / (0.5 * 0.5) / 3.0).abs() < 1.0e-6)
}

///|
test "bce_loss survives saturated predictions" {
  // A confident wrong prediction is exactly where an unclamped log overflows.
  let pred = @tensor.Tensor::from_data([0.0, 1.0], [2], requires_grad=true)
  let target = @tensor.Tensor::from_data([1.0, 0.0], [2])
  let loss = bce_loss(pred, target)
  assert_true(loss.data[0] > 10.0)
  assert_true(loss.data[0] < 100.0)
  loss.backward()
  let grad = match pred.grad {
    Some(g) => g
    None => abort("bce_loss produced no gradient")
  }
  // The gradient has to stay finite at the clamped endpoints too.
  for v in grad {
    assert_true(v.abs() < 1.0e+8)
  }
}

///|
test "bce_loss matches its numeric gradient" {
  let pred = @tensor.Tensor::from_data([0.2, 0.7, 0.4], [3], requires_grad=true)
  let target = @tensor.Tensor::from_data([0.0, 1.0, 0.5], [3])
  check_grad(t => bce_loss(t, target), pred)
}

///|
test "bce_with_logits_loss matches its closed form and gradient" {
  let logits = @tensor.Tensor::from_data(
    [0.0, 2.0, -1.0],
    [3],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([0.5, 1.0, 0.0], [3])
  let loss = bce_with_logits_loss(logits, target)
  // log(2) for x = 0 and x t = 0 -> 0.5 * ln 2; the other two terms collapse to
  // the softplus of their inputs minus the target-weighted logit.
  let mut expected = 0.0
  for i in 0..<3 {
    let x = logits.data[i]
    let positive = if x > 0.0 { x } else { 0.0 }
    expected = expected +
      positive +
      @math.ln(1.0 + @math.exp(-x.abs())) -
      x * target.data[i]
  }
  assert_true((loss.data[0] - expected / 3.0).abs() < 1.0e-6)
  loss.backward()
  let grad = match logits.grad {
    Some(g) => g
    None => abort("bce_with_logits_loss produced no gradient")
  }
  for i in 0..<3 {
    let x = logits.data[i]
    let s = 1.0 / (1.0 + @math.exp(-x))
    assert_true((grad[i] - (s - target.data[i]) / 3.0).abs() < 1.0e-6)
  }
}

///|
test "bce_with_logits_loss agrees with bce_loss away from saturation" {
  let logits = @tensor.Tensor::from_data([0.5, -0.5], [2], requires_grad=true)
  let target = @tensor.Tensor::from_data([1.0, 0.0], [2])
  let via_logits = bce_with_logits_loss(logits, target).data[0]
  let probs = @tensor.Tensor::from_data([0.5, -0.5], [2])
  let sigmoid = sigmoid(probs)
  let via_probs = bce_loss(sigmoid, target).data[0]
  assert_true((via_logits - via_probs).abs() < 1.0e-6)
}

///|
test "bce losses reject mismatched sizes and out-of-range targets" {
  let pred = @tensor.Tensor::from_data([0.5, 0.5], [2])
  let short = @tensor.Tensor::from_data([1.0], [1])
  let bad_size = try {
    ignore(bce_loss(pred, short))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(bad_size)
  let out_of_range = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let bad_target = try {
    ignore(bce_loss(pred, out_of_range))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_target)
  let bad_logits_target = try {
    ignore(bce_with_logits_loss(pred, out_of_range))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_logits_target)
}
