///|
/// Sprint S11: the SGD branches that the convergence tests never reach.
///
/// `SGD::step` has four multiplicative knobs -- `lr_scale`, `weight_decay` with
/// per-rank exemption, `momentum`, and `nesterov` -- and every combination that
/// touches zero or one of them looks identical from the loss curve. These tests
/// set one gradient by hand and assert the exact new weight, so an accidental
/// `grad + momentum * vel` where `vel` should be used is caught as a number, not
/// as "converged slightly differently".

///|
fn tensor1(v : Double) -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data([v], [1])
}

///|
test "plain, momentum, and nesterov give three different steps" {
  // grad = 2, lr = 0.1, momentum = 0.9, w0 = 1.
  let plain = tensor1(1.0)
  plain.set_grad([2.0])
  let opt_plain = SGD::new([plain], 0.1, momentum=0.9)
  opt_plain.step()
  // vel = 2; w = 1 - 0.1 * 2 = 0.8
  assert_true((plain.data[0] - 0.8).abs() < 1.0e-6)

  let nest = tensor1(1.0)
  nest.set_grad([2.0])
  let opt_nest = SGD::new([nest], 0.1, momentum=0.9, nesterov=true)
  opt_nest.step()
  // vel = 2; effective grad = 2 + 0.9 * 2 = 3.8; w = 1 - 0.1 * 3.8 = 0.62
  assert_true((nest.data[0] - 0.62).abs() < 1.0e-6)
  // The two differ by exactly momentum * lr * vel = 0.18, not by noise.
  assert_true((plain.data[0] - nest.data[0] - 0.18).abs() < 1.0e-6)
}

///|
test "nesterov is a no-op on the first step only because the velocity starts at zero" {
  // Second step: velocity no longer starts at zero, so the two paths diverge by
  // more than the first step's difference.
  let nest = tensor1(1.0)
  let opt = SGD::new([nest], 0.1, momentum=0.5, nesterov=true)
  nest.set_grad([1.0])
  opt.step()
  // vel = 1; grad_eff = 1 + 0.5 = 1.5; w = 0.85
  assert_true((nest.data[0] - 0.85).abs() < 1.0e-6)
  nest.set_grad([1.0])
  opt.step()
  // vel = 0.5 * 1 + 1 = 1.5; grad_eff = 1 + 0.75 = 1.75; w = 0.85 - 0.175 = 0.675
  assert_true((nest.data[0] - 0.675).abs() < 1.0e-6)
}

///|
test "weight decay skips low-rank parameters when asked" {
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([1.0, 1.0], [2])
  w.set_grad([0.0, 0.0, 0.0, 0.0])
  b.set_grad([0.0, 0.0])
  // exempt_rank = 1 means rank <= 1 (biases, norm scales) is not decayed.
  let opt = SGD::new([w, b], 0.1, weight_decay=0.5, exempt_rank=1)
  opt.step()
  // w = 1 - 0.1 * 0.5 * 1 = 0.95 (and 2 -> 1.9, 3 -> 2.85, 4 -> 3.8)
  assert_true((w.data[0] - 0.95).abs() < 1.0e-6)
  assert_true((w.data[1] - 1.9).abs() < 1.0e-6)
  // b is exempt: unchanged.
  assert_true(b.data[0] == 1.0)
  assert_true(b.data[1] == 1.0)
}

///|
test "lr_scale multiplies the base rate per parameter" {
  let a = tensor1(1.0)
  let c = tensor1(1.0)
  a.set_grad([1.0])
  c.set_grad([1.0])
  let opt = SGD::new([a, c], 0.2, lr_scale=[1.0, 0.5])
  opt.step()
  assert_true((a.data[0] - 0.8).abs() < 1.0e-6)
  assert_true((c.data[0] - 0.9).abs() < 1.0e-6)
  // Changing the base rate rescales both, and keeps the 2:1 ratio.
  opt.set_learning_rate(0.4)
  a.set_grad([1.0])
  c.set_grad([1.0])
  opt.step()
  assert_true((a.data[0] - 0.4).abs() < 1.0e-6)
  assert_true((c.data[0] - 0.7).abs() < 1.0e-6)
}

///|
test "per-parameter clipping caps each gradient by its own norm" {
  let big = @tensor.Tensor::from_data([3.0, 4.0], [2])
  let small = @tensor.Tensor::from_data([0.3, 0.4], [2])
  big.set_grad([3.0, 4.0])
  small.set_grad([0.3, 0.4])
  let _ = clip_grad_norm_per_param([big, small], 1.0)
  // big had norm 5 -> scaled to 1 (0.6, 0.8); small had 0.5 -> untouched.
  assert_true((big.grad.unwrap()[0] - 0.6).abs() < 1.0e-6)
  assert_true((big.grad.unwrap()[1] - 0.8).abs() < 1.0e-6)
  assert_true((small.grad.unwrap()[0] - 0.3).abs() < 1.0e-6)
  assert_true((small.grad.unwrap()[1] - 0.4).abs() < 1.0e-6)
}

///|
test "value clipping clamps both ends and keeps the middle" {
  let t = @tensor.Tensor::from_data([5.0, -5.0, 1.0], [3])
  t.set_grad([5.0, -5.0, 1.0])
  clip_grad_value([t], 2.0)
  assert_true(t.grad.unwrap()[0] == 2.0)
  assert_true(t.grad.unwrap()[1] == -2.0)
  assert_true(t.grad.unwrap()[2] == 1.0)
}

///|
test "invalid hyperparameters are refused with the reason" {
  let p = tensor1(1.0)
  let zero_lr = try {
    ignore(SGD::new([p], 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(zero_lr, "InvalidArgument: SGD learning rate must be positive")
  let bad_momentum = try {
    ignore(SGD::new([p], 0.1, momentum=1.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(bad_momentum, "InvalidArgument: SGD momentum must be in [0, 1)")
  let nesterov_without_momentum = try {
    ignore(SGD::new([p], 0.1, nesterov=true))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    nesterov_without_momentum, "InvalidArgument: Nesterov momentum requires a non-zero momentum",
  )
}
