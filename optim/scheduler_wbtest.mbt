///|
test "step lr decays every step_size epochs" {
  let s = StepLR::new(0.1, step_size=2, gamma=0.5)
  assert_true((s.lr(0) - 0.1).abs() < 1.0e-15)
  assert_true((s.lr(1) - 0.1).abs() < 1.0e-15)
  assert_true((s.lr(2) - 0.05).abs() < 1.0e-15)
  assert_true((s.lr(3) - 0.05).abs() < 1.0e-15)
  assert_true((s.lr(6) - 0.0125).abs() < 1.0e-15)
  // Epoch 0 and negative epochs are the base rate, not a decayed one.
  assert_true((s.lr(-5) - 0.1).abs() < 1.0e-15)
}

///|
test "exponential lr decays every epoch" {
  let s = ExponentialLR::new(0.2, gamma=0.5)
  assert_true((s.lr(0) - 0.2).abs() < 1.0e-15)
  assert_true((s.lr(1) - 0.1).abs() < 1.0e-15)
  assert_true((s.lr(3) - 0.025).abs() < 1.0e-15)
}

///|
test "cosine annealing hits both endpoints" {
  let s = CosineAnnealingLR::new(0.1, t_max=10, min_lr=0.001)
  assert_true((s.lr(0) - 0.1).abs() < 1.0e-15)
  // Half-way through the cycle the cosine term is zero.
  assert_true((s.lr(5) - (0.1 + 0.001) / 2.0).abs() < 1.0e-12)
  assert_true((s.lr(10) - 0.001).abs() < 1.0e-15)
  // Past the horizon the rate stays at the floor.
  assert_true((s.lr(25) - 0.001).abs() < 1.0e-15)
  // Monotone decrease over the cycle.
  let mut prev = s.lr(0)
  for e in 1..<=10 {
    let cur = s.lr(e)
    assert_true(cur <= prev)
    prev = cur
  }
}

///|
test "schedules reject invalid hyperparameters" {
  let accepted = try {
    let _ = StepLR::new(0.0, step_size=10)
    true
  } catch {
    _ => false
  }
  assert_true(!accepted)
  let accepted2 = try {
    let _ = StepLR::new(0.1, step_size=0)
    true
  } catch {
    _ => false
  }
  assert_true(!accepted2)
  let accepted3 = try {
    let _ = CosineAnnealingLR::new(0.1, t_max=5, min_lr=0.2)
    true
  } catch {
    _ => false
  }
  assert_true(!accepted3)
}

///|
/// A schedule must actually change what the optimizer does: same gradient, half
/// the rate, half the update.
test "schedule drives the optimizer update" {
  let w = @tensor.full([4], 1.0, requires_grad=true)
  let sgd = SGD::new([w], 0.2)
  let x = @tensor.full([4], 3.0)
  let s = StepLR::new(0.2, step_size=1, gamma=0.5)
  // epoch 0: lr 0.2, gradient of sum(w*x) is x = 3, so w -= 0.2*3 = 1.0 -> 0.4
  sgd.set_learning_rate(s.lr(0))
  let loss0 = @ops.sum(@ops.mul(w, x))
  sgd.zero_grad()
  loss0.backward()
  sgd.step()
  assert_true((w.data[0] - 0.4).abs() < 1.0e-6)
  // epoch 1: lr 0.1 -> another 0.3.
  sgd.set_learning_rate(s.lr(1))
  let loss1 = @ops.sum(@ops.mul(w, x))
  sgd.zero_grad()
  loss1.backward()
  sgd.step()
  assert_true((w.data[0] - 0.1).abs() < 1.0e-6)
}
