///|
/// RMSprop behaves like a step-size method, not a gradient-scale method.
///
/// Every assertion below is about a property of the update rule rather than a
/// recorded number, so the tests stay meaningful if the decay constant changes.

///|
/// One parameter with a fixed gradient, advanced by `n` steps.
fn rmsprop_run(
  value : Double,
  grad : Double,
  n : Int32,
  lr : Double,
  alpha~ : Double = 0.99,
  momentum~ : Double = 0.0,
  weight_decay~ : Double = 0.0,
) -> Double raise @core.TorchError {
  let w = scalar_param(value)
  let opt = RMSprop::new([w], lr~, alpha~, momentum~, weight_decay~)
  for _ in 0..<n {
    // A constant gradient with no graph: the buffer is written directly, which
    // is what `backward` would have left there for `loss = g * w`.
    w.set_grad([grad])
    opt.step()
    opt.zero_grad()
  }
  w.data[0]
}

///|
test "the first step size does not depend on the gradient scale" {
  // With a fresh average, update = g / (sqrt((1 - alpha) * g^2) + eps), and the
  // g cancels: both parameters move by the same distance on step 1.
  let small = 1.0 - rmsprop_run(1.0, 1.0, 1, 0.1)
  let large = 1.0 - rmsprop_run(1.0, 100.0, 1, 0.1)
  assert_true((small - large).abs() < 1.0e-6)
  // That common distance is lr / sqrt(1 - alpha) = 0.1 / sqrt(0.01) = 1.0.
  assert_true((small - 1.0).abs() < 1.0e-5)
}

///|
test "a steady gradient settles at one learning rate per step" {
  // Once the average has converged to g^2, every step moves by exactly lr.
  // A fast decay (alpha = 0.5) makes the remaining `alpha^n` error vanish within
  // a hundred steps, and starting at zero keeps the parameter small enough that
  // the f32 parameter storage still resolves a 0.01 step.
  let after_100 = rmsprop_run(0.0, 1.0, 100, 0.01, alpha=0.5)
  let after_101 = rmsprop_run(0.0, 1.0, 101, 0.01, alpha=0.5)
  assert_true((after_100 - after_101 - 0.01).abs() < 1.0e-6)
}

///|
test "momentum accumulates the normalised update" {
  // The second step adds decay times the first step's update on top of it, so it
  // must move further than the first.
  let one = rmsprop_run(1.0, 1.0, 1, 0.05, momentum=0.9)
  let two = rmsprop_run(1.0, 1.0, 2, 0.05, momentum=0.9)
  assert_true(1.0 - one < one - two)
  // Momentum carries the first update into the second, so two steps travel
  // further than two plain steps would.
  let plain_two = rmsprop_run(1.0, 1.0, 2, 0.05)
  assert_true(two < plain_two)
}

///|
test "a zero gradient leaves the parameter untouched" {
  // Epsilon outside the square root is what makes this exact instead of a drift.
  let w = scalar_param(2.5)
  let opt = RMSprop::new([w], lr=0.1)
  for _ in 0..<5 {
    w.set_grad([0.0])
    opt.step()
    opt.zero_grad()
  }
  assert_true(w.data[0] == 2.5)
}

///|
test "weight decay pulls a zero-gradient parameter towards zero" {
  let with_decay = rmsprop_run(2.0, 0.0, 5, 0.1, weight_decay=0.1)
  let without = rmsprop_run(2.0, 0.0, 5, 0.1)
  assert_true(with_decay < without)
}

///|
test "state survives a round trip and keeps stepping identically" {
  let a = scalar_param(1.5)
  let b = scalar_param(1.5)
  let opt_a = RMSprop::new([a], lr=0.05, momentum=0.5, weight_decay=0.01)
  let opt_b = RMSprop::new([b], lr=0.05, momentum=0.5, weight_decay=0.01)
  for _ in 0..<3 {
    a.set_grad([0.7])
    opt_a.step()
    opt_a.zero_grad()
  }
  opt_b.load_state_json(opt_a.state_json())
  // State is moments and counters, not parameters: the caller keeps the tensors,
  // so the two must start from the same weight to be comparable.
  b.data[0] = a.data[0]
  a.set_grad([0.7])
  b.set_grad([0.7])
  opt_a.step()
  opt_b.step()
  assert_true((a.data[0] - b.data[0]).abs() == 0.0)
}

///|
test "state from another optimizer or another layout is rejected" {
  let w1 = scalar_param(1.0)
  let w2 = scalar_param(1.0)
  let sgd = SGD::new([w1], 0.1)
  let rms = RMSprop::new([w1], lr=0.1)
  let wrong_kind = try {
    rms.load_state_json(sgd.state_json())
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(wrong_kind.contains("rmsprop"))
  // Two parameters' worth of state must not be squeezed into one.
  let wide = RMSprop::new([w1, w2], lr=0.1)
  w1.set_grad([1.0])
  w2.set_grad([1.0])
  wide.step()
  let wrong_layout = try {
    rms.load_state_json(wide.state_json())
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(wrong_layout.contains("2 entries"))
}

///|
test "impossible hyperparameters are rejected at construction" {
  let w = scalar_param(1.0)
  let cases : Array[() -> Unit raise @core.TorchError] = [
    () => {
      let _ = RMSprop::new([w], lr=0.0)
    },
    () => {
      let _ = RMSprop::new([w], lr=0.1, alpha=1.0)
    },
    () => {
      let _ = RMSprop::new([w], lr=0.1, eps=0.0)
    },
    () => {
      let _ = RMSprop::new([w], lr=0.1, momentum=1.0)
    },
    () => {
      let _ = RMSprop::new([w], lr=0.1, weight_decay=-0.1)
    },
  ]
  for build in cases {
    let message = try {
      build()
      ""
    } catch {
      e => e.to_str()
    }
    assert_true(message.length() > 0)
  }
}
