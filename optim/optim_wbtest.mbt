///|
/// Builds a scalar tensor used as a trainable parameter.
fn scalar_param(value : Double) -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data([value], [], requires_grad=true)
}

///|
test "sgd descends a quadratic" {
  let w = scalar_param(3.0)
  let opt = SGD::new([w], 0.4)
  for _ in 0..<10 {
    let loss = @ops.mul(w, w)
    loss.backward()
    opt.step()
    opt.zero_grad()
  }
  assert_true(w.data[0].abs() < 1.0e-5)
}

///|
test "sgd momentum and weight decay" {
  let w = scalar_param(1.0)
  let opt = SGD::new([w], 0.1, momentum=0.9, weight_decay=0.1)
  // grad = 2 * w after the quadratic below.
  let loss = @ops.mul(w, w)
  loss.backward()
  opt.step()
  let expected = 1.0 - 0.1 * (2.0 * 1.0 + 0.1 * 1.0)
  assert_true((w.data[0] - expected).abs() < 1.0e-6)
}

///|
test "adam single step matches closed form" {
  let w = scalar_param(1.0)
  let opt = Adam::new([w], lr=0.1)
  // d(w^2)/dw = 2, so m_hat = 2 and v_hat = 4.
  let loss = @ops.mul(w, w)
  loss.backward()
  opt.step()
  let expected = 1.0 - 0.1 * 2.0 / (4.0.sqrt() + 1.0e-8)
  assert_true((w.data[0] - expected).abs() < 1.0e-6)
}

///|
test "adamw applies decoupled decay" {
  let w = scalar_param(1.0)
  let opt = adamw([w], lr=0.1, weight_decay=0.1)
  let loss = @ops.mul(w, w)
  loss.backward()
  opt.step()
  let expected = 1.0 - 0.1 * 2.0 / (4.0.sqrt() + 1.0e-8) - 0.1 * 0.1 * 1.0
  assert_true((w.data[0] - expected).abs() < 1.0e-6)
}

///|
test "zero_grad clears gradients" {
  let w = scalar_param(2.0)
  let loss = @ops.mul(w, w)
  loss.backward()
  assert_true(w.grad is Some(_))
  w.zero_grad()
  assert_true(w.grad is None)
}

///|
test "clip_grad_norm scales gradients" {
  let w = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let loss = @ops.mul(w, w)
  loss.backward()
  let norm = clip_grad_norm([w], 1.0)
  assert_true(norm > 1.0)
  match w.grad {
    Some(g) => {
      let mut total = 0.0
      for v in g {
        total = total + v * v
      }
      assert_true(total.sqrt() <= 1.0 + 1.0e-6)
    }
    None => fail("gradient missing")
  }
}

///|
test "sgd rejects bad hyperparameters" {
  let w = scalar_param(1.0)
  let mut failed = false
  ignore(SGD::new([w], 0.0)) catch {
    _ => failed = true
  }
  assert_true(failed)
}
