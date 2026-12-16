///|
fn decay_pair() -> (@tensor.Tensor, @tensor.Tensor) raise {
  let weight = @tensor.Tensor::from_data([1.0, 2.0], [1, 2], requires_grad=true)
  let bias = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  weight.set_grad([0.0, 0.0])
  bias.set_grad([0.0, 0.0])
  (weight, bias)
}

///|
test "skip mask follows the rank rule" {
  let weight = @tensor.zeros([2, 3])
  let bias = @tensor.zeros([3])
  let scale = @tensor.zeros([3])
  let conv_kernel = @tensor.zeros([4, 2, 3, 3])
  let params = [weight, bias, scale, conv_kernel]
  let every = decay_skip_mask(params)
  assert_eq(every, [false, false, false, false])
  let ranked = decay_skip_mask(params, exempt_rank=1)
  assert_eq(ranked, [false, true, true, false])
  // Rank 0 is a scalar, and nothing here is a scalar: an exemption of 0 exempts
  // only a parameter that has no shape at all.
  let shallow = decay_skip_mask(params, exempt_rank=0)
  assert_eq(shallow, [false, false, false, false])
}

///|
test "sgd weight decay spares rank-one parameters" {
  let (weight, bias) = decay_pair()
  let opt = SGD::new([weight, bias], 0.1, weight_decay=0.5, exempt_rank=1)
  opt.step()
  // Decay is the only gradient, so the weight shrinks by lr * wd * w.
  assert_true((weight.get2(0, 0) - 0.95).abs() < 1.0e-6)
  assert_true((weight.get2(0, 1) - 1.9).abs() < 1.0e-6)
  assert_eq(bias.get1(0), 1.0)
  assert_eq(bias.get1(1), 2.0)
}

///|
test "sgd without an exemption decays every parameter" {
  let (weight, bias) = decay_pair()
  let opt = SGD::new([weight, bias], 0.1, weight_decay=0.5)
  opt.step()
  assert_true((weight.get2(0, 0) - 0.95).abs() < 1.0e-6)
  assert_true((bias.get1(0) - 0.95).abs() < 1.0e-6)
  assert_true((bias.get1(1) - 1.9).abs() < 1.0e-6)
}

///|
test "adamw decoupled decay spares rank-one parameters" {
  let (weight, bias) = decay_pair()
  let opt = adamw([weight, bias], lr=0.1, weight_decay=0.5, exempt_rank=1)
  opt.step()
  assert_true((weight.get2(0, 0) - 0.95).abs() < 1.0e-6)
  assert_eq(bias.get1(0), 1.0)
  assert_eq(bias.get1(1), 2.0)
}

///|
test "adam l2 decay spares rank-one parameters" {
  let (weight, bias) = decay_pair()
  let opt = Adam::new([weight, bias], lr=0.1, weight_decay=0.5, exempt_rank=1)
  opt.step()
  // A zero gradient plus L2 decay is not a zero update, and the numerator is
  // what moves: m_hat is 0 while the decay term is lr*wd*w/denom.
  assert_true(weight.get2(0, 0) < 1.0)
  assert_true(weight.get2(0, 1) < 2.0)
  assert_eq(bias.get1(0), 1.0)
  assert_eq(bias.get1(1), 2.0)
}

///|
test "rmsprop weight decay spares rank-one parameters" {
  let (weight, bias) = decay_pair()
  let opt = RMSprop::new(
    [weight, bias],
    lr=0.1,
    weight_decay=0.5,
    exempt_rank=1,
  )
  opt.step()
  assert_true(weight.get2(0, 0) < 1.0)
  assert_eq(bias.get1(0), 1.0)
  assert_eq(bias.get1(1), 2.0)
}

///|
test "exempt parameters do not drift over many steps" {
  let (weight, bias) = decay_pair()
  let opt = SGD::new([weight, bias], 0.1, weight_decay=0.5, exempt_rank=1)
  for _ in 0..<10 {
    opt.step()
  }
  assert_eq(bias.get1(0), 1.0)
  assert_eq(bias.get1(1), 2.0)
  assert_true(weight.get2(0, 0) < 0.95)
}
