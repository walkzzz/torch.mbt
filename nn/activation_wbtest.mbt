///|
/// Storage is f32, so golden values are compared with a tolerance rather than
/// by equality: `0.1 * -2.0` lands on `-0.20000000298...` once it round-trips
/// through the buffer.
fn near(a : Double, b : Double) -> Bool {
  (a - b).abs() < 1.0e-6
}

///|
test "leaky relu passes positives and scales negatives" {
  let x = @tensor.Tensor::from_data([-2.0, -0.5, 0.0, 0.5, 2.0], [5])
  let y = @ops.leaky_relu(x, slope=0.1)
  assert_true(near(y.get1(0), -0.2))
  assert_true(near(y.get1(1), -0.05))
  assert_eq(y.get1(2), 0.0)
  assert_eq(y.get1(3), 0.5)
  assert_eq(y.get1(4), 2.0)
}

///|
test "leaky relu default slope is one hundredth" {
  let x = @tensor.Tensor::from_data([-1.0, 1.0], [2])
  let y = @ops.leaky_relu(x)
  assert_true(near(y.get1(0), -0.01))
  assert_eq(y.get1(1), 1.0)
}

///|
test "leaky relu gradient is the slope on the negative branch" {
  let x = @tensor.Tensor::from_data([-1.0, 1.0], [2], requires_grad=true)
  let y = @ops.leaky_relu(x, slope=0.2)
  @ops.sum(y).backward()
  match x.grad {
    None => fail("gradient missing")
    Some(g) => {
      assert_true(near(g[0], 0.2))
      assert_eq(g[1], 1.0)
    }
  }
}

///|
test "negative leaky relu slope is rejected" {
  let x = @tensor.ones([2])
  let mut rejected = false
  ignore(@ops.leaky_relu(x, slope=-0.5)) catch {
    _ => rejected = true
  }
  assert_true(rejected)
}

///|
test "nn gelu matches the ops kernel" {
  let x = @tensor.randn([4, 3], seed=31)
  let layer : &Module = GELU::new()
  let got = layer.forward(x).flatten()
  let want = @ops.gelu(x).flatten()
  assert_eq(got.numel(), want.numel())
  for i in 0..<got.numel() {
    assert_eq(got.get1(i), want.get1(i))
  }
  assert_eq(layer.name(), "GELU")
  assert_eq(layer.parameters().length(), 0)
}

///|
test "nn silu matches the ops kernel" {
  let x = @tensor.randn([4, 3], seed=32)
  let layer : &Module = SiLU::new()
  let got = layer.forward(x).flatten()
  let want = @ops.silu(x).flatten()
  for i in 0..<got.numel() {
    assert_eq(got.get1(i), want.get1(i))
  }
  assert_eq(layer.name(), "SiLU")
}

///|
test "nn leaky relu carries its slope" {
  let x = @tensor.Tensor::from_data([-2.0, 3.0], [2])
  let layer = LeakyReLU::new(slope=0.5)
  assert_eq(layer.slope(), 0.5)
  let m : &Module = layer
  let y = m.forward(x)
  assert_eq(y.get1(0), -1.0)
  assert_eq(y.get1(1), 3.0)
  assert_eq(m.name(), "LeakyReLU(slope=0.5)")
}

///|
test "activation layers compose inside sequential" {
  let seq = Sequential::new([
    Linear::new(3, 4, seed=33),
    GELU::new(),
    Linear::new(4, 2, seed=34),
    LeakyReLU::new(slope=0.1),
  ])
  let x = @tensor.randn([5, 3], seed=35)
  let y = seq.apply(x)
  assert_eq(y.shape, [5, 2])
  assert_eq(count_parameters(seq), 3 * 4 + 4 + 4 * 2 + 2)
}

///|
test "activation layers are stateless and ignore training mode" {
  let x = @tensor.randn([2, 3], seed=36)
  let gelu : &Module = GELU::new()
  let silu : &Module = SiLU::new()
  let leaky : &Module = LeakyReLU::new(slope=0.25)
  let g_train = gelu.forward(x).flatten().get1(0)
  let s_train = silu.forward(x).flatten().get1(0)
  let l_train = leaky.forward(x).flatten().get1(0)
  gelu.set_training(false)
  silu.set_training(false)
  leaky.set_training(false)
  assert_eq(gelu.forward(x).flatten().get1(0), g_train)
  assert_eq(silu.forward(x).flatten().get1(0), s_train)
  assert_eq(leaky.forward(x).flatten().get1(0), l_train)
}
