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

///|
/// The three oldest activations had no nn-level test at all: the kernels were
/// exercised through `@ops` directly, so nothing checked that the wrapper hands
/// the tensor over untouched.  Delegation has to be bit-exact — a wrapper that
/// round-tripped through `Double` would still pass under a tolerance while
/// breaking the f32 storage contract.
test "relu, sigmoid and tanh hand the tensor over untouched" {
  let x = @tensor.randn([4, 3], seed=44)
  let relu_layer : &Module = ReLU::new()
  let sigmoid_layer : &Module = Sigmoid::new()
  let tanh_layer : &Module = Tanh::new()
  let got_relu = relu_layer.forward(x).flatten()
  let want_relu = @ops.relu(x).flatten()
  let got_sigmoid = sigmoid_layer.forward(x).flatten()
  let want_sigmoid = @ops.sigmoid(x).flatten()
  let got_tanh = tanh_layer.forward(x).flatten()
  let want_tanh = @ops.tanh(x).flatten()
  for i in 0..<x.numel() {
    assert_eq(got_relu.get1(i), want_relu.get1(i))
    assert_eq(got_sigmoid.get1(i), want_sigmoid.get1(i))
    assert_eq(got_tanh.get1(i), want_tanh.get1(i))
  }
  assert_eq(relu_layer.name(), "ReLU")
  assert_eq(sigmoid_layer.name(), "Sigmoid")
  assert_eq(tanh_layer.name(), "Tanh")
  assert_eq(relu_layer.parameters().length(), 0)
  assert_eq(sigmoid_layer.parameters().length(), 0)
  assert_eq(tanh_layer.parameters().length(), 0)
}

///|
fn sum_abs(data : Array[Double]) -> Double {
  let mut total = 0.0
  for v in data {
    total = total + v.abs()
  }
  total
}

///|
/// A softmax layer whose `dim` never reached the kernel would still sum to one
/// along the last axis of a square input, so the test uses a rectangular one and
/// sums both ways.
test "the softmax layer reduces along the dimension it was built with" {
  let x = @tensor.Tensor::from_data([-1.0, 0.0, 1.0, 2.0, 0.0, -2.0], [2, 3])
  let by_row : &Module = SoftmaxLayer::new(dim=1)
  let by_col : &Module = SoftmaxLayer::new(dim=0)
  let rows = by_row.forward(x)
  let cols = by_col.forward(x)
  let mut row0 = 0.0
  let mut row1 = 0.0
  let mut col0 = 0.0
  let mut col1 = 0.0
  let mut col2 = 0.0
  for j in 0..<3 {
    row0 = row0 + rows.get2(0, j)
    row1 = row1 + rows.get2(1, j)
  }
  for i in 0..<2 {
    col0 = col0 + cols.get2(i, 0)
    col1 = col1 + cols.get2(i, 1)
    col2 = col2 + cols.get2(i, 2)
  }
  assert_true(near(row0, 1.0))
  assert_true(near(row1, 1.0))
  assert_true(near(col0, 1.0))
  assert_true(near(col1, 1.0))
  assert_true(near(col2, 1.0))
  let last : &Module = SoftmaxLayer::new()
  let explicit : &Module = SoftmaxLayer::new(dim=1)
  let got_last = last.forward(x).flatten()
  let got_explicit = explicit.forward(x).flatten()
  for i in 0..<x.numel() {
    assert_eq(got_last.get1(i), got_explicit.get1(i))
  }
}

///|
test "the softmax layer name carries the dimension" {
  let default_dim : &Module = SoftmaxLayer::new()
  let first_dim : &Module = SoftmaxLayer::new(dim=0)
  let last_dim : &Module = SoftmaxLayer::new(dim=1)
  assert_eq(default_dim.name(), "Softmax(dim=-1)")
  assert_eq(first_dim.name(), "Softmax(dim=0)")
  assert_eq(last_dim.parameters().length(), 0)
}

///|
/// `start_dim` is the only state a flatten has, so it is the only thing that can
/// be wrong: the default folds everything after the batch axis, and an explicit
/// value has to stop folding earlier.
test "flatten starts folding where it is told" {
  let x = @tensor.randn([2, 3, 4, 5], seed=45)
  let all : &Module = Flatten::new()
  let tail : &Module = Flatten::new(start_dim=2)
  let shape_all = all.forward(x).shape
  let shape_tail = tail.forward(x).shape
  assert_eq(shape_all.length(), 2)
  assert_eq(shape_all[0], 2)
  assert_eq(shape_all[1], 60)
  assert_eq(shape_tail.length(), 3)
  assert_eq(shape_tail[0], 2)
  assert_eq(shape_tail[1], 3)
  assert_eq(shape_tail[2], 20)
  assert_eq(all.name(), "Flatten")
  assert_eq(all.parameters().length(), 0)
}

///|
/// The wrappers sit on the autograd path, not beside it: a sigmoid stack has to
/// receive non-zero gradients through the wrapper, otherwise the delegation
/// would be lossy in a way no forward-only test can see.
test "a sigmoid stack differentiates through the wrapper" {
  let l1 = Linear::new(3, 4, seed=46)
  let l2 = Linear::new(4, 1, seed=47)
  let x = @tensor.randn([4, 3], seed=48)
  let hidden = @ops.sigmoid(l1.apply(x))
  let out = l2.apply(hidden)
  let loss = @ops.mse_loss(out.flatten(), @tensor.ones([4]))
  loss.backward()
  match l1.weight().grad {
    None => fail("no gradient reached the first layer")
    Some(g) => assert_true(sum_abs(g) > 0.0)
  }
  match l2.weight().grad {
    None => fail("no gradient reached the second layer")
    Some(g) => assert_true(sum_abs(g) > 0.0)
  }
}
