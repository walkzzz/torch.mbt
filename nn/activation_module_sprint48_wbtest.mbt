///|
/// S48: the module surface of the activation wrappers that have no state.
///
/// `GELU`, `SiLU` and `LeakyReLU` already prove that `set_training` is a no-op
/// and that their parameter list is empty; the older wrappers only had their
/// forward delegation pinned. `Sigmoid`, `Tanh` and `SoftmaxLayer` must ignore
/// the training flag the same way (their forward output is bit-identical after
/// `set_training(false)`), and `SiLU::parameters` must return an empty list
/// rather than omitting the method or inventing state.

///|
test "sigmoid, tanh and softmax ignore the training flag" {
  let x = @tensor.Tensor::from_data([-1.0, 0.0, 1.0, 2.0, 0.0, -2.0], [2, 3])
  let sigmoid : &Module = Sigmoid::new()
  let tanh : &Module = Tanh::new()
  let softmax : &Module = SoftmaxLayer::new(dim=1)
  let s0 = sigmoid.forward(x).flatten()
  let t0 = tanh.forward(x).flatten()
  let m0 = softmax.forward(x).flatten()
  sigmoid.set_training(false)
  tanh.set_training(false)
  softmax.set_training(false)
  let s1 = sigmoid.forward(x).flatten()
  let t1 = tanh.forward(x).flatten()
  let m1 = softmax.forward(x).flatten()
  for i in 0..<x.numel() {
    assert_eq(s1.get1(i), s0.get1(i))
    assert_eq(t1.get1(i), t0.get1(i))
    assert_eq(m1.get1(i), m0.get1(i))
  }
  // Switching back to training changes nothing either.
  sigmoid.set_training(true)
  tanh.set_training(true)
  softmax.set_training(true)
  for i in 0..<x.numel() {
    assert_eq(sigmoid.forward(x).flatten().get1(i), s0.get1(i))
    assert_eq(tanh.forward(x).flatten().get1(i), t0.get1(i))
    assert_eq(softmax.forward(x).flatten().get1(i), m0.get1(i))
  }
  assert_eq(sigmoid.parameters().length(), 0)
  assert_eq(tanh.parameters().length(), 0)
  assert_eq(softmax.parameters().length(), 0)
}

///|
test "silu reports an empty parameter list" {
  let silu : &Module = SiLU::new()
  let params = silu.parameters()
  assert_eq(params.length(), 0)
  assert_eq(silu.name(), "SiLU")
  let x = @tensor.randn([2, 3], seed=4801)
  let y = silu.forward(x)
  assert_eq(y.shape, [2, 3])
}
