///|
test "a biasless convolution carries one parameter and still runs" {
  let conv = Conv2d::new(2, 3, 3, bias=false, seed=11)
  let m : &Module = conv
  // Only the kernel is learned; a second entry here would mean the bias was
  // allocated but never used, which is worse than an error.
  let params = m.parameters()
  assert_eq(params.length(), 1)
  assert_eq(params[0].shape, [3, 2, 3, 3])
  let x = @tensor.randn([1, 2, 5, 5], seed=12)
  assert_eq(conv.apply(x).shape, [1, 3, 3, 3])
}

///|
test "a convolution reports its geometry" {
  // The name is what shows up in a model summary, so the three numbers must
  // be kernel size, stride and padding in that order.
  let conv = Conv2d::new(2, 3, 3, stride=2, padding=1, seed=13)
  let m : &Module = conv
  assert_true(m.name() == "Conv2d(k=3, s=2, p=1)")
  // stride 2 with padding 1 over 5x5 gives three positions per side.
  let x = @tensor.randn([1, 2, 5, 5], seed=14)
  assert_eq(conv.apply(x).shape, [1, 3, 3, 3])
}

///|
test "training mode does not change a convolution" {
  // Conv2d has no running statistics and no dropout, so the flag is inert.
  // Proving it is inert matters: a stale flag must not silently alter maths.
  let conv = Conv2d::new(1, 1, 3, seed=15)
  let m : &Module = conv
  let x = @tensor.randn([1, 1, 4, 4], seed=16)
  m.set_training(true)
  let during = conv.apply(x)
  m.set_training(false)
  let after = conv.apply(x)
  assert_true(during.allclose(after))
}
