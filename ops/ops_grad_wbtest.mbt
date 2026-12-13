///|
/// Additional finite-difference gradient checks for the composite operators.
test "conv2d input gradient matches finite differences" {
  let weight = @tensor.randn([1, 1, 3, 3], seed=51)
  let f = x => sum(conv2d(x, weight, None))
  check_grad(
    f,
    @tensor.randn([1, 1, 4, 4], seed=52, requires_grad=true),
    tolerance=5.0e-2,
  )
}

///|
test "max_pool2d input gradient matches finite differences" {
  let f = x => sum(max_pool2d(x, 2))
  check_grad(
    f,
    @tensor.randn([1, 1, 4, 4], seed=53, requires_grad=true),
    tolerance=5.0e-2,
  )
}

///|
test "layer_norm gamma gradient matches finite differences" {
  let x = @tensor.randn([2, 4], seed=54)
  let beta = @tensor.zeros([4])
  let f = gamma => sum(layer_norm(x, gamma, beta))
  check_grad(f, @tensor.ones([4], requires_grad=true), tolerance=5.0e-2)
}

///|
test "batch_norm gamma gradient matches finite differences" {
  let x = @tensor.randn([2, 3, 2, 2], seed=55)
  let beta = @tensor.zeros([3])
  let f = gamma => sum(batch_norm(x, gamma, beta))
  check_grad(f, @tensor.ones([3], requires_grad=true), tolerance=5.0e-2)
}

///|
test "softmax along dim 0 gradient matches finite differences" {
  let f = x => sum(softmax(x, dim=0))
  check_grad(
    f,
    @tensor.randn([3, 4], seed=56, requires_grad=true),
    tolerance=5.0e-2,
  )
}

///|
test "mean_dim gradient matches finite differences" {
  let f = x => sum(mean_dim(x, 1))
  check_grad(
    f,
    @tensor.randn([2, 3, 4], seed=57, requires_grad=true),
    tolerance=5.0e-2,
  )
}

///|
test "cross_entropy logits gradient matches finite differences" {
  let target = @tensor.Tensor::from_data(
    [0.0, 2.0],
    [2],
    dtype=@core.DType::I32,
  )
  let f = logits => cross_entropy(logits, target)
  check_grad(
    f,
    @tensor.randn([2, 3], seed=58, requires_grad=true),
    tolerance=5.0e-2,
  )
}
