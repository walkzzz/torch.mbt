///|
/// The pooling layers are the smallest modules in the package: two integer
/// fields, no parameters, no state. Their `Module` impl had never been driven -
/// only the inherent `apply` was - so `forward`, the empty `parameters()` list
/// and the `name()` the container prints were all unverified.
///
/// These tests fix that, plus the two constructor guards, which had only ever
/// been given valid sizes.
fn pool_error(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
test "both pooling layers refuse a zero kernel and a negative stride" {
  assert_eq(
    pool_error(() => ignore(MaxPool2d::new(0))),
    "MaxPool2d kernel must be positive",
  )
  assert_eq(
    pool_error(() => ignore(MaxPool2d::new(2, stride=-1))),
    "MaxPool2d stride must be non-negative",
  )
  assert_eq(
    pool_error(() => ignore(AvgPool2d::new(0))),
    "AvgPool2d kernel must be positive",
  )
  assert_eq(
    pool_error(() => ignore(AvgPool2d::new(2, stride=-1))),
    "AvgPool2d stride must be non-negative",
  )
}

///|
test "the module surface of a pooling layer matches apply and holds no parameters" {
  // 4x4 with 2x2 pooling: max keeps the corner of each window, average takes
  // their mean, so the two layers must differ on the same input.
  let values : Array[Double] = []
  for i in 0..<16 {
    values.push(i.to_double())
  }
  let x = @tensor.Tensor::from_data(values, [1, 1, 4, 4])
  let max_pool = MaxPool2d::new(2)
  let max_module : &Module = max_pool
  let max_forward = max_module.forward(x)
  let max_apply = max_pool.apply(x)
  assert_eq(max_forward.shape, [1, 1, 2, 2])
  for i in 0..<max_forward.data.length() {
    assert_eq(max_forward.data[i], max_apply.data[i])
  }
  // Windows are [0,1,4,5] -> 5, [2,3,6,7] -> 7, [8,9,12,13] -> 13, [10,11,14,15] -> 15.
  assert_eq(max_forward.data[0], 5.0)
  assert_eq(max_forward.data[3], 15.0)
  let avg_pool = AvgPool2d::new(2)
  let avg_module : &Module = avg_pool
  let avg_forward = avg_module.forward(x)
  assert_eq(avg_forward.shape, [1, 1, 2, 2])
  // Mean of [0,1,4,5] is 2.5; both layers are parameterless, so the module list
  // must be empty rather than carrying a placeholder.
  assert_true((avg_forward.data[0] - 2.5).abs() < 1.0e-12)
  assert_eq(max_module.parameters().length(), 0)
  assert_eq(avg_module.parameters().length(), 0)
  // Neither layer has state to switch, so the training flag must not matter.
  max_module.set_training(false)
  avg_module.set_training(false)
  let again = max_module.forward(x)
  for i in 0..<again.data.length() {
    assert_eq(again.data[i], max_forward.data[i])
  }
}

///|
test "a pooling name prints the effective stride, not the zero default" {
  // stride = 0 means "follow the kernel", and the printed name resolves it so
  // two layers that behave identically do not print differently.
  let defaulted = MaxPool2d::new(3)
  let explicit : &Module = MaxPool2d::new(3, stride=3)
  let implicit : &Module = defaulted
  assert_eq(implicit.name(), "MaxPool2d(k=3, s=3)")
  assert_eq(implicit.name(), explicit.name())
  let avg : &Module = AvgPool2d::new(2, stride=1)
  assert_eq(avg.name(), "AvgPool2d(k=2, s=1)")
}
