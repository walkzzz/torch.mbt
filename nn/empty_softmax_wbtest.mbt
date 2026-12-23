///|
/// `SoftmaxLayer::forward` forwards to `@ops.softmax`, so the empty-axis guard
/// has to hold on the module path too: a collated batch whose class axis
/// collapsed should come back empty, not kill the process.
test "nn softmax layer on an empty axis returns an empty tensor" {
  let layer : &Module = SoftmaxLayer::new()
  let out = layer.forward(@tensor.zeros([4, 0]))
  assert_eq(out.numel(), 0)
  assert_eq(out.shape, [4, 0])
}
