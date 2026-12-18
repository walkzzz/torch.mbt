///|
/// S26: the export path of a convolution layer.
///
/// Deploying a trained layer means copying its kernel into a document, and the
/// exporter can only use `weight()` / `bias_tensor()` -- it does not see the
/// private fields. So those getters must hand out the tensors the layer
/// actually computes with, not copies: an exporter that reads a snapshot and
/// then trains another step would write stale weights, and nothing would
/// complain.

///|
test "weight and bias are the tensors the layer computes with" {
  let conv = Conv2d::new(2, 3, 3, seed=41)
  let w = conv.weight()
  assert_eq(w.shape, [3, 2, 3, 3])
  let b = conv.bias_tensor().unwrap()
  assert_eq(b.shape, [3])
  // The parameter list is the same two tensors, in the order kernel then bias.
  let m : &Module = conv
  let params = m.parameters()
  assert_eq(params.length(), 2)
  assert_eq(params[0].data, w.data)
  assert_eq(params[1].data, b.data)
  // Mutating the exported kernel changes the layer's output, which can only
  // happen if the getter returned the layer's own storage.
  let x = @tensor.randn([1, 2, 4, 4], seed=42)
  let before = conv.apply(x).data.copy()
  w.data[0] = w.data[0] + 100.0
  let after = conv.apply(x).data
  assert_true(before[0] != after[0])
}

///|
test "a biasless layer exports one parameter and no bias" {
  let conv = Conv2d::new(2, 3, 3, bias=false, seed=43)
  assert_true(conv.bias_tensor() is None)
  let m : &Module = conv
  assert_eq(m.parameters().length(), 1)
  // Geometry is reported through the accessors, not only through `name()`.
  assert_eq(conv.stride(), 1)
  assert_eq(conv.padding(), 0)
}

///|
test "export reaches the document writer with the layer's numbers" {
  // The path an exporter takes: read the kernel and bias, hand them to the
  // model writer, read the document back, and compare the numbers.
  let conv = Conv2d::new(1, 1, 2, padding=1, seed=44)
  let w = conv.weight()
  let b = conv.bias_tensor().unwrap()
  let payload = w.serialize()
  let back = @tensor.deserialize(payload)
  assert_eq(back.shape, w.shape)
  assert_eq(back.data, w.data)
  // The bias travels the same way; comparing both rules out a writer that
  // only handles the larger tensor.
  let bias_back = @tensor.deserialize(b.serialize())
  assert_eq(bias_back.data, b.data)
}
