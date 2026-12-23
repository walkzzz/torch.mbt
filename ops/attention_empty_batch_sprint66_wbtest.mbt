///|
/// S66: every other operator in the library answers an empty batch with an empty
/// tensor. `scaled_dot_product_attention` answered it with a crash.
///
/// The kernel peels the batch axis off one slice at a time and joins the results,
/// so it starts from `heads[0]`. With `B = 0` there is no slice 0, and the
/// interpreter raises `PanicError` — not a `TorchError` a caller can catch, not an
/// empty output, just a dead process. Compare `conv2d`, both pools, `matmul`,
/// `softmax`, `batch_norm`, `layer_norm`, `concat`, `stack` and the RNN cells: all
/// of them return `[0, …]` for an empty batch. An empty batch is a legitimate
/// input (a drained data loader, a filtered eval set), so the attention kernel has
/// to answer it the same way rather than take the process with it.

///|
test "attention over an empty batch is an empty tensor, not a crash" {
  let q = @tensor.zeros([0, 2, 3])
  let k = @tensor.zeros([0, 4, 3])
  let v = @tensor.zeros([0, 4, 3])
  let out = scaled_dot_product_attention(q, k, v)
  assert_eq(out.shape, [0, 2, 3])
  assert_eq(out.numel(), 0)
}

///|
test "the empty batch keeps the query's element type" {
  let q = @tensor.zeros([0, 2, 3], dtype=@core.DType::F16)
  let out = scaled_dot_product_attention(q, q, q)
  assert_eq(out.shape, [0, 2, 3])
  assert_true(out.dtype == @core.DType::F16)
}
