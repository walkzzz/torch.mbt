///|
/// S67: the negative-axis convenience has to carry through the tape as well.
///
/// `Tensor::transpose` records its backward closure against the axes it was
/// called with. Resolving `-1` to the last axis happens before that closure is
/// built, so the gradient must land on the *input* layout -- if the resolution
/// were applied only to the forward permutation, the transpose in the closure
/// would undo the wrong pair and a caller would see a plausible gradient of the
/// wrong shape.

///|
test "a negative transpose routes the gradient back through the same axes" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  // Weighted sum so a mis-routed gradient cannot pass by being all ones.
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  let loss = sum(mul(x.transpose(-1, 0), w))
  loss.backward()
  let grad = x.grad_tensor().unwrap()
  assert_eq(grad.shape, [2, 3])
  // d/dx of sum(x^T * w) is w^T: the gradient arrives in the input layout, which
  // is the whole point of resolving the axis before the closure is recorded.
  let expected = w.transpose(-1, 0)
  for i in 0..<6 {
    assert_eq(grad.data[i], expected.data[i])
  }
}
