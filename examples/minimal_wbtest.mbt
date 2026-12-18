///|
/// The README's three-line forward has to be the one that actually runs, and it
/// has to compute something -- a snippet that returns zeros would satisfy "the
/// shape is [1, 3]" too.

///|
test "the three-line quickstart returns a real linear forward" {
  let logits = quickstart_logits()
  assert_eq(logits.shape, [1, 3])
  // Recompute the same layer by hand: x @ w^T + b.
  let layer = @nn.Linear::new(4, 3, seed=1)
  let x = @tensor.ones([1, 4])
  let manual = @ops.add(
    @ops.matmul(x, layer.weight().transpose(0, 1)),
    match layer.bias_tensor() {
      Some(b) => b
      None => @tensor.zeros([3])
    },
  )
  for i, v in logits.data {
    assert_true((v - manual.data[i]).abs() < 1.0e-6)
  }
  // Not a constant tensor: three distinct outputs for three different columns.
  assert_true(
    logits.data[0] != logits.data[1] || logits.data[1] != logits.data[2],
  )
}

///|
test "the quickstart is deterministic across calls" {
  let a = quickstart_logits()
  let b = quickstart_logits()
  for i, v in a.data {
    assert_true(v == b.data[i])
  }
}
