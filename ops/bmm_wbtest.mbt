///|
test "bmm matches per-batch matmul" {
  // Batch 0: identity times b0. Batch 1: a1 times identity.
  let a = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0], [
    2, 2, 2,
  ])
  let b = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 1.0, 0.0, 0.0, 1.0], [
    2, 2, 2,
  ])
  let got = bmm(a, b)
  assert_eq(got.shape, [2, 2, 2])
  assert_eq(got.data, [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
  // Rectangular batch: [2, 3, 4] @ [2, 4, 2].
  let wide = @tensor.ones([2, 3, 4])
  let tall = @tensor.ones([2, 4, 2])
  let prod = bmm(wide, tall)
  assert_eq(prod.shape, [2, 3, 2])
  // Every entry is the length of the inner dimension.
  for v in prod.data {
    assert_eq(v, 4.0)
  }
}

///|
test "bmm routes gradients to both operands" {
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    [2, 2, 2],
    requires_grad=true,
  )
  let b = @tensor.ones([2, 2, 2], requires_grad=true)
  let loss = sum(bmm(a, b))
  loss.backward()
  // d/da of sum(a @ ones) counts the columns, once per batch entry.
  assert_eq(a.grad.unwrap(), [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
  // d/db of sum(a @ b) is a^T @ ones, i.e. the column sums of each batch matrix.
  assert_eq(b.grad.unwrap(), [4.0, 4.0, 6.0, 6.0, 12.0, 12.0, 14.0, 14.0])
}

///|
test "bmm rejects rank, batch and inner dimension mismatches" {
  let a = @tensor.ones([2, 2, 3])
  let rank2 = try {
    ignore(bmm(@tensor.ones([2, 3]), @tensor.ones([3, 2])))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(rank2)
  let batch = try {
    ignore(bmm(a, @tensor.ones([3, 3, 2])))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(batch)
  let inner = try {
    ignore(bmm(a, @tensor.ones([2, 4, 2])))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(inner)
}
