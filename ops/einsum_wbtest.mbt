///|
test "einsum ij,jk->ik matches matmul" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([5.0, 6.0, 7.0, 8.0], [2, 2])
  let got = einsum("ij,jk->ik", a, b)
  let want = matmul(a, b)
  assert_eq(got.shape, [2, 2])
  for i in 0..<4 {
    assert_true((got.data[i] - want.data[i]).abs() < 0.000000000001)
  }
  // [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
  assert_eq(got.data, [19.0, 22.0, 43.0, 50.0])
}

///|
test "einsum handles batched contraction and an outer product" {
  // Two batches of two 2x2 matrices.
  let a = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0], [
    2, 2, 2,
  ])
  let b = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 1.0, 0.0, 0.0, 1.0], [
    2, 2, 2,
  ])
  let got = einsum("bij,bjk->bik", a, b)
  assert_eq(got.shape, [2, 2, 2])
  // Batch 0 is the identity times b[0], batch 1 is a[1] times the identity.
  assert_eq(got.data, [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
  // Outer product: no contracted axis at all.
  let u = @tensor.Tensor::from_data([2.0, 3.0], [2])
  let v = @tensor.Tensor::from_data([5.0, 7.0, 11.0], [3])
  let outer = einsum("i,j->ij", u, v)
  assert_eq(outer.shape, [2, 3])
  assert_eq(outer.data, [10.0, 14.0, 22.0, 15.0, 21.0, 33.0])
}

///|
test "einsum gradients land on both operands" {
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [1.0, 0.0, 0.0, 1.0],
    [2, 2],
    requires_grad=true,
  )
  let loss = sum(einsum("ij,jk->ik", a, b))
  loss.backward()
  // d/da of sum(a @ I) is all ones, d/db is ones^T @ a.
  assert_eq(a.grad.unwrap(), [1.0, 1.0, 1.0, 1.0])
  assert_eq(b.grad.unwrap(), [4.0, 4.0, 6.0, 6.0])
}

///|
test "einsum rejects malformed specs and size mismatches" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let no_arrow = try {
    ignore(einsum("ij,jk", a, b))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(no_arrow)
  let rank_mismatch = try {
    ignore(einsum("ijk,jk->ik", a, b))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(rank_mismatch)
  let repeated = try {
    ignore(einsum("ij,jj->ij", a, b))
    false
  } catch {
    @core.BackendUnsupported(_) => true
    _ => false
  }
  assert_true(repeated)
  let size_mismatch = try {
    ignore(
      einsum(
        "ij,jk->ik",
        a,
        @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2]),
      ),
    )
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(size_mismatch)
}
