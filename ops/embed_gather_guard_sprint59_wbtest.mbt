///|
/// S59: the shape refusals at the top of `embedding_gather` and `gather`, and the
/// redundant dtype guard inside `select`.
///
/// Both lookups open with a precondition on the *rank* rather than the values, and
/// a rank check is the one guard a table lookup can never recover from: a rank-1
/// weight has no row stride to multiply by, and a rank-0 data tensor has no axis to
/// read along. They were the last unreached lines in their files, which is why they
/// are pinned here with the message text a caller will actually see.
///
/// `select` carries a second dtype check that `check_compatible` already makes on
/// the same operands a few lines earlier, so its message can never be the one
/// raised. It is removed rather than tested: two guards for one condition means the
/// second is dead, and a dead message reads like a behaviour nobody verified.

///|
test "embedding_gather requires a rank-2 table" {
  // A rank-1 table still has rows, but no column stride: the gather would have to
  // guess the dimension it emits, so the rank is checked before anything is read.
  let flat = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let idx = @tensor.Tensor::from_data([0.0, 2.0], [2])
  let rank = try {
    ignore(embedding_gather(flat, idx))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rank, "InvalidArgument: embedding weight must be rank 2 [num_embeddings, dim], got rank 1",
  )
  // The healthy path: a rank-2 index tensor yields `indices.shape ++ [dim]`, and a
  // repeated index accumulates twice its gradient.
  let weight = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let pairs = @tensor.Tensor::from_data([1.0, 1.0], [1, 2])
  let out = embedding_gather(weight, pairs)
  assert_eq(out.shape[2], 2)
  assert_eq(out.data[0], 3.0)
  assert_eq(out.data[1], 4.0)
  assert_eq(out.data[2], 3.0)
  assert_eq(out.data[3], 4.0)
  sum(out).backward()
  let grad = weight.grad.unwrap()
  assert_eq(grad[0], 0.0)
  assert_eq(grad[2], 2.0)
}

///|
test "gather needs an axis to gather along" {
  let scalar = @tensor.Tensor::from_data([7.0], [])
  let idx = @tensor.Tensor::from_data([0.0], [])
  let rank = try {
    ignore(gather(scalar, 0, idx))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(rank, "InvalidArgument: gather needs at least one axis")
  // A negative `dim` counts from the right, and the result takes the index shape.
  let t = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let sel = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0], [2, 2])
  let out = gather(t, -1, sel)
  assert_eq(out.data[0], 2.0)
  assert_eq(out.data[1], 1.0)
  assert_eq(out.data[2], 3.0)
  assert_eq(out.data[3], 4.0)
}
