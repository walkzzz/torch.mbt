///|
/// S13: the edge semantics of `topk` that a decoding loop actually depends on —
/// a rank-0 tensor, ties, `k` equal to the whole line, and a permuted input
/// whose last axis is not contiguous. Each case is a separate claim; the
/// contiguous, tie-free case already lives in `ops_index_wbtest.mbt`.
///
/// Ties are the interesting one: `topk` promises "lower index first", which is
/// what makes beam search reproducible, and a stable insertion sort is the only
/// reason it holds.

///|
test "a rank-0 tensor is refused with the reason" {
  let t = @tensor.Tensor::from_data([1.0], [])
  let msg = try {
    ignore(topk(t, 1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "InvalidArgument: topk needs at least one axis")
}

///|
test "equal values keep the lower index first, in both directions" {
  let t = @tensor.Tensor::from_data([3.0, 1.0, 3.0, 2.0], [4])
  let big = topk(t, 2)
  assert_eq(big.values.data, [3.0, 3.0])
  assert_eq(big.indices, [0, 2])
  let small = topk(t, 2, largest=false)
  assert_eq(small.values.data, [1.0, 2.0])
  assert_eq(small.indices, [1, 3])
  // A line of identical values has no value-based ordering left at all, so the
  // indices are the only thing that can be asserted -- and they must be 0, 1.
  let flat = @tensor.Tensor::from_data([2.0, 2.0, 2.0], [3])
  assert_eq(topk(flat, 2).indices, [0, 1])
  assert_eq(topk(flat, 2, largest=false).indices, [0, 1])
}

///|
test "k equal to the line length returns the whole line sorted" {
  let t = @tensor.Tensor::from_data([1.0, 5.0, 3.0], [3])
  let big = topk(t, 3)
  assert_eq(big.values.shape, [3])
  assert_eq(big.values.data, [5.0, 3.0, 1.0])
  assert_eq(big.indices, [1, 2, 0])
  let small = topk(t, 3, largest=false)
  assert_eq(small.values.data, [1.0, 3.0, 5.0])
  assert_eq(small.indices, [0, 2, 1])
}

///|
test "a permuted input is read by stride and routed back to the same slots" {
  // Column maxima of [[1, 5, 3], [4, 0, 2]] are 4, 5, 3 at flat indices 3, 1, 2.
  let t = @tensor.Tensor::from_data(
    [1.0, 5.0, 3.0, 4.0, 0.0, 2.0],
    [2, 3],
    requires_grad=true,
  )
  let flipped = permute(t, [1, 0])
  assert_eq(flipped.shape, [3, 2])
  let picked = topk(flipped, 1)
  assert_eq(picked.values.shape, [3, 1])
  assert_eq(picked.values.data, [4.0, 5.0, 3.0])
  assert_eq(picked.indices, [1, 0, 0])
  let loss = sum(picked.values)
  loss.backward()
  assert_eq(t.grad.unwrap(), [0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
}

///|
test "the result keeps the input dtype and device" {
  let t = @tensor.Tensor::from_data(
    [1.0, 5.0, 3.0],
    [3],
    dtype=@core.F16,
    device=@core.CPU,
  )
  let picked = topk(t, 1)
  assert_true(picked.values.dtype == @core.F16)
  assert_true(picked.values.device == @core.CPU)
  assert_eq(picked.values.data, [5.0])
}
