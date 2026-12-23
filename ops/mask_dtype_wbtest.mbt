///|
/// S62: the mask a `select` takes is a number, and the dtype rules say so.
///
/// `select` / `masked_fill` run the mask through the same `check_compatible` as
/// the arithmetic operators, so the mask, `a` and `b` must all share a dtype. That
/// is what makes `equal_mask` -- which produces `F32` `1.0`/`0.0` -- the natural
/// mask source, and it is why a `BOOL` tensor cannot be handed to `select` even
/// though the library can store one. The refusal is the useful half of the
/// contract: a silently-misread mask applies the wrong branch of every element at
/// once, and nothing downstream can tell that the mask was the wrong dtype.
///
/// Pinned here because the boundary is easy to break in either direction: widening
/// `check_compatible` for a "mask" exception would let `BOOL` through, and pinning
/// it too tightly would stop `F32` masks from broadcasting over the data.

///|
test "a BOOL mask is refused by select and the message names both dtypes" {
  let data = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let boolean = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0],
    [3],
    dtype=@core.DType::BOOL,
  )
  assert_eq(
    ops_guard_message(() => ignore(select(boolean, data, data))),
    "DTypeMismatch: operands have different dtypes: bool vs f32",
  )
  assert_eq(
    ops_guard_message(() => ignore(masked_fill(data, boolean))),
    "DTypeMismatch: operands have different dtypes: f32 vs bool",
  )
}

///|
test "the F32 mask equal_mask produces is accepted and broadcasts" {
  let scores = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let row = @tensor.Tensor::from_data([1.0, 1.0], [2])
  // A per-row mask against a per-element tensor: the same broadcast the
  // arithmetic operators use. Row 0 equals the row vector, row 1 does not.
  let mask = equal_mask(scores, row)
  assert_eq(mask.shape, [2, 2])
  assert_eq(mask.data, [1.0, 0.0, 0.0, 0.0])
  let picked = select(mask, scores, @tensor.zeros([2, 2]))
  assert_eq(picked.data, [1.0, 0.0, 0.0, 0.0])
  // `masked_fill` fills where the mask is non-zero, so only the first element
  // changes.
  let masked = masked_fill(scores, mask, value=-1.0)
  assert_eq(masked.data, [-1.0, 2.0, 3.0, 4.0])
}
