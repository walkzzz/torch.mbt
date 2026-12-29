///|
/// S247: the mask a `select` takes may be `BOOL` or the data's own dtype.
///
/// S62 pinned the opposite (a `BOOL` mask was refused, and the message named both
/// dtypes). That boundary moved because `@ops.attention` has taken a `BOOL` mask
/// since 0.1.396 — the two masking entry points must not disagree about the same
/// argument — and because the workaround for a bool mask (multiplying it by
/// `-1e30`) stops working once the scores pass `1e30`.
///
/// What S62 was actually guarding is still guarded: an `I32` mask against `F32`
/// data is refused, because "read arbitrary integers as booleans" is where a mask
/// quietly turns into a mis-scaled multiply. Both halves are pinned here so the
/// boundary cannot drift in either direction unnoticed.

///|
test "a BOOL mask is accepted by select and masked_fill" {
  let data = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let boolean = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0],
    [3],
    dtype=@core.DType::BOOL,
  )
  // select takes the `a` branch where the mask is non-zero.
  assert_eq(select(boolean, data, @tensor.zeros([3])).data, [1.0, 0.0, 3.0])
  assert_eq(masked_fill(data, boolean, value=-1.0).data, [-1.0, 2.0, -1.0])
}

///|
test "a non-BOOL mask of a different dtype is still refused, naming both" {
  let data = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let integers = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0],
    [3],
    dtype=@core.I32,
  )
  assert_eq(
    ops_guard_message(() => ignore(select(integers, data, data))),
    "DTypeMismatch: operands have different dtypes: f32 vs i32",
  )
  assert_eq(
    ops_guard_message(() => ignore(masked_fill(data, integers))),
    "DTypeMismatch: operands have different dtypes: f32 vs i32",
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
