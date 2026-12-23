///|
/// S37: the two shape-view refusals, and the edges of the range constructors.
///
/// `transpose` and `t` are the cheapest way to get a shape wrong, and both fail
/// before building anything. The refusal text is the whole contract: an axis past
/// the rank and an axis past the rank *from the right* are the same mistake from
/// the caller's side (an index that does not exist), and `t()` on anything but
/// rank 2 is not a special case of it -- it is the wrong operation, since the
/// caller wanted a matrix transpose and does not have a matrix.
///
/// S67 changed which side of that line `-1` falls on: a negative axis is now read
/// from the right, as `narrow` / `softmax` / `concat` / `stack` and the IR's
/// `dim_of` already did, so `-1` on rank 2 is the legal last axis and `-3` is the
/// out-of-range one. See `view_negative_axis_sprint67_wbtest.mbt` for the
/// behaviour and `ir/transpose_negative_axis_sprint67_wbtest.mbt` for why.
///
/// The constructors are checked on their edges rather than in the middle: an
/// empty range is legal and must produce a zero-length tensor instead of
/// erroring, a fractional step is counted by `ceil` (so `[0, 1)` in steps of
/// 0.25 is four elements, not three), and `eye(0)` is a legal empty matrix.

///|
test "transpose refuses an axis that does not exist, whichever side it comes from" {
  let m = Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  // `-3` on rank 2 resolves to `-1`: past the rank from the right.
  let negative = try {
    ignore(m.transpose(-3, 0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(negative, "InvalidArgument: transpose dimension out of range")
  let too_large = try {
    ignore(m.transpose(0, 2))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(too_large, "InvalidArgument: transpose dimension out of range")
  // A legal pair still works, and both axes are exchanged with their data.
  let flipped = m.transpose(0, 1)
  assert_eq(flipped.data[1], 3.0)
  assert_eq(flipped.data[2], 2.0)
}

///|
test "t() is only for rank 2, and agrees with transpose when it applies" {
  let cube = Tensor::from_data([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [
    2, 2, 2,
  ])
  let message = try {
    ignore(cube.t())
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(message, "InvalidArgument: t() expects a rank-2 tensor")
  let matrix = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let transposed = matrix.t()
  assert_eq(transposed.shape[0], 3)
  assert_eq(transposed.shape[1], 2)
  // Row 0 of the transpose is column 0 of the source.
  for i in 0..<2 {
    assert_eq(transposed.data[i], matrix.data[i * 3])
  }
}

///|
test "arange counts with ceil and treats an empty range as legal" {
  let whole = arange(0.0, 3.0)
  assert_eq(whole.shape[0], 3)
  assert_eq(whole.data[2], 2.0)
  // [0, 1) in steps of 0.25 has four elements: the upper bound is exclusive but
  // the count is a ceiling, so the last value is 0.75 and not 1.0.
  let quarters = arange(0.0, 1.0, step=0.25)
  assert_eq(quarters.shape[0], 4)
  assert_eq(quarters.data[3], 0.75)
  // Both directions of an empty range are zero-length, not an error.
  assert_eq(arange(2.0, 2.0).shape[0], 0)
  assert_eq(arange(5.0, 2.0).shape[0], 0)
  let message = try {
    ignore(arange(0.0, 1.0, step=0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(message, "InvalidArgument: arange step must be positive")
}

///|
test "eye writes the diagonal and an empty eye is legal" {
  let identity = eye(3)
  assert_eq(identity.shape[0], 3)
  assert_eq(identity.shape[1], 3)
  for i in 0..<3 {
    for j in 0..<3 {
      let expected = if i == j { 1.0 } else { 0.0 }
      assert_eq(identity.data[i * 3 + j], expected)
    }
  }
  // A zero-size matrix is not an error: the loop simply never runs.
  let empty = eye(0)
  assert_eq(empty.shape[0], 0)
  assert_eq(empty.data.length(), 0)
}
