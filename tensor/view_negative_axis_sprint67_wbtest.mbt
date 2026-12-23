///|
/// S67: a negative axis means "count from the right", in the view ops too.
///
/// `narrow`, `softmax`, `mean_dim`, `sum_dim`, `concat`, `stack` and `gather`
/// already read `-1` as the last axis, and so does the IR: `dim_of` in
/// `ir/shape_infer.mbt` adds the rank to a negative axis before it checks the
/// range, which means a serialized graph with `Transpose(d0=-1)` infers a shape
/// happily. Execution then forwards the raw `-1` to `Tensor::transpose`, which
/// used to reject it -- the graph was blessed at declaration and died at run
/// time, the one place the caller cannot see it coming.
///
/// `unsqueeze` and `flatten_from` had the same `dim < 0` refusal with no graph
/// behind them, so a caller who learned the convention from `narrow` had to
/// relearn it per op. Both now resolve the axis against the rank first and keep
/// their original refusal text for axes that are out of range either way.

///|
test "transpose reads a negative axis from the right" {
  let m = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let last_first = m.transpose(-1, 0)
  assert_eq(last_first.shape, [3, 2])
  let plain = m.transpose(1, 0)
  assert_eq(last_first.shape, plain.shape)
  for i in 0..<6 {
    assert_eq(last_first.data[i], plain.data[i])
  }
  // Both axes negative, and the same pair written positively.
  let both = m.transpose(-2, -1)
  let positive = m.transpose(0, 1)
  assert_eq(both.shape, positive.shape)
  for i in 0..<6 {
    assert_eq(both.data[i], positive.data[i])
  }
  // An axis that is out of range whichever way it is read still refuses, with
  // the same sentence as before: `-3` on rank 2 resolves to `-1`.
  let too_negative = try {
    ignore(m.transpose(-3, 0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(too_negative, "InvalidArgument: transpose dimension out of range")
}

///|
test "unsqueeze reads a negative axis from the right" {
  let v = Tensor::from_data([1.0, 2.0, 3.0], [3])
  assert_eq(v.unsqueeze(-1).shape, [3, 1])
  // `-rank-1` is the leading axis, exactly as `0` is.
  assert_eq(v.unsqueeze(-2).shape, [1, 3])
  let m = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  assert_eq(m.unsqueeze(-3).shape, [1, 2, 3])
  assert_eq(m.unsqueeze(-1).shape, [2, 3, 1])
  // Values survive the view: unsqueeze(-1) is the column the caller expects.
  let column = v.unsqueeze(-1)
  assert_eq(column.data[0], 1.0)
  assert_eq(column.data[2], 3.0)
  // The window is `[-rank-1, rank]`, so `-3` on rank 1 resolves to `-1`.
  let too_negative = try {
    ignore(v.unsqueeze(-3))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(too_negative, "InvalidArgument: unsqueeze dimension out of range")
}

///|
test "flatten_from reads a negative start from the right" {
  let m = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  // Last axis alone: nothing to merge.
  assert_eq(m.flatten_from(-1).shape, [2, 3])
  let cube = zeros([2, 3, 4])
  assert_eq(cube.flatten_from(-2).shape, [2, 12])
  assert_eq(cube.flatten_from(-3).shape, [24])
  let too_negative = try {
    ignore(m.flatten_from(-3))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(too_negative, "InvalidArgument: flatten start out of range")
}
