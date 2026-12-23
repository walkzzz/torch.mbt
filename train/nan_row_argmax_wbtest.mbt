///|
/// S62: the row-wise argmax has to answer the same way as the global one.
///
/// `row_argmax` is the metric-side copy of `ops.argmax`, and it carried the same
/// comparison-only scan: a NaN in the first column won by default, a NaN anywhere
/// else was skipped, so the reported class depended on the column the NaN sat in.
/// Accuracy then differed between two orderings of the same scores.

///|
test "row_argmax points at a NaN instead of the largest finite score" {
  let nan = 0.0 / 0.0
  let t = @tensor.Tensor::from_data(
    [1.0, nan, 9.0, 9.0, nan, 1.0, 9.0, 1.0, nan],
    [3, 3],
  )
  assert_eq(row_argmax(t), [1, 1, 2])
}

///|
test "row_argmax on finite scores still picks the largest column" {
  let t = @tensor.Tensor::from_data([1.0, 9.0, 3.0, -1.0, -9.0, -3.0], [2, 3])
  assert_eq(row_argmax(t), [1, 0])
}
