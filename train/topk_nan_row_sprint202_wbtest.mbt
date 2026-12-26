///|
/// S202: `row_topk` reads `NaN` as the highest score, wherever it sits.
///
/// Before 0.1.358 the selection loop asked `v > best_v` and nothing else. A row
/// whose **first** class was NaN won that row by being unbeatable (`v > NaN` is
/// false, so no later score could replace it) while a NaN anywhere else was
/// skipped as if it were the smallest number. Same broken score, opposite verdict,
/// decided by the column it happened to land in.
test "a NaN wins its row wherever it sits" {
  let nan = 0.0 / 0.0
  let first = @tensor.Tensor::from_data([nan, 0.5, 0.2], [1, 3])
  let last = @tensor.Tensor::from_data([0.5, 0.2, nan], [1, 3])
  let middle = @tensor.Tensor::from_data([0.5, nan, 0.2], [1, 3])
  assert_eq(row_topk(first, k=1), [[0]])
  assert_eq(row_topk(middle, k=1), [[1]])
  assert_eq(row_topk(last, k=1), [[2]])
  // k = 2 still ranks the rest by score: NaN first, then 0.5.
  assert_eq(row_topk(last, k=2), [[2, 0]])
}

///|
/// Two NaNs in one row keep the lower index first — the tie rule the module
/// documents has to cover them too, because `NaN == NaN` is false and the old
/// `v > best_v` could not tell "equal" from "smaller".
test "two NaNs keep the lower class index first" {
  let nan = 0.0 / 0.0
  let t = @tensor.Tensor::from_data([0.9, nan, nan], [1, 3])
  assert_eq(row_topk(t, k=1), [[1]])
  assert_eq(row_topk(t, k=2), [[1, 2]])
  assert_eq(row_topk(t, k=3), [[1, 2, 0]])
}

///|
/// The ordinary case is untouched: descending by score, ties by index, and the
/// rows are independent of each other.
test "ordinary rows still rank by score and keep ties in index order" {
  let t = @tensor.Tensor::from_data([0.1, 0.7, 0.7, 0.2, 0.3, 0.3], [2, 3])
  assert_eq(row_topk(t, k=2), [[1, 2], [1, 2]])
}
