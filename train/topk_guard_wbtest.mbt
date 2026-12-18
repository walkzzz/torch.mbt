///|
/// The top-k helpers refuse four distinct mistakes, and each refusal carries a
/// number the caller needs to act on: the rank it wanted, the `k` it asked for,
/// the class count it actually has, and the two target counts that disagree.
/// The existing suite only asserted the error *type*, so none of those numbers
/// was checked, and the empty-input branch of `top_k_accuracy` had never run at
/// all - it exists so an empty validation set reports `0.0` instead of dividing
/// by zero into `NaN`.
fn topk_text(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
test "row_topk wants a rank-two tensor and says so for rank one and three" {
  let flat = @tensor.ones([6])
  assert_eq(
    topk_text(() => ignore(row_topk(flat, k=1))),
    "row_topk expects a [N, C] tensor",
  )
  let cube = @tensor.ones([2, 3, 4])
  assert_eq(
    topk_text(() => ignore(row_topk(cube, k=1))),
    "row_topk expects a [N, C] tensor",
  )
}

///|
test "k is refused at both ends with the numbers in the message" {
  let logits = @tensor.ones([2, 3])
  assert_eq(
    topk_text(() => ignore(row_topk(logits, k=0))),
    "top-k needs k >= 1, got 0",
  )
  assert_eq(
    topk_text(() => ignore(row_topk(logits, k=-2))),
    "top-k needs k >= 1, got -2",
  )
  // k larger than the class count is a dataset mix-up, not a request to clamp.
  assert_eq(
    topk_text(() => ignore(row_topk(logits, k=4))),
    "top-k of 4 exceeds the 3 classes available",
  )
  // k equal to the class count is legal and returns a full permutation per row.
  let ranked = row_topk(logits, k=3)
  assert_eq(ranked.length(), 2)
  assert_eq(ranked[0].length(), 3)
}

///|
test "a target count that disagrees with the ranked rows is refused" {
  let ranked = row_topk(@tensor.ones([3, 2]), k=1)
  let two = @tensor.Tensor::from_data([0.0, 1.0], [2], dtype=@core.DType::I32)
  assert_eq(
    topk_text(() => ignore(top_k_accuracy(ranked, two))),
    "top_k_accuracy needs one target per row: 2 vs 3",
  )
}

///|
test "an empty validation set scores zero rather than dividing by zero" {
  let empty : Array[Array[Int32]] = []
  let no_targets = @tensor.Tensor::from_data([], [0], dtype=@core.DType::I32)
  let score = top_k_accuracy(empty, no_targets)
  // Exactly 0.0: a NaN here would poison every average it is added into, and the
  // split is the only place a division by the row count happens.
  assert_eq(score, 0.0)
  assert_false(score.is_nan())
}

///|
test "the logits entry point forwards both of its refusals" {
  let logits = @tensor.ones([2, 3])
  let targets = @tensor.Tensor::from_data(
    [0.0, 1.0],
    [2],
    dtype=@core.DType::I32,
  )
  assert_eq(
    topk_text(() => ignore(top_k_accuracy_of_logits(logits, targets, k=0))),
    "top-k needs k >= 1, got 0",
  )
  assert_eq(
    topk_text(() => ignore(top_k_accuracy_of_logits(logits, targets, k=9))),
    "top-k of 9 exceeds the 3 classes available",
  )
  // With a legal k it is the plain composition of the two helpers.
  assert_eq(top_k_accuracy_of_logits(logits, targets, k=1), 0.5)
}
