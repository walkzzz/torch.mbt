// S44: the confusion matrix's degenerate cells and its refusal surface.
//
// A confusion matrix is a report, and a report can fail in two directions. On
// the score side, an empty table or an absent class must answer 0 rather than
// divide by zero or invent a perfect recall. On the input side, a flat input, a
// target count that disagrees with the rows, a non-positive batch size, a model
// whose logits are not `[N, C]`, an empty visit and a target class outside the
// columns must all be refused before cells are indexed.
//
// The predicted-class guard inside the loop is unreachable: `row_argmax` only
// ever returns an index in `[0, shape[1])`, and `classes` is that same
// `shape[1]`, so the range check can never fire. It is recorded in
// `docs/limits.md` with this test as evidence instead of being left as an
// unexplained uncovered line.

///|
test "an empty confusion table reports zero on every score" {
  let empty : Confusion = { classes: 2, cells: Array::make(4, 0), }
  assert_eq(empty.total(), 0)
  assert_true(empty.accuracy() == 0.0)
  // A class with no samples reports 0 rather than an invented perfect score.
  assert_true(empty.recall(0) == 0.0)
  // Out-of-range classes answer 0 like `count` does, not a crash.
  assert_true(empty.recall(-1) == 0.0)
  assert_true(empty.recall(2) == 0.0)
  assert_true(empty.precision(0) == 0.0)
  assert_true(empty.precision(-1) == 0.0)
  assert_true(empty.precision(2) == 0.0)
  assert_true(empty.f1(0) == 0.0)
  assert_true(empty.macro_f1() == 0.0)
  // A zero-class table has no rows and no columns, but still exports a header.
  let zero : Confusion = { classes: 0, cells: [], }
  assert_eq(zero.classes(), 0)
  assert_eq(zero.total(), 0)
  assert_true(zero.accuracy() == 0.0)
  assert_true(zero.recall(0) == 0.0)
  assert_true(zero.precision(0) == 0.0)
  assert_true(zero.macro_f1() == 0.0)
  assert_eq(zero.to_csv(), "truth\\predicted")
}

///|
test "confusion_matrix refuses bad shapes, batches and logits ranks" {
  let (inputs, targets) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  let flat = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let rank = try {
    ignore(confusion_matrix(m, flat, targets))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rank, "InvalidArgument: confusion_matrix expects an [N, ...] input, got rank 1",
  )
  let short = @tensor.Tensor::from_data(
    [0.0, 0.0, 1.0],
    [3],
    dtype=@core.DType::I32,
  )
  let rows = try {
    ignore(confusion_matrix(m, inputs, short))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rows, "ShapeMismatch: confusion_matrix needs one target per row: 3 vs 4",
  )
  let zero = try {
    ignore(confusion_matrix(m, inputs, targets, batch_size=0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    zero, "InvalidArgument: confusion_matrix batch_size must be positive, got 0",
  )
  let negative = try {
    ignore(confusion_matrix(m, inputs, targets, batch_size=-2))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    negative, "InvalidArgument: confusion_matrix batch_size must be positive, got -2",
  )
  // Flattening from dim 0 turns [4, 2] into [8]: the model returns rank 1, not
  // the `[N, classes]` logits the matrix counts pairs from.
  let flattener = @nn.Flatten::new(start_dim=0)
  let flat_model : &@nn.Module = flattener
  let logits = try {
    ignore(confusion_matrix(flat_model, inputs, targets))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    logits, "ShapeMismatch: confusion_matrix needs [N, classes] logits, got rank 1",
  )
}

///|
test "confusion_matrix refuses an empty visit and out-of-range targets" {
  let (inputs, targets) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  // `drop_last` with a batch larger than the dataset: no batch runs, so there
  // are no classes to size a table with.
  let empty = try {
    ignore(confusion_matrix(m, inputs, targets, batch_size=8, drop_last=true))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(empty, "InvalidArgument: confusion_matrix visited no samples")
  // A target class beyond the model's columns would index outside the table.
  let high = @tensor.Tensor::from_data(
    [5.0, 0.0, 1.0, 0.0],
    [4],
    dtype=@core.DType::I32,
  )
  let above = try {
    ignore(confusion_matrix(m, inputs, high))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(above, "IndexOutOfBounds: target class 5 outside [0, 2)")
  // Negative labels take the same guard; the message keeps the caller's value.
  let low = @tensor.Tensor::from_data(
    [-1.0, 0.0, 1.0, 0.0],
    [4],
    dtype=@core.DType::I32,
  )
  let below = try {
    ignore(confusion_matrix(m, inputs, low))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(below, "IndexOutOfBounds: target class -1 outside [0, 2)")
}
