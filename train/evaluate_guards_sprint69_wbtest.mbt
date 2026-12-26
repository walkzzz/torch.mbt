// S69: an evaluation over zero batches must be refused, not divided by zero.
//
// `evaluate` ends with `total_loss / visited` and `correct / visited`. Two
// inputs reach `visited == 0` without tripping any earlier guard: an empty
// dataset (no batches at all), and `drop_last=true` with a batch larger than
// the dataset (every batch dropped). Both used to fall through to the final
// division, and the `visited == 0` raise was never executed by a test.
//
// The two cases are asserted separately because they arrive from different
// caller mistakes: one passes no data, the other asks for a batch size that
// cannot form a full batch. The same dataset evaluated with `drop_last=false`
// answers normally, which shows the refusal is about the dropped batches and
// not the data.

///|
test "evaluate refuses an empty dataset instead of dividing by zero" {
  let model = class0_model()
  let m : &@nn.Module = model
  let inputs : @tensor.Tensor = @tensor.zeros([0, 2])
  let targets : @tensor.Tensor = @tensor.zeros([0], dtype=@core.DType::I32)
  let empty = try {
    ignore(evaluate(m, inputs, targets))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(empty, "InvalidArgument: evaluate visited no samples")
}

///|
test "evaluate refuses a drop_last run that keeps no batch at all" {
  let (inputs, targets) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  // 4 rows, batch of 8, drop_last: the single partial batch is dropped.
  let dropped = try {
    ignore(evaluate(m, inputs, targets, batch_size=8, drop_last=true))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(dropped, "InvalidArgument: evaluate visited no samples")
  // Same rows, same batch size, last partial batch kept: 4 samples visited.
  let kept = evaluate(m, inputs, targets, batch_size=8, drop_last=false)
  assert_eq(kept.samples(), 4)
  assert_eq(kept.batches(), 1)
}
