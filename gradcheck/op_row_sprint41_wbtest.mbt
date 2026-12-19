///|
/// S41: a row of the op table that raises becomes a failed row, not a failed
/// table.
///
/// `ops_check` is a table, and a table's value is that one broken row does not
/// hide the others. So `row` / `row_vjp` wrap `check` / `check_vjp` in a `catch`
/// that turns the raised error into a note on that row, with a zeroed report.
/// That arm never fires in a healthy build -- which is exactly why it needs a
/// test that makes it fire: the failure path of a diagnostic tool is the one
/// path nothing exercises until a derivative is already wrong, and a diagnostic
/// tool that panics on the case it exists to report is worse than none.
///
/// The rows here are hand-written probes rather than entries of `ops_check`: the
/// point is the error handling, not the arithmetic, so the closures raise on
/// purpose and the shapes do not match on purpose.

///|
test "a raising row keeps its note and reports nothing checked" {
  let x = @tensor.randn([4], seed=901, requires_grad=true)
  let row = row(
    "exploding",
    fn(_x) raise @core.TorchError {
      raise @core.InvalidArgument("probe exploded")
    },
    x,
  )
  assert_false(row.ok())
  assert_eq(row.note(), "InvalidArgument: probe exploded")
  assert_eq(row.name(), "exploding")
  // A failed row carries the empty report, so an aggregate that sums `checked`
  // cannot mistake it for a row that was compared.
  assert_eq(row.report().checked, 0)
  assert_eq(row.report().max_abs_error, 0.0)
  assert_false(row.report().ok)
}

///|
test "a bad cotangent fails the vjp row with the shapes named" {
  let x = @tensor.randn([4], seed=902, requires_grad=true)
  // f returns shape [4]; the cotangent below has 3 elements.
  let wrong = @tensor.randn([3], seed=903)
  let row = row_vjp(
    "shape_mismatch",
    fn(v) raise @core.TorchError { @ops.mul_scalar(v, 2.0) },
    x,
    wrong,
  )
  assert_false(row.ok())
  assert_true(row.note().contains("check_vjp cotangent has shape"))
  assert_eq(row.report().checked, 0)
}

///|
test "a healthy row next to a broken one still reports ok" {
  let x = @tensor.randn([5], seed=904, requires_grad=true)
  // The same table holds both kinds of row, and the healthy one is unaffected:
  // the failure is local to the row that raised.
  let broken = row(
    "broken",
    fn(_x) raise @core.TorchError { raise @core.InvalidArgument("nope") },
    x,
  )
  let healthy = row(
    "healthy",
    fn(v) raise @core.TorchError { @ops.sum(@ops.mul_scalar(v, 3.0)) },
    x,
  )
  assert_false(broken.ok())
  assert_true(healthy.ok())
  assert_eq(healthy.note(), "")
  assert_true(healthy.report().ok)
  assert_eq(healthy.report().checked, 5)
}
