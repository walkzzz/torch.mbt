///|
/// S191: `assert_ops_check` was the only way to reach its own failure path, and its
/// failure path never ran — `moon coverage analyze` reported both arms of the
/// `detail` branch as uncovered. A verifier whose failure message has never been
/// produced is a verifier that has never been read while it mattered.
///
/// Splitting `assert_op_checks(rows)` out of `assert_ops_check()` makes the failing
/// row injectable, and lets a caller assert a subset of the table instead of all of
/// it.
fn s191_row(name : String, max_abs : Double, note : String) -> OpCheck {
  {
    name,
    report: {
      checked: 1,
      max_abs_error: max_abs,
      max_rel_error: max_abs / 2.0,
      ok: false,
    },
    note,
  }
}

///|
fn s191_ok_row(name : String) -> OpCheck {
  {
    name,
    report: { checked: 1, max_abs_error: 0.0, max_rel_error: 0.0, ok: true, },
    note: "",
  }
}

///|
fn s191_err(rows : Array[OpCheck]) -> String {
  try {
    ignore(assert_op_checks(rows))
    "no error"
  } catch {
    e => e.to_str()
  }
}

///|
test "a failing row with no note is explained by its measured errors" {
  assert_eq(
    s191_err([s191_row("add", 0.25, "")]),
    "InvalidArgument: gradcheck failed for add: max_abs=0.25, max_rel=0.125",
  )
  // A row that carries a note reports the note instead, because a note means the op
  // raised rather than produced numbers — the errors in that report are placeholders
  // (`empty_report`), and printing them would point at the wrong thing.
  assert_eq(
    s191_err([s191_row("conv2d", 9.0, "raised: shape mismatch on weight")]),
    "InvalidArgument: gradcheck failed for conv2d: raised: shape mismatch on weight",
  )
}

///|
test "an all-ok table passes and reports how many rows it checked" {
  let rows = [s191_ok_row("add"), s191_ok_row("mul")]
  assert_eq(s191_err(rows), "no error")
  let n = assert_op_checks(rows) catch { _ => -1 }
  assert_eq(n, 2)
  // An empty table is not a failure: it checked nothing and says so, rather than
  // pretending the suite passed.
  assert_eq(s191_err([]), "no error")
}

///|
test "a failure after a passing row is still reported" {
  // The loop must not stop early, and it must not treat "the first row was fine" as
  // "the table is fine".
  assert_eq(
    s191_err([s191_ok_row("add"), s191_row("tanh", 0.5, "")]),
    "InvalidArgument: gradcheck failed for tanh: max_abs=0.5, max_rel=0.25",
  )
}

///|
test "the real table passes through the split entry point" {
  // The refactor must not have changed what `assert_ops_check` does.
  let n = assert_ops_check() catch { _ => -1 }
  assert_true(n > 0)
}
