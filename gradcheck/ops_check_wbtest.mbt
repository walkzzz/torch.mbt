///|
/// Checks the table itself: every row must run, pass, and carry a distinct name.
test "every op in the extended check passes" {
  let rows = ops_check()
  for row in rows {
    if !row.ok() {
      let detail = if row.note() == "" {
        "max_abs=\{row.report().max_abs_error}, max_rel=\{row.report().max_rel_error}"
      } else {
        row.note()
      }
      fail("gradcheck failed for \{row.name()}: \{detail}")
    }
  }
}

///|
/// The table is the point: a regression that drops rows would otherwise look
/// like a pass.
test "the extended check covers a broad catalogue" {
  let rows = ops_check()
  if rows.length() < 38 {
    fail("expected at least 38 ops, got \{rows.length()}")
  }
  for row in rows {
    if row.report().checked <= 0 {
      fail("\{row.name()} compared no entries")
    }
  }
}

///|
test "assert_ops_check reports the number of rows it compared" {
  let count = assert_ops_check()
  if count != ops_check().length() {
    fail("assert_ops_check counted \{count} rows")
  }
}

///|
/// The failure path has to work, or a wrong derivative would pass silently.
/// Zero tolerance is the smallest input that makes a correct check fail: f32
/// rounding alone exceeds it.
test "a tolerance nothing can meet is reported as a failure" {
  let x = @tensor.randn([3], seed=642, requires_grad=true)
  let report = check(x => @ops.sum(@ops.exp(x)), x, atol=0.0, rtol=0.0)
  if report.ok {
    fail("an exact comparison of f32 differences reported ok")
  }
  if report.max_abs_error <= 0.0 {
    fail("expected a non-zero difference, got \{report.max_abs_error}")
  }
}

///|
/// Names are what a caller keys on when reporting, so duplicates would hide a
/// row.
test "op names are unique" {
  let rows = ops_check()
  let seen : Array[String] = []
  for row in rows {
    if seen.contains(row.name()) {
      fail("\{row.name()} appears twice")
    }
    seen.push(row.name())
  }
}

///|
/// Seven rows now express their contraction as a cotangent. That refactor has to
/// be numerically inert: the same softmax probe must produce the same error
/// through either spelling, or the two paths disagree about what they measure.
test "a cotangent row matches the hand-written wrapper bit for bit" {
  let x1 = @tensor.randn([2, 3], seed=621, requires_grad=true)
  let x2 = @tensor.randn([2, 3], seed=621, requires_grad=true)
  let probe = @tensor.randn([2, 3], seed=620)
  let via_vjp = check_vjp(x => @ops.softmax(x), x1, probe)
  let hand_written = check(x => @ops.sum(@ops.mul(@ops.softmax(x), probe)), x2)
  inspect(via_vjp.max_abs_error == hand_written.max_abs_error, content="true")
  inspect(via_vjp.checked == hand_written.checked, content="true")
}
