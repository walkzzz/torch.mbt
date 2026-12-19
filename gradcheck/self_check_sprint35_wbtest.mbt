///|
/// S35: the self-check entry point, and the function that ignores its input.
///
/// `self_check` is the call a user runs against their own build: the derivative
/// that is correct on native can drift on wasm or js, so the checker ships a
/// fixed sample and reports one row per hand-written derivative. Two properties
/// matter: the sample must be fixed (otherwise two runs are not comparable, and
/// the numbers in a bug report mean nothing), and the reports must be able to
/// fail (a table that is always green is decoration).
///
/// The awkward case is a function that ignores its input. Its finite differences
/// are all zero, so the numeric side looks perfectly healthy; only the analytic
/// side knows there is nothing to compare. `check` has to say so rather than
/// reporting a match between two zero vectors.

///|
test "the self-check covers the hand-written derivatives and passes on this build" {
  let reports = self_check()
  assert_eq(reports.length(), 5)
  for report in reports {
    assert_true(report.ok)
  }
  // The entry counts are the sizes of the fixed sample, so a report that silently
  // shrank its input would be visible here.
  assert_eq(reports[0].checked, 5)
  assert_eq(reports[1].checked, 5)
  assert_eq(reports[2].checked, 5)
  assert_eq(reports[3].checked, 5)
  assert_eq(reports[4].checked, 3)
}

///|
test "the fixed sample makes two runs comparable bit for bit" {
  let first = self_check()
  let second = self_check()
  for i in 0..<5 {
    // Same process, same sample: the errors have to be identical, not merely
    // close. A random sample would make this assertion fail, which is the point.
    assert_eq(first[i].max_abs_error, second[i].max_abs_error)
    assert_eq(first[i].max_rel_error, second[i].max_rel_error)
    assert_eq(first[i].checked, second[i].checked)
  }
}

///|
test "a function that ignores its input is refused, not reported as a match" {
  // The output requires grad, so `backward` runs happily -- but the graph was
  // built from a fresh scalar and `x` never entered it. The numeric side of this
  // function is five zeros, so a checker that only compared numbers would call it
  // perfect.
  let ignored = @tensor.scalar(1.0, requires_grad=true)
  let x = @tensor.Tensor::from_data([1.0, -2.0, 0.5], [3], requires_grad=true)
  let message = try {
    ignore(check(_x => @ops.sum(@ops.mul(ignored, ignored)), x))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "InvalidArgument: gradcheck: backward produced no gradient",
  )
}

///|
test "the numeric side of an input-independent function really is all zeros" {
  // The companion to the test above: `numerical_grad` sees a flat function and
  // returns zeros, which is why the analytic check has to be the one to refuse.
  let constant = fn(_x) raise @core.TorchError {
    @tensor.scalar(4.0, requires_grad=true)
  }
  let x = @tensor.Tensor::from_data([1.0, -2.0, 0.5], [3], requires_grad=true)
  let numeric = numerical_grad(constant, x)
  for i in 0..<3 {
    assert_eq(numeric.data[i], 0.0)
  }
}
