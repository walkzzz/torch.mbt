///|
/// S22: the gradient checker as an object under test.
///
/// `gradcheck` is what the rest of the suite trusts when it says a derivative
/// is right, so its own failure modes matter as much as its successes. Two of
/// them are silent if untested: a report that is `ok` regardless of the
/// numbers, and a refusal that names the wrong reason. The assertions below
/// separate "the check ran and agreed" from "the check ran and disagreed" by
/// tightening the tolerance below the f32 noise floor of the finite
/// difference, which no correct derivative can meet.

///|
test "numerical_grad reproduces the derivative of a known quadratic" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let g = numerical_grad(x => @ops.sum(@ops.mul(x, x)), x)
  assert_eq(g.shape, [3])
  // d/dx sum(x*x) = 2x, and the central difference is exact up to f32 noise.
  let expected = [2.0, 4.0, 6.0]
  for i, v in expected {
    assert_true((g.data[i] - v).abs() < 1.0e-3)
  }
}

///|
test "check agrees with a correct derivative at the default tolerance" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let report = check(x => @ops.sum(@ops.mul(x, x)), x)
  assert_true(report.ok)
  assert_eq(report.checked, 3)
  assert_true(report.max_abs_error <= 1.0e-2)
}

///|
test "check reports a disagreement when the tolerance is below the noise" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  // The central difference of an f32 evaluation cannot be exact to 1e-9; if
  // this still reported ok, `ok` would not be reading the numbers at all.
  let tight = check(x => @ops.sum(@ops.mul(x, x)), x, atol=1.0e-9, rtol=1.0e-9)
  assert_false(tight.ok)
  assert_true(tight.max_abs_error > 0.0)
  // assert_ok is the same judgement, raised with the measured numbers.
  let message = try {
    ignore(
      assert_ok(x => @ops.sum(@ops.mul(x, x)), x, atol=1.0e-9, rtol=1.0e-9),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(message.has_prefix("InvalidArgument: gradcheck failed: max_abs="))
  assert_true(message.contains("over 3 entries"))
}

///|
test "check refuses the three inputs it cannot differentiate" {
  let empty = @tensor.zeros([0], requires_grad=true)
  let message = try {
    ignore(check(x => @ops.sum(x), empty))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(message, "InvalidArgument: gradcheck needs a non-empty input")
  let frozen = @tensor.ones([3])
  let frozen_message = try {
    ignore(check(x => @ops.sum(x), frozen))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    frozen_message, "InvalidArgument: gradcheck needs requires_grad=true on its input",
  )
  // A tensor-valued output has no single upstream gradient; picking data[0]
  // would check one coordinate and call the rest verified.
  let wide = @tensor.ones([3], requires_grad=true)
  let wide_message = try {
    ignore(check(x => x, wide))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    wide_message, "InvalidArgument: gradcheck needs a scalar output, got [3]",
  )
}

///|
test "check_vjp validates the cotangent shape and uses all of it" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let wrong = @tensor.ones([2])
  let message = try {
    ignore(check_vjp(x => @ops.mul(x, x), x, wrong))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "ShapeMismatch: check_vjp cotangent has shape [2], op returns [3]",
  )
  // An asymmetric cotangent exercises the off-diagonal terms of the Jacobian;
  // `ones` would only ever see row sums.
  let cotangent = @tensor.Tensor::from_data([0.3, -1.7, 2.1], [3])
  let report = check_vjp(x => @ops.mul(x, x), x, cotangent)
  assert_true(report.ok)
  assert_eq(report.checked, 3)
}
