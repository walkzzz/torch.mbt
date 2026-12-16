///|
/// A cotangent lets `check` look at a tensor-valued op without hand-writing the
/// weighted sum at the call site.
test "check_vjp accepts a tensor-valued op with an asymmetric cotangent" {
  let x = @tensor.randn([2, 3], seed=650, requires_grad=true)
  let cotangent = @tensor.Tensor::from_data([0.3, -1.7, 2.1, -0.4, 0.9, 1.3], [
    2, 3,
  ])
  let report = check_vjp(x => @ops.softmax(x), x, cotangent)
  inspect(report.ok, content="true")
  inspect(report.checked, content="6")
  // An asymmetric cotangent sees the off-diagonal terms; the worst error is the
  // f32 rounding of a central difference, not a structural mismatch.
  inspect(report.max_rel_error < 1.0e-2, content="true")
}

///|
/// The scalar path and the cotangent path must agree when the cotangent is all
/// ones: `check_vjp(f, x, ones)` is `check(sum . f, x)` written differently, and
/// a divergence would mean one of the two is contracting the wrong axis.
test "ones cotangent reproduces the scalar check exactly" {
  let x1 = @tensor.randn([3], seed=651, requires_grad=true)
  let x2 = @tensor.randn([3], seed=651, requires_grad=true)
  let ones = @tensor.ones([3])
  let via_vjp = check_vjp(x => @ops.silu(x), x1, ones)
  let direct = check(x => @ops.sum(@ops.silu(x)), x2)
  inspect(via_vjp.max_abs_error == direct.max_abs_error, content="true")
  inspect(via_vjp.checked == direct.checked, content="true")
}

///|
/// A cotangent of the wrong shape is an error naming both shapes, not a
/// broadcast that silently drops elements.
test "a mismatched cotangent is rejected" {
  let x = @tensor.randn([2, 3], seed=652, requires_grad=true)
  let wrong = @tensor.ones([3])
  let mut raised = false
  ignore(check_vjp(x => @ops.softmax(x), x, wrong)) catch {
    _ => raised = true
  }
  inspect(raised, content="true")
  // The same guard refuses a cotangent for an op that returns one element.
  let scalar_x = @tensor.randn([2], seed=653, requires_grad=true)
  let mut raised2 = false
  ignore(check_vjp(x => @ops.sum(@ops.tanh(x)), scalar_x, @tensor.ones([2]))) catch {
    _ => raised2 = true
  }
  inspect(raised2, content="true")
}

///|
/// The input still has to be a leaf with `requires_grad`, and an empty one is
/// still refused -- `check_vjp` delegates rather than re-implementing the guards.
test "check_vjp inherits the input guards" {
  let plain = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let mut raised = false
  ignore(check_vjp(x => @ops.tanh(x), plain, @tensor.ones([2]))) catch {
    _ => raised = true
  }
  inspect(raised, content="true")
}
