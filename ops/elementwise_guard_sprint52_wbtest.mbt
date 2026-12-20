///|
/// S52: the remaining refusal and degenerate-gradient branches of the
/// elementwise operators, plus the geometry guards of conv2d / max_pool2d.
///
/// On the elementwise side, `div_scalar(0)` must refuse instead of producing
/// infinities, and the backwards of `pow`, `log`, `sqrt` and `abs` have one
/// branch for a degenerate input (`x == 0`, `x <= 0` or the sign test). Those
/// branches silently return a plausible gradient if wrong, so each is pinned
/// to an exact number.
///
/// On the pooling side, `max_pool2d` and `conv2d` now validate their stride
/// (and `max_pool2d` its kernel) like `avg_pool2d` does: without that, a
/// negative stride reaches the output-size subtraction and a zero stride
/// divides by zero. The two post-division lower-bound guards and conv2d's
/// shape-product check are structurally unreachable and are recorded in
/// `docs/limits.md` with this test as evidence.

///|
fn ops_guard_message(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    ""
  } catch {
    e => e.to_str()
  }
}

///|
test "elementwise unary refusals and zero-gradient branches" {
  assert_eq(
    ops_guard_message(() => ignore(div_scalar(@tensor.ones([2]), 0.0))),
    "InvalidArgument: division by zero scalar",
  )
  let pw = @tensor.Tensor::from_data([0.0, 2.0], [2], requires_grad=true)
  let py = pow_scalar(pw, 2.0)
  sum(py).backward()
  match pw.grad {
    Some(g) => {
      assert_true(g[0] == 0.0)
      assert_true((g[1] - 4.0).abs() < 1.0e-5)
    }
    None => fail("pow_scalar produced no gradient")
  }
  let lx = @tensor.Tensor::from_data([0.0, 2.0], [2], requires_grad=true)
  let ly = log(lx)
  sum(ly).backward()
  match lx.grad {
    Some(g) => {
      assert_true(g[0] == 0.0)
      assert_true((g[1] - 0.5).abs() < 1.0e-5)
    }
    None => fail("log produced no gradient")
  }
  let sx = @tensor.Tensor::from_data([0.0, 4.0], [2], requires_grad=true)
  let sy = sqrt(sx)
  assert_true(sy.data[0] == 0.0)
  assert_true(sy.data[1] == 2.0)
  sum(sy).backward()
  match sx.grad {
    Some(g) => {
      assert_true(g[0] == 0.0)
      assert_true((g[1] - 0.25).abs() < 1.0e-5)
    }
    None => fail("sqrt produced no gradient")
  }
}

///|
test "abs returns magnitude and a sign gradient" {
  let x = @tensor.Tensor::from_data([-2.0, 0.0, 3.0], [3], requires_grad=true)
  let y = abs(x)
  assert_eq(y.data, [2.0, 0.0, 3.0])
  sum(y).backward()
  match x.grad {
    Some(g) => {
      assert_true(g[0] == -1.0)
      assert_true(g[1] == 1.0)
      assert_true(g[2] == 1.0)
    }
    None => fail("abs produced no gradient")
  }
}

///|
test "conv2d and max_pool2d refuse bad geometry" {
  let x4 = @tensor.ones([1, 1, 2, 2])
  let w4 = @tensor.ones([1, 1, 2, 2])
  let x3 = @tensor.ones([1, 2, 2])
  let y = conv2d(x4, w4, None)
  assert_eq(y.shape, [1, 1, 1, 1])
  assert_eq(
    ops_guard_message(() => ignore(conv2d(x3, w4, None))),
    "InvalidArgument: conv2d expects 4-D input and weight",
  )
  assert_eq(
    ops_guard_message(() => ignore(conv2d(x4, x3, None))),
    "InvalidArgument: conv2d expects 4-D input and weight",
  )
  let wrong_channels = @tensor.ones([1, 2, 1, 1])
  assert_eq(
    ops_guard_message(() => ignore(conv2d(x4, wrong_channels, None))),
    "ShapeMismatch: conv2d channel mismatch: 1 vs 2",
  )
  assert_eq(
    ops_guard_message(() => ignore(conv2d(x4, w4, None, stride=0))),
    "InvalidArgument: conv2d stride must be positive",
  )
  assert_eq(
    ops_guard_message(() => ignore(conv2d(x4, w4, None, stride=-1))),
    "InvalidArgument: conv2d stride must be positive",
  )
  let pooled = max_pool2d(x4, 2)
  assert_eq(pooled.shape, [1, 1, 1, 1])
  assert_eq(
    ops_guard_message(() => ignore(max_pool2d(x3, 2))),
    "InvalidArgument: max_pool2d expects a 4-D tensor",
  )
  assert_eq(
    ops_guard_message(() => ignore(max_pool2d(x4, 0))),
    "InvalidArgument: max_pool2d kernel must be positive",
  )
  assert_eq(
    ops_guard_message(() => ignore(max_pool2d(x4, 2, stride=-1))),
    "InvalidArgument: max_pool2d stride must be positive",
  )
}
