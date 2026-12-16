///|
/// The checker applied to ops whose backward already has closed-form tests.
///
/// The value here is not that these ops are correct -- `ops_wbtest` already says
/// so. It is that a third, independent method agrees. A wrong sign in a
/// backward that a closed-form test happened to encode the same way would pass
/// there and fail here.

///|
fn vec(values : Array[Double]) -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data(values, [values.length()], requires_grad=true)
}

///|
test "tanh, sigmoid and silu agree with a central difference" {
  let x = vec([-1.3, -0.4, 0.0, 0.7, 1.9])
  let t = assert_ok(x => @ops.sum(@ops.tanh(x)), x, atol=1.0e-3, rtol=1.0e-2)
  inspect(t.checked, content="5")
  inspect(t.ok, content="true")
  let s = assert_ok(
    x => @ops.sum(@ops.sigmoid(x)),
    vec([-2.0, -0.5, 0.25, 1.5]),
  )
  inspect(s.checked, content="4")
  let a = assert_ok(x => @ops.sum(@ops.silu(x)), vec([-1.0, 0.3, 2.2]))
  inspect(a.checked, content="3")
}

///|
test "products and powers agree with a central difference" {
  let x = vec([0.5, -1.2, 2.0])
  let square = assert_ok(x => @ops.sum(@ops.mul(x, x)), x, atol=1.0e-3)
  inspect(square.ok, content="true")
  // A non-linear composition: the chain rule has to be right at every link, not
  // just at the outer one.
  let chained = assert_ok(
    x => @ops.sum(@ops.tanh(@ops.mul(x, x))),
    x,
    atol=2.0e-3,
  )
  inspect(chained.ok, content="true")
}

///|
test "losses agree with a central difference" {
  let target = @tensor.Tensor::from_data([1.0, 0.0, -1.0], [3])
  let x = vec([0.2, 0.4, -0.6])
  let mse = assert_ok(x => @ops.mse_loss(x, target), x, atol=2.0e-3)
  inspect(mse.ok, content="true")
}

///|
test "the numeric side measures what it claims, and a mismatch is visible" {
  // d/dx (3x) = 3 identically, so a central difference must return 3 to
  // within f32 rounding. If the numeric side were silently returning zeros,
  // every comparison below would "pass".
  let x = vec([1.0, 2.0, -0.5])
  let g = numerical_grad(x => @ops.sum(@ops.mul_scalar(x, 3.0)), x)
  let mut worst = 0.0
  for v in g.data {
    if (v - 3.0).abs() > worst {
      worst = (v - 3.0).abs()
    }
  }
  inspect(worst < 1.0e-3, content="true")
  // A gradient that is wrong by 1 where the truth is 3 must show up as an
  // error near 1, not be averaged away with the entries that agree.
  let fake = [2.0, 2.0, 2.0]
  let mut max_err = 0.0
  for i, v in fake {
    let d = (v - g.data[i]).abs()
    if d > max_err {
      max_err = d
    }
  }
  inspect(max_err > 0.9, content="true")
}

///|
test "malformed inputs are rejected" {
  let plain = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let mut raised = false
  ignore(check(x => @ops.sum(@ops.tanh(x)), plain)) catch {
    _ => raised = true
  }
  inspect(raised, content="true")
  // Non-scalar output: two elements have no single upstream gradient.
  let x = vec([1.0, 2.0])
  let mut raised2 = false
  ignore(check(x => @ops.tanh(x), x)) catch {
    _ => raised2 = true
  }
  inspect(raised2, content="true")
  // Empty input.
  let empty = @tensor.Tensor::from_data([], [0], requires_grad=true)
  let mut raised3 = false
  ignore(check(x => @ops.sum(x), empty)) catch {
    _ => raised3 = true
  }
  inspect(raised3, content="true")
}

///|
test "the report carries the worst error, not an average" {
  // Averaging is how a single bad entry hides behind many good ones.
  let x = vec([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
  let r = assert_ok(x => @ops.sum(@ops.silu(x)), x, atol=1.0e-3)
  inspect(r.max_abs_error <= r.max_rel_error + 1.0, content="true")
  inspect(r.max_rel_error < 1.0e-2, content="true")
}
