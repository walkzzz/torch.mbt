///|
/// S49: the SGD helpers around parameters that carry no gradient, plus the
/// canonical quadratic objective.
///
/// `None` and `0.0` are different facts: an unused parameter has no `grad` at
/// all, while a parameter whose gradient happens to be zero has `Some([0.0])`.
/// The clipping helpers iterate over parameters and must skip the missing ones
/// without writing a zero vector back or letting the healthy ones escape the
/// clip. `clip_grad_norm_per_param` has one structurally unreachable arm --
/// a `None` gradient inside the `norm > max_norm` branch -- because
/// `grad_norms` reports `0.0` for it and `max_norm` is positive; that arm is
/// recorded in `docs/limits.md` with this test as evidence.

///|
test "quadratic_loss is w times w in both value and gradient" {
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let loss = quadratic_loss(w)
  assert_eq(loss.shape, [3])
  for i in 0..<3 {
    assert_true(loss.data[i] == w.data[i] * w.data[i])
  }
  @ops.sum(loss).backward()
  match w.grad {
    Some(g) =>
      for i in 0..<3 {
        assert_true((g[i] - 2.0 * w.data[i]).abs() < 1.0e-5)
      }
    None => fail("quadratic_loss produced no gradient")
  }
}

///|
test "global clipping and norm reporting skip missing gradients" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2])
  a.set_grad([3.0, 4.0])
  let none = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let norms = grad_norms([a, none])
  assert_eq(norms.length(), 2)
  assert_true((norms[0] - 5.0).abs() < 1.0e-6)
  assert_eq(norms[1], 0.0)
  let total = clip_grad_norm([a, none], 1.0)
  assert_true((total - 5.0).abs() < 1.0e-6)
  match a.grad {
    Some(g) => {
      assert_true((g[0] - 0.6).abs() < 1.0e-5)
      assert_true((g[1] - 0.8).abs() < 1.0e-5)
    }
    None => fail("clipped gradient disappeared")
  }
  assert_true(none.grad is None)
  assert_true(none.data[0] == 1.0 && none.data[1] == 2.0)
  let c = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [3])
  c.set_grad([5.0, -5.0, 1.0])
  clip_grad_value([c, none], 2.0)
  match c.grad {
    Some(g) => {
      assert_true(g[0] == 2.0)
      assert_true(g[1] == -2.0)
      assert_true(g[2] == 1.0)
    }
    None => fail("value-clipped gradient disappeared")
  }
  assert_true(none.grad is None)
}

///|
test "per-parameter clipping caps the healthy tensor and leaves none alone" {
  let big = @tensor.Tensor::from_data([0.0, 0.0], [2])
  big.set_grad([3.0, 4.0])
  let none = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let reported = clip_grad_norm_per_param([big, none], 1.0)
  assert_true((reported - 1.0).abs() < 1.0e-6)
  match big.grad {
    Some(g) => {
      assert_true((g[0] - 0.6).abs() < 1.0e-5)
      assert_true((g[1] - 0.8).abs() < 1.0e-5)
    }
    None => fail("clipped gradient disappeared")
  }
  assert_true(none.grad is None)
  assert_true(none.data[0] == 1.0 && none.data[1] == 2.0)
}
