///|
/// A gradient that reaches a copy has to keep going to whatever the copy came
/// from. Before this, `sum(x.copy()).backward()` left `x.grad` empty while the
/// copy's own `grad` was filled in: the loss was computed from `x`, the optimizer
/// only ever saw zeros, and no error was raised anywhere.
test "the gradient of a copy reaches its source" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  sum(x.copy()).backward()
  match x.grad_tensor() {
    Some(g) => {
      assert_eq(g.get1(0), 1.0)
      assert_eq(g.get1(1), 1.0)
      assert_eq(g.get1(2), 1.0)
    }
    None => assert_true(false)
  }
}

///|
/// Chained through an op on both sides, so a copy that merely forwards `grad`
/// unchanged is still exercised where the incoming gradient is not ones.
test "a copy in the middle of a graph forwards the real gradient" {
  let x = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let w = @tensor.Tensor::from_data([10.0, 20.0], [2])
  sum(mul(x.copy(), w)).backward()
  match x.grad_tensor() {
    Some(g) => {
      assert_eq(g.get1(0), 10.0)
      assert_eq(g.get1(1), 20.0)
    }
    None => assert_true(false)
  }
}
