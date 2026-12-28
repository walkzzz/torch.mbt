///|
/// `reshape` is the one view whose `-1` inference can fail four different ways,
/// and none of those four paths was covered: the inference itself was only ever
/// exercised through the happy path that the training loop happens to need.
test "reshape infers the missing dimension from the element count" {
  let x = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let trailing = x.reshape([-1, 2])
  assert_eq(trailing.shape, [3, 2])
  assert_eq(trailing.get2(0, 0), 1.0)
  assert_eq(trailing.get2(2, 1), 6.0)
  let leading = x.reshape([2, -1])
  assert_eq(leading.shape, [2, 3])
}

///|
test "reshape rejects a second inferred dimension" {
  let x = ones([2, 3])
  let rejected = try {
    ignore(x.reshape([-1, -1]))
    false
  } catch {
    @core.InvalidArgument(msg) => msg == "only one dimension can be inferred"
    _ => false
  }
  assert_true(rejected)
}

///|
test "reshape rejects an inferred dimension that does not divide the count" {
  let x = ones([2, 3])
  let rejected = try {
    ignore(x.reshape([-1, 4]))
    false
  } catch {
    @core.ShapeMismatch(msg) => msg == "cannot infer shape [-1, 4]"
    _ => false
  }
  assert_true(rejected)
}

///|
/// A known side of zero makes the division impossible for a different reason:
/// `numel % 0` is not a remainder, so the guard has to look at zero first.
test "reshape rejects an inference guarded by a zero dimension" {
  let x = ones([2, 3])
  let rejected = try {
    ignore(x.reshape([0, -1]))
    false
  } catch {
    @core.ShapeMismatch(msg) => msg == "cannot infer shape [0, -1]"
    _ => false
  }
  assert_true(rejected)
}

///|
test "reshape rejects a target with a different element count" {
  let x = ones([2, 3])
  let rejected = try {
    ignore(x.reshape([4]))
    false
  } catch {
    @core.ShapeMismatch(msg) => msg == "cannot reshape [2, 3] into [4]"
    _ => false
  }
  assert_true(rejected)
}

///|
test "flatten rejects a start axis past the last one" {
  let x = ones([2, 3])
  let rejected = try {
    ignore(x.flatten_from(2))
    false
  } catch {
    @core.InvalidArgument(msg) => msg == "flatten start out of range"
    _ => false
  }
  assert_true(rejected)
}

///|
/// A reshape shares the buffer rather than copying it, so the gradient has to
/// come back through the same link: if the view ever became a copy, this
/// gradient would silently stop at the reshape and a model built on it would
/// look untrained without any error being raised.
test "a reshape passes the gradient straight through" {
  let x = Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  let view = x.reshape([3, 2])
  view.backward_with(ones(view.shape))
  match x.grad {
    None => fail("the reshape cut the gradient")
    Some(g) => {
      assert_eq(g.length(), 6)
      for i in 0..<g.length() {
        assert_eq(g[i], 1.0)
      }
    }
  }
}
