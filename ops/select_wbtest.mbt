///|
test "select picks per element and routes the gradient by branch" {
  let cond = @tensor.Tensor::from_data([1.0, 0.0, 1.0, 0.0], [2, 2])
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [10.0, 20.0, 30.0, 40.0],
    [2, 2],
    requires_grad=true,
  )
  let out = select(cond, a, b)
  assert_eq(out.data, [1.0, 20.0, 3.0, 40.0])
  let loss = sum(out)
  loss.backward()
  // Only the positions that took `a` send it gradient, and vice versa.
  assert_eq(a.grad.unwrap(), [1.0, 0.0, 1.0, 0.0])
  assert_eq(b.grad.unwrap(), [0.0, 1.0, 0.0, 1.0])
}

///|
test "select broadcasts a column condition against a matrix" {
  let cond = @tensor.Tensor::from_data([1.0, 0.0], [2, 1])
  let a = @tensor.ones([2, 3])
  let b = @tensor.zeros([2, 3])
  let out = select(cond, a, b)
  assert_eq(out.shape, [2, 3])
  // Row 0 takes the ones, row 1 takes the zeros.
  assert_eq(out.data, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
}

///|
test "masked fill replaces only the masked positions" {
  let t = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let mask = @tensor.Tensor::from_data([0.0, 1.0, 0.0, 0.0], [2, 2])
  let out = masked_fill(t, mask, value=-100.0)
  assert_eq(out.data, [1.0, -100.0, 3.0, 4.0])
  let loss = sum(out)
  loss.backward()
  // The filled position is detached from the loss.
  assert_eq(t.grad.unwrap(), [1.0, 0.0, 1.0, 1.0])
  // An incompatible branch dtype is rejected rather than silently cast.
  let bad = try {
    ignore(
      select(
        mask,
        t,
        @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0], [2, 2], dtype=@core.F16),
      ),
    )
    false
  } catch {
    @core.DTypeMismatch(_) => true
    _ => false
  }
  assert_true(bad)
}
