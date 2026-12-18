///|
/// S21: gradients through broadcasting.
///
/// The forward direction is easy to get right and easy to check: read the
/// right element of the shorter operand. The backward direction is where the
/// mistake hides -- a broadcast operand is read many times but exists once, so
/// its gradient must be the *sum* over every position that read it. An
/// implementation that wrote instead of accumulated would still produce the
/// correct shape and a plausible value (the contribution of the last output
/// element), so only an exact number catches it.

///|
test "gradients of a broadcast add sum over the expanded axes" {
  let x = @tensor.Tensor::from_data([1.0, 2.0], [2, 1], requires_grad=true)
  let y = @tensor.Tensor::from_data(
    [10.0, 20.0, 30.0],
    [1, 3],
    requires_grad=true,
  )
  let out = add(x, y)
  assert_eq(out.shape, [2, 3])
  assert_eq(out.data, [11.0, 21.0, 31.0, 12.0, 22.0, 32.0])
  sum(out).backward()
  // Each row of x was read three times; dx is the column count.
  assert_eq(x.grad.unwrap(), [3.0, 3.0])
  // Each column of y was read twice; dy is the row count.
  assert_eq(y.grad.unwrap(), [2.0, 2.0, 2.0])
}

///|
test "a scalar operand collects one contribution per output element" {
  let s = @tensor.scalar(2.0, requires_grad=true)
  let m = @tensor.ones([2, 3], requires_grad=true)
  let out = add(s, m)
  assert_eq(out.shape, [2, 3])
  sum(out).backward()
  assert_eq(s.grad.unwrap(), [6.0])
  assert_eq(m.grad.unwrap(), [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
}

///|
test "gradients of a broadcast mul read the other operand, then sum" {
  let x = @tensor.Tensor::from_data([1.0, 2.0], [2, 1], requires_grad=true)
  let y = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3], requires_grad=true)
  let out = mul(x, y)
  assert_eq(out.data, [1.0, 2.0, 3.0, 2.0, 4.0, 6.0])
  sum(out).backward()
  // dx[r] = sum over the three columns of y.
  assert_eq(x.grad.unwrap(), [6.0, 6.0])
  // dy[c] = sum over the two rows of x (1 + 2).
  assert_eq(y.grad.unwrap(), [3.0, 3.0, 3.0])
}

///|
test "gradients of a broadcast div follow the quotient rule" {
  let x = @tensor.Tensor::from_data([4.0, 8.0], [2, 1], requires_grad=true)
  let y = @tensor.Tensor::from_data([2.0, 4.0], [1, 2], requires_grad=true)
  let out = div(x, y)
  assert_eq(out.data, [2.0, 1.0, 4.0, 2.0])
  sum(out).backward()
  // dx = sum(1/y) = 0.5 + 0.25, the same for both rows.
  assert_eq(x.grad.unwrap(), [0.75, 0.75])
  // dy = -sum(x) / y^2: -12/4 and -12/16.
  assert_eq(y.grad.unwrap(), [-3.0, -0.75])
}

///|
test "the same tensor read by two operators accumulates both gradients" {
  let x = @tensor.ones([2, 2], requires_grad=true)
  // Two paths to the same leaf: the fast (same-shape) path and the
  // broadcasting path, so this also checks they agree.
  let both = add(add(x, x), add(x, @tensor.ones([1, 2])))
  sum(both).backward()
  assert_eq(both.data, [4.0, 4.0, 4.0, 4.0])
  assert_eq(x.grad.unwrap(), [3.0, 3.0, 3.0, 3.0])
}
