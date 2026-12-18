///|
/// S19: `avg_pool2d` had no direct test.
///
/// The operator was exercised only through shape inference, so its arithmetic
/// and its refusals were unpinned. Two things are easy to get wrong here and
/// silent when wrong: the divisor (window area, not the number of contributing
/// elements -- this operator has no padding, so the two agree only because of
/// that) and the backward pass, where overlapping windows must accumulate into
/// the shared inputs rather than overwrite each other.

///|
fn pool_error(input : @tensor.Tensor, kernel : Int32, stride : Int32) -> String {
  try {
    ignore(avg_pool2d(input, kernel, stride~))
    ""
  } catch {
    e => e.to_str()
  }
}

///|
test "avg_pool2d refuses bad geometry, one sentence per rule" {
  let three = @tensor.ones([1, 1, 3])
  assert_eq(
    pool_error(three, 2, 0),
    "InvalidArgument: avg_pool2d expects a 4-D tensor",
  )
  let square = @tensor.ones([1, 1, 3, 3])
  assert_eq(
    pool_error(square, 0, 0),
    "InvalidArgument: avg_pool2d kernel must be positive",
  )
  assert_eq(
    pool_error(square, 2, -1),
    "InvalidArgument: avg_pool2d stride must be positive",
  )
  // A window larger than the input is rejected before the division, so it
  // cannot silently produce a one-element output and read past the input.
  let small = @tensor.ones([1, 1, 2, 2])
  assert_eq(
    pool_error(small, 3, 1),
    "InvalidArgument: avg_pool2d kernel larger than input",
  )
}

///|
test "avg_pool2d averages each window over its own area" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    [1, 1, 3, 3],
  )
  // Stride 1: four overlapping 2x2 windows.
  let overlapped = avg_pool2d(x, 2, stride=1)
  assert_eq(overlapped.shape, [1, 1, 2, 2])
  assert_eq(overlapped.data, [3.0, 4.0, 6.0, 7.0])
  // Default stride is the kernel, so the windows tile instead of overlap.
  let tiled = avg_pool2d(x, 2)
  assert_eq(tiled.shape, [1, 1, 1, 1])
  assert_eq(tiled.data, [3.0])
  // A kernel equal to the input averages everything once.
  let whole = avg_pool2d(x, 3, stride=1)
  assert_eq(whole.data, [5.0])
}

///|
test "overlapping windows accumulate gradients at the shared inputs" {
  let x = @tensor.ones([1, 1, 3, 3], requires_grad=true)
  let loss = sum(avg_pool2d(x, 2, stride=1))
  loss.backward()
  // A mean window sends 1/(k*k) = 0.25 of each outgoing gradient to every cell
  // it covered, so a corner (1 window) gets 0.25, an edge (2) 0.5 and the
  // centre (4) 1.0. Accumulating instead of assigning is what makes the centre
  // four times the corner here.
  assert_eq(x.grad.unwrap(), [0.25, 0.5, 0.25, 0.5, 1.0, 0.5, 0.25, 0.5, 0.25])
}

///|
test "disjoint windows leave each input with a single contribution" {
  let x = @tensor.ones([1, 1, 4, 4], requires_grad=true)
  let loss = sum(avg_pool2d(x, 2))
  loss.backward()
  // No overlap: every cell belongs to exactly one window, so each receives
  // 1/4 of one outgoing gradient.
  assert_eq(x.grad.unwrap(), [
    0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
    0.25, 0.25, 0.25,
  ])
}
