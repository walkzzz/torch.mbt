///|
/// S23: `conv2d` with padding -- the partial windows at the border.
///
/// Without padding every window lies inside the input and the accumulation
/// loops never touch their boundary branches. With padding the first and last
/// windows hang off the edge: the kernel taps that fall outside contribute
/// nothing, and on the way back those same taps must *not* receive gradient.
/// Both directions are asserted here with hand-computed values, plus the one
/// refusal that changes meaning under padding -- "kernel larger than padded
/// input" is a different bound from the unpadded one.

///|
test "conv2d with padding computes the border windows by hand" {
  // One channel, 2x2 input, 2x2 all-ones kernel, one unit of zero padding:
  // a 4x4 padded plane with a 3x3 grid of windows.
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2])
  let w = @tensor.ones([1, 1, 2, 2])
  let y = conv2d(x, w, None, stride=1, padding=1)
  assert_eq(y.shape, [1, 1, 3, 3])
  assert_eq(y.data, [1.0, 3.0, 2.0, 4.0, 10.0, 6.0, 3.0, 7.0, 4.0])
  // The corner window sees exactly one real element, the centre sees four.
  assert_eq(y.data[0], 1.0)
  assert_eq(y.data[4], 10.0)
}

///|
test "padding routes gradient to real elements only" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [1, 1, 2, 2],
    requires_grad=true,
  )
  let w = @tensor.ones([1, 1, 2, 2], requires_grad=true)
  let y = conv2d(x, w, None, stride=1, padding=1)
  sum(y).backward()
  // Every real element lies under four of the nine windows.
  assert_eq(x.grad.unwrap(), [4.0, 4.0, 4.0, 4.0])
  // Each kernel tap accumulates the input elements it multiplied: 1+2+3+4.
  assert_eq(w.grad.unwrap(), [10.0, 10.0, 10.0, 10.0])
  // The two sides agree on the total: 4 taps x 10 == sum of the output.
  let mut total = 0.0
  for v in y.data {
    total = total + v
  }
  assert_eq(total, 40.0)
}

///|
test "stride two with padding keeps the windows disjoint" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2])
  let w = @tensor.ones([1, 1, 2, 2])
  // (2 + 2*1 - 2) / 2 + 1 = 2 on each axis.
  let y = conv2d(x, w, None, stride=2, padding=1)
  assert_eq(y.shape, [1, 1, 2, 2])
  // Each 2x2 window straddles one corner of the input, so with stride 2 the
  // four windows are disjoint and each keeps exactly one real element.
  assert_eq(y.data, [1.0, 2.0, 3.0, 4.0])
}

///|
test "the padded bound is the padded size, not the input size" {
  let x = @tensor.ones([1, 1, 2, 2])
  // A 5x5 kernel over a 2x2 input with one unit of padding needs 4x4.
  let wide = @tensor.ones([1, 1, 5, 5])
  let message = try {
    ignore(conv2d(x, wide, None, stride=1, padding=1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(message, "InvalidArgument: conv2d kernel larger than padded input")
  // The same kernel fits once the padding is large enough: (2 + 6 - 5) + 1 = 4.
  let fits = conv2d(x, wide, None, stride=1, padding=3)
  assert_eq(fits.shape, [1, 1, 4, 4])
  // Only the one window centred on the 2x2 input sees data.
  assert_eq(fits.data[5], 4.0)
}

///|
test "a bias is checked against the output channels and added per plane" {
  let x = @tensor.ones([1, 1, 2, 2])
  let w = @tensor.ones([3, 1, 1, 1])
  let y = conv2d(x, w, None, stride=1, padding=0)
  assert_eq(y.shape, [1, 3, 2, 2])
  // One value per output channel; two is a shape error naming the rule.
  let message = try {
    ignore(conv2d(y, @tensor.ones([3, 3, 1, 1]), Some(@tensor.ones([2]))))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "ShapeMismatch: conv2d bias must have one value per output channel",
  )
  // With a bias the planes become 1 + bias instead of 1.
  let biased = conv2d(
    y,
    @tensor.ones([3, 3, 1, 1]),
    Some(@tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])),
  )
  assert_eq(biased.shape, [1, 3, 2, 2])
  // A 1x1 kernel sums the three input channels (3.0), then the bias is added.
  assert_eq(biased.data, [
    4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0,
  ])
}
