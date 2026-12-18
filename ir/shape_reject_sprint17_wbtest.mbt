///|
/// S17: every rejection `OpKind::infer_shape` performs, one row per sentence.
///
/// Shape inference is the earliest place a malformed graph can be caught, and it
/// is also the place where a wrong answer is cheapest to mistake for a right one:
/// a permissive inference lets the kernel copy the wrong number of elements. So
/// each rejection is asserted as a sentence, not as "raises something".
///
/// `msg_of` returns `e.to_str()`, prefix included, because the prefix itself is
/// part of what a caller sees.

///|
fn msg_of(
  op : OpKind,
  inputs : Array[Array[Int32]],
  attrs : Array[Double],
) -> String {
  try {
    ignore(op.infer_shape(inputs, attrs))
    ""
  } catch {
    e => e.to_str()
  }
}

///|
test "arity is checked before anything else" {
  assert_eq(
    msg_of(Add, [[2, 3]], []),
    "InvalidArgument: op add expects 2 inputs, got 1",
  )
  assert_eq(
    msg_of(MatMul, [[2, 3]], []),
    "InvalidArgument: op matmul expects 2 inputs, got 1",
  )
}

///|
test "matmul rejects rank and contraction mismatches with both numbers" {
  assert_eq(
    msg_of(MatMul, [[2, 3], [4]], []),
    "InvalidArgument: matmul expects two rank-2 inputs",
  )
  assert_eq(
    msg_of(MatMul, [[2, 3], [4, 2]], []),
    "ShapeMismatch: matmul contraction 3 != 4",
  )
  // linear owns its own sentence because its weight order is [in, out].
  // Two separate linear rejections: the weight must be rank 2, and its rows
  // must equal the input's last dimension.
  assert_eq(
    msg_of(Linear, [[2], [3, 4, 5], [4]], []),
    "InvalidArgument: linear expects [..., in] and [in, out]",
  )
  assert_eq(
    msg_of(Linear, [[2], [3, 4], [4]], []),
    "ShapeMismatch: linear input feature 2 != weight rows 3",
  )
}

///|
test "reshape rejects negative targets and element-count changes" {
  assert_eq(
    msg_of(Reshape, [[6]], [-2.0]),
    "InvalidArgument: reshape target must be non-negative",
  )
  // [6] -> [2, 2] would silently drop two elements if the kernel were reached.
  assert_eq(
    msg_of(Reshape, [[6]], [2.0, 2.0]),
    "ShapeMismatch: reshape target [2, 2] has 4 elements, input has 6",
  )
}

///|
test "conv2d separates layout, channel, stride and window" {
  // Conv2d takes three inputs (bias third), so every case supplies it.
  assert_eq(
    msg_of(Conv2d, [[1, 4, 4], [1, 1, 3, 3], [1]], []),
    "InvalidArgument: conv2d expects NCHW input and OIHW weight",
  )
  assert_eq(
    msg_of(Conv2d, [[1, 2, 4, 4], [1, 1, 3, 3], [1]], []),
    "ShapeMismatch: conv2d channel mismatch: input 2, weight 1",
  )
  assert_eq(
    msg_of(Conv2d, [[1, 1, 4, 4], [1, 1, 3, 3], [1]], [0.0, 0.0]),
    "InvalidArgument: conv2d stride must be at least 1",
  )
  assert_eq(
    msg_of(Conv2d, [[1, 1, 2, 2], [1, 1, 3, 3], [1]], [1.0, 0.0]),
    "ShapeMismatch: conv2d window larger than padded input",
  )
}

///|
test "pooling rejects layouts and windows larger than the input" {
  assert_eq(
    msg_of(MaxPool2d, [[1, 3, 3]], []),
    "InvalidArgument: max_pool2d expects an NCHW input",
  )
  assert_eq(
    msg_of(MaxPool2d, [[1, 1, 3, 3]], [5.0, 2.0]),
    "ShapeMismatch: max_pool2d window larger than input",
  )
  assert_eq(
    msg_of(AvgPool2d, [[1, 3, 3]], []),
    "InvalidArgument: avg_pool2d expects an NCHW input",
  )
  // avg_pool2d rejects up front (k > side), max_pool2d through the output size.
  assert_eq(
    msg_of(AvgPool2d, [[1, 1, 3, 3]], [4.0, 4.0]),
    "ShapeMismatch: avg_pool2d window larger than input",
  )
}

///|
test "permute, pad and topk reject their own parameter errors" {
  assert_eq(
    msg_of(Permute, [[2, 3]], [0.0, 0.0]),
    "InvalidArgument: permute dims must be unique",
  )
  // Pad needs an even count of amounts plus one trailing fill value.
  assert_eq(
    msg_of(Pad, [[2, 3]], [-1.0, 0.0, 0.0]),
    "InvalidArgument: pad amounts must be non-negative",
  )
  assert_eq(
    msg_of(TopK, [[2, 3]], [5.0]),
    "InvalidArgument: topk k=5 outside [1, 3]",
  )
}

///|
test "attention checks batch, feature width and value rows in that order" {
  assert_eq(
    msg_of(Sdpa, [[2, 4, 8], [3, 4, 8], [2, 4, 8]], []),
    "ShapeMismatch: attention batch sizes differ",
  )
  assert_eq(
    msg_of(Sdpa, [[2, 4, 8], [2, 4, 6], [2, 4, 8]], []),
    "ShapeMismatch: attention feature widths differ: 8 vs 6",
  )
  assert_eq(
    msg_of(Sdpa, [[2, 4, 8], [2, 4, 8], [2, 5, 8]], []),
    "ShapeMismatch: attention value rows 5 must match key rows 4",
  )
}
