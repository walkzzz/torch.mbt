///|
/// S68: the same wrap, seen from the constructor side.
///
/// `@core.numel` is what every tensor goes through, so the refusal added there
/// reaches `zeros` / `full` / `from_data` / `from_buffer` / `reshape` without a
/// second guard. What has to be pinned is that the *right* message comes out at
/// each of those doors, that a legal empty shape with a huge prefix still works,
/// and that the length check did not get replaced by the size check.

///|
test "a constructor refuses a shape it cannot index" {
  let zeros_big = try {
    ignore(zeros([65536, 65536]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    zeros_big, "InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // 2^32 + 65536 wraps to exactly 65536, which is the nasty case: a buffer that
  // passes every length check while the shape claims four billion elements.
  let wrapped = try {
    ignore(zeros([65536, 65537]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    wrapped, "InvalidArgument: shape [65536, 65537] needs 4295032832 elements, above the 2147483647 limit",
  )
}

///|
test "from_data refuses the shape before it looks at the buffer" {
  // The buffer length (65536) matches what the wrapped product would have been.
  let data = Array::make(65536, 0.0)
  let refused = try {
    ignore(Tensor::from_data(data, [65536, 65537]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    refused, "InvalidArgument: shape [65536, 65537] needs 4295032832 elements, above the 2147483647 limit",
  )
  // A genuine length mismatch still reports the length, not the limit.
  let short = try {
    ignore(Tensor::from_data([1.0, 2.0], [3]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    short, "ShapeMismatch: data length 2 does not match shape [3] (= 3)",
  )
}

///|
test "reshape cannot smuggle an unrepresentable shape in" {
  // Zero elements reshape into zero elements, so the local element-count check
  // passes and the refusal has to come from the buffer construction below it.
  let refused = try {
    ignore(zeros([0]).reshape([65536, 65536]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    refused, "InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
}

///|
test "an empty tensor with a huge prefix is still legal" {
  let placeholder = zeros([65536, 65536, 0])
  assert_eq(placeholder.shape, [65536, 65536, 0])
  assert_eq(placeholder.numel(), 0)
  assert_eq(placeholder.data.length(), 0)
  // And it stays usable as an empty tensor: sum over an empty set is the
  // additive identity, and the reshape target is reachable.
  assert_eq(placeholder.reshape([0]).shape, [0])
}
