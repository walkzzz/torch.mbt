///|
/// S68: two operators that fit, whose broadcast does not.
///
/// `broadcast_shape` combines the axes and returns the result without ever
/// multiplying them, so two tensors of 65536 elements each produced a declared
/// shape of 2^32 elements -- which the elementwise kernel then turned into an
/// allocation of the *wrapped* count. Neither operand is large, so nothing
/// upstream had a reason to refuse.
///
/// The refusal belongs in `broadcast_shape` and has to be the same sentence the
/// constructors give, because the resulting shape is the thing that cannot be
/// built. `ShapeMismatch` keeps its meaning: a pair that cannot broadcast at all
/// is a different mistake from a pair that broadcasts too widely.

///|
test "an elementwise op refuses a broadcast it cannot allocate" {
  let wide = try {
    ignore(add(@tensor.zeros([65536, 1]), @tensor.zeros([1, 65536])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    wide, "InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // Same pair through a different kernel: the guard is in the shape, not the op.
  let via_mul = try {
    ignore(mul(@tensor.zeros([65536, 1]), @tensor.zeros([1, 65536])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    via_mul, "InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
}

///|
test "a broadcast that fits still runs" {
  let y = add(@tensor.ones([65536, 1]), @tensor.ones([1, 2]))
  assert_eq(y.shape, [65536, 2])
  assert_eq(y.numel(), 131072)
  assert_eq(y.data[1], 2.0)
}
