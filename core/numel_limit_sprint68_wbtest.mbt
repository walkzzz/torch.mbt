///|
/// S68: a shape whose element count does not fit in `Int32` is not a shape this
/// library can hold.
///
/// `numel` used to multiply the axes in `Int32` and hand back whatever wrapped
/// out: `[65536, 65536]` is 2^32, which wrapped to **0**. Every caller then built
/// a buffer of the wrong size under a shape that claimed four billion elements,
/// and nothing noticed -- `from_data` compares the buffer against the same
/// wrapped number, so the two wrongs cancelled. The refusal has to be here, in
/// the one place every construction path goes through.
///
/// The limit is the index space, not the machine's memory: `data` is addressed by
/// `Int32`, so a tensor above `2^31 - 1` elements has no valid index. Refusing it
/// with a message that names the shape and the product is a better answer than a
/// wrapped count, and it costs one compare per axis.

///|
test "numel refuses a product that does not fit" {
  let wrapped = try {
    ignore(numel([65536, 65536]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    wrapped, "InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // Just past the limit: 46341^2 = 2_147_488_281.
  let edge = try {
    ignore(numel([46341, 46341]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    edge, "InvalidArgument: shape [46341, 46341] needs 2147488281 elements, above the 2147483647 limit",
  )
}

///|
test "numel still answers for shapes that fit" {
  // 46340^2 = 2_147_395_600, the largest square under the limit. No buffer is
  // built here -- the number is the whole question.
  assert_eq(numel([46340, 46340]), 2147395600)
  assert_eq(numel([1024, 1024]), 1048576)
  assert_eq(numel([]), 1)
  assert_eq(numel([2, 3, 4]), 24)
}

///|
test "a zero axis wins over an unfittable product" {
  // The product is 0 whatever the other axes are, and an empty tensor of that
  // shape is legal: refusing it would break `[N, C, 0]` style placeholders.
  assert_eq(numel([65536, 65536, 0]), 0)
  assert_eq(numel([0, 65536, 65536]), 0)
}

///|
test "a negative axis is still the first thing refused" {
  let negative = try {
    ignore(numel([2, -1]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(negative, "InvalidArgument: negative dimension in shape")
}

///|
test "broadcasting two small tensors cannot declare an unrepresentable shape" {
  // 65536 elements each, but the broadcast result is 2^32 rows-by-columns: the
  // same wrap as above, reached without either operand being large.
  let wide = try {
    ignore(broadcast_shape([65536, 1], [1, 65536]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    wide, "InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // A legal broadcast is untouched.
  assert_eq(broadcast_shape([65536, 1], [1, 2]), [65536, 2])
  assert_eq(broadcast_shape([0, 3], [1, 3]), [0, 3])
}

///|
test "an incompatible pair is still a shape mismatch, not a size refusal" {
  let mismatch = try {
    ignore(broadcast_shape([2, 3], [2, 4]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    mismatch, "ShapeMismatch: cannot broadcast shapes [2, 3] and [2, 4]",
  )
}
