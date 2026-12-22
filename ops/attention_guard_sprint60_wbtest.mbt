///|
/// S60: the three shape refusals inside `scaled_dot_product_attention`.
///
/// The function peels the batch axis off and stitches it back with `concat`, so the
/// three dimensions it reads are checked one at a time and in order: the batch, the
/// feature width that the score matrix contracts over, and the row count of `value`.
/// Each is a different bug in a different place -- a wrong batch means the heads were
/// paired up with the wrong sample, a wrong width silently multiplies mismatched
/// features, and a wrong row count attaches the values to the wrong positions -- so
/// each gets its own message rather than one "shape mismatch".

///|
test "attention refuses a batch disagreement" {
  let q = @tensor.zeros([2, 2, 2])
  let k = @tensor.zeros([3, 2, 2])
  let v = @tensor.zeros([2, 2, 2])
  let msg = try {
    ignore(scaled_dot_product_attention(q, k, v))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "ShapeMismatch: attention batch sizes differ")
  // A disagreeing `value` batch is the same error, not a separate one: which of the
  // two lost a sample does not change what the caller has to fix.
  let v2 = @tensor.zeros([1, 2, 2])
  let msg2 = try {
    ignore(scaled_dot_product_attention(q, k, v2))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg2, "ShapeMismatch: attention batch sizes differ")
}

///|
test "attention refuses a feature width disagreement" {
  let q = @tensor.zeros([1, 2, 4])
  let k = @tensor.zeros([1, 2, 3])
  let v = @tensor.zeros([1, 2, 4])
  let msg = try {
    ignore(scaled_dot_product_attention(q, k, v))
    ""
  } catch {
    e => e.to_str()
  }
  // The message names all three widths: the score matrix contracts over this axis,
  // and either `key` or `value` can be the one that disagrees, so "4 vs 3" (which
  // only ever printed the query and key) could say "4 vs 4" when `value` was wrong.
  assert_eq(
    msg, "ShapeMismatch: attention feature widths differ: query 4, key 3, value 4",
  )
  let v2 = @tensor.zeros([1, 2, 5])
  // `value` is checked against the query width too, even though it never enters the
  // score matrix -- and the message has to say which operand it was.
  let msg2 = try {
    ignore(scaled_dot_product_attention(q, @tensor.zeros([1, 2, 4]), v2))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg2, "ShapeMismatch: attention feature widths differ: query 4, key 4, value 5",
  )
}

///|
test "attention refuses a value row count that does not match the keys" {
  let q = @tensor.zeros([1, 2, 2])
  let k = @tensor.zeros([1, 5, 2])
  let v = @tensor.zeros([1, 4, 2])
  let msg = try {
    ignore(scaled_dot_product_attention(q, k, v))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "ShapeMismatch: attention value rows 4 must match key rows 5")
  // One key position and one value row is the smallest legal case, and with a single
  // position softmax is 1, so the answer is `value` itself -- batch by batch.
  let one_q = @tensor.Tensor::from_data([1.0, 1.0], [2, 1, 1])
  let one_k = @tensor.Tensor::from_data([1.0, 1.0], [2, 1, 1])
  let one_v = @tensor.Tensor::from_data([3.0, 7.0], [2, 1, 1])
  let out = scaled_dot_product_attention(one_q, one_k, one_v)
  assert_eq(out.shape[0], 2)
  assert_eq(out.shape[1], 1)
  assert_eq(out.shape[2], 1)
  assert_eq(out.data[0], 3.0)
  assert_eq(out.data[1], 7.0)
}
