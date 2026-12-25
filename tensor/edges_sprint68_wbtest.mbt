///|
/// S68: the tensor package's last uncovered lines.
///
///   * `from_owned` and `from_buffer` are the two constructors that take the
///     caller's buffer directly; both refuse a length that does not match the
///     shape product (`ShapeMismatch`), and neither refusal had been walked.
///     The length is the only thing standing between the caller's array and a
///     kernel that reads `numel` slots out of it.
///   * `zero_grad_values` on a tensor that never got a gradient: the `None` arm
///     must leave the field alone (the doc comment says a parameter that never
///     got a gradient stays `None`) and not panic.
///   * `checksum_matches` on an infinite stored checksum: `[inf, -inf]` sums to
///     `NaN` (already covered), `[inf, inf]` sums to `inf` and was not. A
///     document claiming `"Infinity"` for a finite tensor must still be refused.

///|
test "from_owned and from_buffer refuse a buffer whose length mismatches the shape" {
  let owned = try {
    ignore(Tensor::from_owned([1.0, 2.0, 3.0], [2, 2]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    owned, "ShapeMismatch: data length 3 does not match shape [2, 2] (= 4)",
  )
  let buffer = try {
    ignore(Tensor::from_buffer([1.0, 2.0, 3.0], [2, 2]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(buffer, "ShapeMismatch: buffer length 3 != numel 4")
  // The right length goes through both doors.
  let a = Tensor::from_owned([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = Tensor::from_buffer([1.0, 2.0, 3.0, 4.0], [2, 2])
  assert_eq(a.numel(), 4)
  assert_eq(b.numel(), 4)
}

///|
test "zero_grad_values leaves a parameter that never got a gradient as None" {
  let bare = Tensor::from_data([1.0, 2.0], [2])
  assert_true(bare.grad is None)
  bare.zero_grad_values()
  assert_true(bare.grad is None)
  // A parameter with a gradient keeps the buffer and has it zeroed, not dropped.
  let used = Tensor::from_data([1.0, 2.0], [2])
  used.set_grad([0.5, -0.5])
  used.zero_grad_values()
  assert_true(used.grad is Some(g) && g[0] == 0.0 && g[1] == 0.0)
}

///|
test "an infinite checksum round trips and refuses a finite tensor" {
  let plus = Tensor::from_data([1.0 / 0.0, 1.0 / 0.0], [2])
  let y = deserialize(plus.serialize())
  assert_true(y.data[0] == 1.0 / 0.0)
  assert_true(y.data[1] == 1.0 / 0.0)
  let minus = Tensor::from_data([-1.0 / 0.0, -1.0 / 0.0], [2])
  let z = deserialize(minus.serialize())
  assert_true(z.data[0] == -1.0 / 0.0)
  // A document claiming `"Infinity"` for a tensor whose sum is 3 is refused.
  let payload = Tensor::from_data([1.0, 2.0], [2]).serialize()
  let tampered = payload.replace(
    old="\"checksum\":3",
    new="\"checksum\":\"Infinity\"",
  )
  assert_true(!tampered.contains("\"checksum\":3"))
  let caught = try {
    ignore(deserialize(tampered))
    false
  } catch {
    @core.IoError(m) => m == "checksum mismatch on load: tensor is corrupted"
    _ => false
  }
  assert_true(caught)
}
