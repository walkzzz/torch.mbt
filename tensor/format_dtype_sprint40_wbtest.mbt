///|
/// S40: the dtype and device vocabulary of the serialized tensor, and the
/// checksum that guards the payload.
///
/// A serialized tensor carries its dtype and device as strings, and the reader
/// turns them back through two `match` tables. Both tables are the sort of code
/// that is written once and then silently falls behind the enum: adding `bf16`
/// to `DType` without adding the arm here does not break any existing test --
/// it just makes `deserialize` reject files that `serialize` happily produced.
/// So the test walks the whole set: for each dtype, round-trip and compare the
/// name and the values.
///
/// The checksum is the other half. It is a sum, so it cannot detect a
/// permutation, but it does catch the failure that matters in practice -- a
/// truncated or hand-edited payload -- and it must trip on exactly that.

///|
test "every dtype survives a serialize / deserialize round trip" {
  // Values small enough to be exact in f16 / bf16, so the comparison is about
  // the vocabulary rather than about rounding.
  let cases = [
    (@core.F32, "f32"),
    (@core.F16, "f16"),
    (@core.BF16, "bf16"),
    (@core.I32, "i32"),
    (@core.I64, "i64"),
    (@core.BOOL, "bool"),
  ]
  for entry in cases {
    let (dtype, name) = entry
    let original = Tensor::from_data([1.0, 0.0, 2.0], [3], dtype~)
    let text = original.serialize()
    let restored = deserialize(text)
    assert_eq(restored.dtype.to_str(), name)
    for i in 0..<3 {
      assert_eq(restored.data[i], original.data[i])
    }
    // The reader's name table and the writer's must agree in both directions.
    assert_eq(restored.dtype.to_str(), original.dtype.to_str())
  }
}

///|
test "the wasm device is part of the format, not just of the runtime" {
  let original = Tensor::from_data([4.0, 5.0], [2]).to(@core.Device::WASM)
  let restored = deserialize(original.serialize())
  assert_eq(restored.device.to_str(), "wasm")
  assert_eq(restored.data[0], 4.0)
  assert_eq(restored.data[1], 5.0)
  // Moving back is symmetric: the name survives a second hop.
  let back = deserialize(restored.to(@core.Device::CPU).serialize())
  assert_eq(back.device.to_str(), "cpu")
}

///|
test "an unknown dtype or device is named in the error" {
  // Hand-written rather than produced by the writer: this is the case where the
  // file was made by a newer (or a broken) writer.
  let unknown_dtype = try {
    ignore(
      deserialize(
        "{\"dtype\":\"f8\",\"device\":\"cpu\",\"shape\":[1],\"data\":[1],\"checksum\":1}",
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(unknown_dtype, "InvalidArgument: unknown dtype 'f8'")
  let unknown_device = try {
    ignore(
      deserialize(
        "{\"dtype\":\"f32\",\"device\":\"tpu\",\"shape\":[1],\"data\":[1],\"checksum\":1}",
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(unknown_device, "InvalidArgument: unknown device 'tpu'")
}

///|
test "the checksum catches an edited payload and rejects a missing field" {
  let original = Tensor::from_data([1.0, 2.0, 3.0], [3])
  let text = original.serialize()
  // Same shape, different numbers: the recorded checksum no longer matches.
  let tampered = text.replace(old="\"data\":[1,2,3]", new="\"data\":[1,2,4]")
  assert_true(tampered != text)
  let message = try {
    ignore(deserialize(tampered))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(message, "IoError: checksum mismatch on load: tensor is corrupted")
  // The field itself is required: a file that never recorded one is rejected
  // rather than silently trusted.
  let missing = try {
    ignore(
      deserialize(
        "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[2],\"data\":[1,2]}",
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(missing, "IoError: missing field 'checksum' in serialized tensor")
  // A present but non-numeric field falls back to recomputing the sum: the guard
  // is about detecting edits, not about the field's type.
  let restored = deserialize(
    "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[2],\"data\":[1,2],\"checksum\":\"n/a\"}",
  )
  assert_eq(restored.data[1], 2.0)
}
