///|
/// S64: a tensor whose entries are not finite must survive `serialize`/`deserialize`.
///
/// `stringify` already writes NaN/±inf as the strings `"NaN"`, `"Infinity"` and
/// `"-Infinity"` — JSON numbers cannot carry them — so the writer has always been
/// able to emit a diverged tensor. Only the reader refused it back, and it refused
/// with "data entries must be numbers", a message about the *shape* of the document
/// rather than about the values. A run that diverged could therefore not save its
/// weights at all, which is the one moment the weights are worth keeping.
///
/// The same asymmetry hid a second hole: because the reader could not read a
/// string checksum either, a diverged tensor's checksum was silently *recomputed*
/// instead of compared, so its integrity was never checked on load.

///|
fn nonfinite_tensor() -> Tensor raise @core.TorchError {
  Tensor::from_data([0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0, 2.5], [4])
}

///|
test "a diverged tensor round trips through serialize" {
  let x = nonfinite_tensor()
  let y = deserialize(x.serialize())
  assert_eq(y.describe(), x.describe())
  assert_true(y.data[0] != y.data[0])
  assert_true(y.data[1] == 1.0 / 0.0)
  assert_true(y.data[2] == -1.0 / 0.0)
  assert_true(y.data[3] == 2.5)
}

///|
test "every dtype keeps its non-finite entries" {
  for dtype in [@core.F16, @core.F32, @core.BF16] {
    let x = Tensor::from_data([1.0 / 0.0, -1.0 / 0.0], [2], dtype~)
    let y = deserialize(x.serialize())
    assert_eq(y.dtype.to_str(), dtype.to_str())
    assert_true(y.data[0] == 1.0 / 0.0)
    assert_true(y.data[1] == -1.0 / 0.0)
  }
}

///|
test "a NaN checksum may not stand for a finite tensor" {
  let payload = Tensor::from_data([1.0, 2.0], [2]).serialize()
  let tampered = payload.replace(
    old="\"checksum\":3",
    new="\"checksum\":\"NaN\"",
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

///|
test "a finite checksum may not stand for a NaN tensor" {
  let payload = Tensor::from_data([0.0 / 0.0], [1]).serialize()
  let tampered = payload.replace(
    old="\"checksum\":\"NaN\"",
    new="\"checksum\":1",
  )
  assert_true(!tampered.contains("\"checksum\":\"NaN\""))
  let caught = try {
    ignore(deserialize(tampered))
    false
  } catch {
    @core.IoError(m) => m == "checksum mismatch on load: tensor is corrupted"
    _ => false
  }
  assert_true(caught)
}

///|
test "an unknown string is still not a number" {
  let payload = "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[1],\"data\":[\"inf\"],\"checksum\":0}"
  let message = try {
    ignore(deserialize(payload))
    "no error"
  } catch {
    @core.IoError(m) => m
    _ => "other error"
  }
  assert_eq(message, "data entries must be numbers")
}
