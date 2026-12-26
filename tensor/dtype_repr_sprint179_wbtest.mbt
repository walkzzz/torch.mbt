///|
/// S179: a tensor document that contradicts its own `dtype`.
///
/// `checksum` is a sum, so truncation usually leaves it unchanged — `[1.5, -1.5]`
/// in an `i32` tensor sums to 0 both before and after, and whoever writes the
/// tampered file writes the sum they expect. Measured 2026-12-26, all of these
/// loaded, each as a tensor whose own document disagrees with it:
///
/// ```
/// i32  [2.5]        -> data 2
/// i64  [7.25]       -> data 7
/// bool [2]          -> data 1
/// i32  [1.5, -1.5]  -> data [1, -1], checksum 0 matches both ways
/// ```
///
/// This is S178's defect one layer in: there the shape did not match the data,
/// here the dtype does not match the data. Both hid behind the same property of
/// the checksum, which is why the checksum could not be the judge either time.
fn s179_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.IoError(m) => "IoError: " + m
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    _ => "other error"
  }
}

///|
test "a value its dtype cannot hold is refused" {
  let cases = [
    ("i32", "[2.5]", 2, "data entry 2.5 is not representable as i32"),
    ("i64", "[7.25]", 7, "data entry 7.25 is not representable as i64"),
    ("bool", "[2]", 1, "data entry 2 is not representable as bool"),
  ]
  for item in cases {
    let (dtype, data, checksum, message) = item
    let text = "{\"dtype\":\"" +
      dtype +
      "\",\"device\":\"cpu\",\"shape\":[1],\"data\":" +
      data +
      ",\"checksum\":" +
      checksum.to_string() +
      "}"
    assert_true(
      s179_err(() => ignore(deserialize(text))) == "IoError: " + message,
    )
  }
}

///|
/// The sum is what makes the corruption invisible, so this pins the one case
/// where it is invisible by construction: the truncation preserves it.
test "a truncation that keeps the sum is still refused" {
  let text = "{\"dtype\":\"i32\",\"device\":\"cpu\",\"shape\":[2],\"data\":[1.5,-1.5],\"checksum\":0}"
  let r = s179_err(() => ignore(deserialize(text)))
  assert_true(r == "IoError: data entry 1.5 is not representable as i32")
}

///|
test "what the dtype does hold still round trips" {
  let t = Tensor::from_data([3.0, -4.0], [2], dtype=@core.DType::I32)
  let back = deserialize(t.serialize())
  assert_true(back.data[0] == 3.0)
  assert_true(back.data[1] == -4.0)
  let b = Tensor::from_data([0.0, 1.0], [2], dtype=@core.DType::BOOL)
  let bback = deserialize(b.serialize())
  assert_true(bback.data[0] == 0.0)
  assert_true(bback.data[1] == 1.0)
}

///|
/// Float dtypes are deliberately not judged: a hand-written `f32` document with
/// `0.1` has always been accepted and rounded to the nearest `f32`.
test "a hand-written float document is still rounded, not refused" {
  let text = "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[1],\"data\":[0.1],\"checksum\":0.1}"
  let t = deserialize(text)
  assert_true(t.data[0] > 0.09)
  assert_true(t.data[0] < 0.11)
}
