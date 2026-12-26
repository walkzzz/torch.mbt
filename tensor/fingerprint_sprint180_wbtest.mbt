///|
/// S180: the `checksum` is a sum, so it is blind to everything that keeps the
/// total. Reordering `[1, 2]` into `[2, 1]` leaves it at 3; so does replacing the
/// pair with `[0, 3]`. Both loaded, each as a tensor whose own document
/// disagrees with it — the third member of the family that `shape` (0.1.334) and
/// `dtype` (0.1.335) opened, all three hidden behind the same property.
///
/// `serialize` now writes a position-weighted sum next to the checksum. It is an
/// extra field rather than a new checksum, so documents from earlier releases
/// keep loading; when it is present it must match.
fn s180_doc() -> String raise @core.TorchError {
  Tensor::from_data([1.0, 2.0], [2]).to_json().stringify()
}

///|
test "a reordered payload is refused" {
  let swapped = s180_doc().replace(old="\"data\":[1,2]", new="\"data\":[2,1]")
  // The checksum still adds up — that is the whole point of the new field.
  assert_true(swapped.contains("\"checksum\":3"))
  let r = try {
    ignore(deserialize(swapped))
    "no error"
  } catch {
    @core.IoError(m) => "IoError: " + m
    _ => "other error"
  }
  assert_true(
    r == "IoError: fingerprint mismatch on load: data is reordered or corrupted",
  )
}

///|
test "different numbers with the same sum are refused" {
  let zeroed = s180_doc().replace(old="\"data\":[1,2]", new="\"data\":[0,3]")
  let r = try {
    ignore(deserialize(zeroed))
    "no error"
  } catch {
    @core.IoError(m) => "IoError: " + m
    _ => "other error"
  }
  assert_true(
    r == "IoError: fingerprint mismatch on load: data is reordered or corrupted",
  )
}

///|
test "a document this build wrote round trips" {
  let t = Tensor::from_data([1.5, -2.0, 0.25], [3])
  let text = t.serialize()
  assert_true(text.contains("\"fingerprint\""))
  let back = deserialize(text)
  assert_true(back.data[0] == 1.5)
  assert_true(back.data[1] == -2.0)
  assert_true(back.data[2] == 0.25)
}

///|
/// The field is optional on purpose: a document written before it existed has no
/// fingerprint, and must still load with only the checksum checked.
test "a document without a fingerprint still loads" {
  let old = "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[2],\"data\":[1,2],\"checksum\":3}"
  let t = deserialize(old)
  assert_true(t.data[0] == 1.0)
  assert_true(t.data[1] == 2.0)
}
