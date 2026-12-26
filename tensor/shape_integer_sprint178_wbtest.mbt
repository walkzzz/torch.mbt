///|
/// S178: a tensor document's `shape` was the one `to_int()` on the document path
/// that did not ask whether the value was an integer.
///
/// `"shape": [2.5]` with two data elements loaded as shape `[2]` — the truncated
/// dimension matched `data.length()` exactly, so nothing downstream had a reason
/// to complain, and `checksum` is taken over `data` alone so it cannot see it
/// either. The value is then rewritten as `[2]` on the next save: the only trace
/// of what the document said is gone.
///
/// This is the same family as S177 (0.1.333), which fixed the counter readers;
/// the tensor format is the floor under all of them — model weights, checkpoints,
/// optimizer state and training state are every one of them a tensor document.
fn s178_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.IoError(m) => "IoError: " + m
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.ShapeMismatch(m) => "ShapeMismatch: " + m
    _ => "other error"
  }
}

///|
test "a fractional shape entry is refused, an integral one still loads" {
  let text = Tensor::from_data([1.0, 2.0], [2]).to_json().stringify()
  // The document states a shape it does not have, and the truncation would make
  // it consistent with `data` — this is the case that used to load.
  let bad = text.replace(old="\"shape\":[2]", new="\"shape\":[2.5]")
  let r = s178_err(() => ignore(deserialize(bad)))
  assert_true(r == "IoError: shape entries must be integers, got 2.5")
  // The same document with the integer it meant still loads, so the refusal is
  // about the fraction and not about the field.
  let back = deserialize(text)
  assert_true(back.shape[0] == 2)
  assert_true(back.data.length() == 2)
}

///|
test "a fractional entry in a multi-axis shape is refused too" {
  let text = Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
    .to_json()
    .stringify()
  let bad = text.replace(old="\"shape\":[2,2]", new="\"shape\":[1.5,2]")
  let r = s178_err(() => ignore(deserialize(bad)))
  assert_true(r == "IoError: shape entries must be integers, got 1.5")
}

///|
/// The sign stays with `numel`: an integral negative dimension must still be
/// refused by the sentence it always used, not by the new integrality one.
test "an integral negative dimension keeps the sentence it had" {
  let text = Tensor::from_data([1.0, 2.0], [2]).to_json().stringify()
  let bad = text.replace(old="\"shape\":[2]", new="\"shape\":[-2]")
  let r = s178_err(() => ignore(deserialize(bad)))
  assert_true(r == "InvalidArgument: negative dimension in shape")
}
