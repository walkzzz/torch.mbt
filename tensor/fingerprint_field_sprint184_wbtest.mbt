///|
/// S184: the field that detects reordering could be switched off by a keystroke.
///
/// 0.1.336 added a position-weighted `fingerprint` because the sum `checksum` cannot
/// see a reorder. But the reader treated "field present, value not a number" as
/// "field absent" (`None => ()`), so rewriting `"fingerprint":5` as
/// `"fingerprint":"x"` and swapping the `data` pair loaded cleanly — the detection
/// gone, and nothing said so.
///
/// `fingerprint` has no legacy window to protect: it appeared in 0.1.336, and every
/// document written from that version on carries a number. So the reader is strict
/// when the field is present, and still lenient when it is missing (a 0.1.335
/// document has no such field and must keep loading).
fn s184_load(text : String) -> String {
  try {
    ignore(deserialize(text))
    "no error"
  } catch {
    @core.IoError(m) => "IoError: " + m
    _ => "other error"
  }
}

///|
/// The sum is unchanged by the swap, so only the fingerprint can catch it — that is
/// why the field exists at all.
fn s184_reordered() -> String raise @core.TorchError {
  let doc = Tensor::from_data([1.0, 2.0], [2]).to_json().stringify()
  doc.replace(old="\"data\":[1,2]", new="\"data\":[2,1]")
}

///|
test "a non-numeric fingerprint field is refused instead of skipped" {
  let swapped = s184_reordered()
  let as_string = swapped.replace(
    old="\"fingerprint\":5",
    new="\"fingerprint\":\"x\"",
  )
  assert_true(
    s184_load(as_string) ==
    "IoError: fingerprint is present but not a number: a document that carries one must state it numerically",
  )
  let as_null = swapped.replace(
    old="\"fingerprint\":5",
    new="\"fingerprint\":null",
  )
  assert_true(
    s184_load(as_null) ==
    "IoError: fingerprint is present but not a number: a document that carries one must state it numerically",
  )
}

///|
test "a matching fingerprint still loads and a missing one is still allowed" {
  let swapped = s184_reordered()
  // Missing field: a document from before 0.1.336, which must keep loading.
  let absent = swapped.replace(old=",\"fingerprint\":5", new="")
  assert_true(s184_load(absent) == "no error")
  // The intact document loads too, so the refusals above are about the field's
  // value and not about the reader rejecting everything.
  let doc = Tensor::from_data([1.0, 2.0], [2]).to_json().stringify()
  assert_true(s184_load(doc) == "no error")
}
