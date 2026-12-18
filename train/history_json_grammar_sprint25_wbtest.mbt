///|
/// S25: the history document's grammar, one sentence per malformation.
///
/// `history_json_wbtest.mbt` proves the round trip and checks that tampering
/// raises `IoError`; what it does not pin is *which* sentence each kind of
/// tampering produces. That matters because the reader is the only thing
/// standing between a truncated or hand-edited curve and `best_epoch`
/// pointing at a row that is not that epoch.

///|
fn history_error(payload : String) -> String {
  try {
    ignore(History::from_json_string(payload))
    ""
  } catch {
    e => e.to_str()
  }
}

///|
test "the document must be an object with this module's tag and a rows array" {
  assert_eq(history_error("[]"), "IoError: history must be a json object")
  assert_eq(
    history_error("{\"rows\":[]}"),
    "IoError: history has no format tag",
  )
  assert_eq(
    history_error("{\"format\":\"mtorch-history/2\",\"rows\":[]}"),
    "IoError: history format mtorch-history/2 is not mtorch-history/1",
  )
  assert_eq(
    history_error("{\"format\":\"mtorch-history/1\"}"),
    "IoError: history has no rows array",
  )
}

///|
test "each row must be an object whose epoch is its position" {
  assert_eq(
    history_error("{\"format\":\"mtorch-history/1\",\"rows\":[3]}"),
    "IoError: history row 0 is not an object",
  )
  // A row without an epoch cannot be placed on the curve.
  assert_eq(
    history_error("{\"format\":\"mtorch-history/1\",\"rows\":[{\"loss\":1.0}]}"),
    "IoError: history row 0 has no numeric field epoch",
  )
  // A row that claims epoch 1 at position 0 came from another writer.
  assert_eq(
    history_error(
      "{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":1,\"loss\":1.0}]}",
    ),
    "IoError: history row 0 claims epoch 1, expected 0",
  )
}

///|
test "loss and metric are checked separately, after the epoch" {
  assert_eq(
    history_error("{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":0}]}"),
    "IoError: history row 0 has no numeric field loss",
  )
  // A metric that is present but not a number is a different failure from a
  // metric that is absent -- absent is the "no metric this epoch" case.
  assert_eq(
    history_error(
      "{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":0,\"loss\":1.0,\"metric\":\"high\"}]}",
    ),
    "IoError: history row 0 has a non-numeric metric",
  )
}

///|
test "broken json is reported with the parser's own text" {
  let text = history_error("{")
  assert_true(text.has_prefix("IoError: invalid history json:"))
  assert_true(text.length() > "IoError: invalid history json:".length())
}

///|
test "the writer emits the tag, the rows and metric only when present" {
  let history = History::new()
  ignore(history.append(loss=2.0, metric=0.5))
  ignore(history.append(loss=1.0))
  let payload = history.to_json_string()
  assert_true(payload.contains("\"format\":\"mtorch-history/1\""))
  assert_true(payload.contains("\"epoch\":0"))
  assert_true(payload.contains("\"epoch\":1"))
  assert_true(payload.contains("\"metric\":0.5"))
  // One metric among two rows: exactly one occurrence in the document.
  assert_eq(payload.split("\"metric\"").count(), 2)
}
