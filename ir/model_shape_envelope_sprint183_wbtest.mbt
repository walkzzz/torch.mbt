///|
/// S183: a model bundle carries its graph document verbatim, so the `inputs` array
/// inside it belongs to the graph reader, not to a second reader in `model.mbt`.
///
/// Until this version `model_from_json_string` parsed `graph.inputs` again with its
/// own four sentences (`model graph input shape is not numeric`, `... is not an
/// array`, `model graph has no inputs`, `model graph must be a json object`). None of
/// them could ever be printed: `graph_from_json` runs first (model.mbt:170) and
/// rejects the same documents under a different vocabulary. These four cases pin the
/// surviving vocabulary, so the deleted copy cannot come back unnoticed.
fn s183_refusal(text : String) -> String {
  try {
    ignore(model_from_json_string(text))
    "no error"
  } catch {
    @core.IoError(m) => m
    _ => "wrong error type"
  }
}

///|
fn s183_bundle() -> String raise @core.TorchError {
  bundle_model().to_json_string()
}

///|
test "a fractional input dimension is rejected by the graph reader" {
  let base = s183_bundle()
  let old = "\"inputs\":[[2,4]"
  assert_true(base.contains(old))
  assert_eq(
    s183_refusal(base.replace(old~, new="\"inputs\":[[2.5,4]")),
    "graph input shape holds a non-integer",
  )
}

///|
test "a non-numeric input dimension names the graph sentence" {
  let base = s183_bundle()
  let old = "\"inputs\":[[2,4]"
  assert_eq(
    s183_refusal(base.replace(old~, new="\"inputs\":[[\"a\",4]")),
    "graph input shape holds a non-number",
  )
}

///|
test "an input row that is not an array is refused once" {
  let base = s183_bundle()
  let old = "\"inputs\":[[2,4]"
  assert_eq(
    s183_refusal(base.replace(old~, new="\"inputs\":[7,[4,3]")),
    "graph inputs must be an array of shapes",
  )
}

///|
test "a graph without an inputs field is refused once" {
  let base = s183_bundle()
  let old = "\"inputs\":[[2,4]"
  assert_eq(
    s183_refusal(base.replace(old~, new="\"us\":[[2,4]")),
    "graph document has no array field inputs",
  )
  // The bundle still loads once the field is intact — the four refusals above are
  // about the document, not about the reader having gone blind.
  assert_true(s183_refusal(base) == "no error")
}
