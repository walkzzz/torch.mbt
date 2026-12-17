///|
/// The bundle reader is the only code between a file someone else produced and a
/// graph that runs, so each envelope check has to say which part of the document
/// is wrong. These cases are what a reader actually meets: a truncated file, a
/// document from another tool, a weights array whose entries lost a field.
fn io_text(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.IoError(m) => m
    _ => "wrong error type"
  }
}

///|
test "a document that is not json object is rejected at the envelope" {
  assert_true(
    io_text(() => ignore(model_from_json_string("{"))).has_prefix(
      "invalid model json:",
    ),
  )
  assert_eq(
    io_text(() => ignore(model_from_json_string("[]"))),
    "model document must be a json object",
  )
  assert_eq(
    io_text(() => ignore(model_from_json_string("{}"))),
    "model document has no format tag",
  )
  // A number where the tag belongs is not a tag.
  assert_eq(
    io_text(() => ignore(model_from_json_string("{\"format\":1}"))),
    "model document has no format tag",
  )
  assert_eq(
    io_text(() => {
      ignore(model_from_json_string("{\"format\":\"mtorch-model/0\"}"))
    }),
    "model format mtorch-model/0 is not mtorch-model/1",
  )
}

///|
test "a document without a graph or without weights says which is missing" {
  assert_eq(
    io_text(() => {
      ignore(model_from_json_string("{\"format\":\"mtorch-model/1\"}"))
    }),
    "model document has no graph",
  )
  // The graph has to parse before the weights are looked at, so a document with
  // a graph but no weights reaches the second check.
  let text = bundle_model().to_json_string()
  let stripped = text.replace(old=",\"weights\":[", new=",\"weights_x\":[")
  assert_true(stripped.contains("weights_x"))
  assert_eq(
    io_text(() => ignore(model_from_json_string(stripped))),
    "model document has no weights array",
  )
}

///|
test "a weights array whose entries lost a field is named at the entry" {
  let text = bundle_model().to_json_string()
  let no_entry_object = text.replace(
    old="\"weights\":[{",
    new="\"weights\":[1,{",
  )
  assert_eq(
    io_text(() => ignore(model_from_json_string(no_entry_object))),
    "model weight entry must be a json object",
  )
  let no_slot = text.replace(old="\"slot\":1,", new="\"slot_x\":1,")
  assert_eq(
    io_text(() => ignore(model_from_json_string(no_slot))),
    "model weight entry has no slot",
  )
  let no_tensor = text.replace(old=",\"tensor\":", new=",\"tensor_x\":")
  assert_eq(
    io_text(() => ignore(model_from_json_string(no_tensor))),
    "model weight entry has no tensor",
  )
}
