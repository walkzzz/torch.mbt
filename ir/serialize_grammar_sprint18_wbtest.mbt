///|
/// S18: the reader's grammar, one refusal per sentence.
///
/// `serialize_wbtest.mbt` proves the happy paths and checks that malformed
/// documents raise; this file pins *which* sentence each malformation produces.
/// The distinction matters because the reader is the boundary a saved model
/// crosses: a document that loads when it should not will run with the wrong
/// meaning, and a message that names the wrong field sends the reader to the
/// wrong line of their file.
///
/// Ordering is part of the contract: `format` is checked before `inputs`, the
/// node object before its `op`, `op` before `attrs`, and `shape`/`inputs` last.

///|
fn load_error(text : String) -> String {
  try {
    ignore(graph_from_json_string(text))
    ""
  } catch {
    e => e.to_str()
  }
}

///|
test "a document must be an object with a supported format tag" {
  assert_eq(load_error("[]"), "IoError: graph document must be a json object")
  assert_eq(
    load_error("{\"inputs\":[[2,3]],\"nodes\":[],\"outputs\":[]}"),
    "IoError: graph document has no format tag",
  )
  assert_eq(
    load_error(
      "{\"format\":\"mtorch-graph/9\",\"inputs\":[[2,3]],\"nodes\":[],\"outputs\":[]}",
    ),
    "IoError: graph format mtorch-graph/9 is not supported",
  )
}

///|
test "array fields are named when missing or of the wrong shape" {
  assert_eq(
    load_error(
      "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]],\"outputs\":[]}",
    ),
    "IoError: graph document has no array field nodes",
  )
  assert_eq(
    load_error(
      "{\"format\":\"mtorch-graph/2\",\"inputs\":[2,3],\"nodes\":[],\"outputs\":[]}",
    ),
    "IoError: graph inputs must be an array of shapes",
  )
  // An empty input list is a different failure from a missing one.
  assert_eq(
    load_error(
      "{\"format\":\"mtorch-graph/2\",\"inputs\":[],\"nodes\":[],\"outputs\":[]}",
    ),
    "IoError: graph document has no inputs",
  )
}

///|
test "a node must be an object with an operator name" {
  assert_eq(
    load_error(
      "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]],\"nodes\":[3],\"outputs\":[]}",
    ),
    "IoError: graph node must be a json object",
  )
  assert_eq(
    load_error(
      "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]],\"nodes\":[{\"inputs\":[0],\"shape\":[2,3]}],\"outputs\":[1]}",
    ),
    "IoError: graph node has no op name",
  )
}

///|
test "node fields are typed one by one, in reader order" {
  let head = "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]],\"nodes\":["
  let tail = "],\"outputs\":[1]}"
  // attrs before text before shape before inputs.
  assert_eq(
    load_error(
      head +
      "{\"op\":\"relu\",\"attrs\":7,\"shape\":[2,3],\"inputs\":[0]}" +
      tail,
    ),
    "IoError: node attrs must be an array",
  )
  assert_eq(
    load_error(
      head +
      "{\"op\":\"relu\",\"attrs\":[],\"text\":7,\"shape\":[2,3],\"inputs\":[0]}" +
      tail,
    ),
    "IoError: node text must be a string",
  )
  assert_eq(
    load_error(
      head + "{\"op\":\"relu\",\"shape\":\"2x3\",\"inputs\":[0]}" + tail,
    ),
    "IoError: node shape must be an array",
  )
  assert_eq(
    load_error(head + "{\"op\":\"relu\",\"inputs\":[0]}" + tail),
    "IoError: graph node has no shape",
  )
  assert_eq(
    load_error(head + "{\"op\":\"relu\",\"shape\":[2,3],\"inputs\":7}" + tail),
    "IoError: node inputs must be an array",
  )
  assert_eq(
    load_error(head + "{\"op\":\"relu\",\"shape\":[2,3]}" + tail),
    "IoError: graph node has no inputs",
  )
}

///|
test "numbers are checked for integrality where the field is an index" {
  let head = "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]],\"nodes\":["
  let tail = "],\"outputs\":[1]}"
  assert_eq(
    load_error(head + "{\"op\":\"relu\",\"shape\":[2.5],\"inputs\":[0]}" + tail),
    "IoError: node shape holds a non-integer",
  )
  assert_eq(
    load_error(
      head + "{\"op\":\"relu\",\"shape\":[2,3],\"inputs\":[0.5]}" + tail,
    ),
    "IoError: node inputs holds a non-integer",
  )
  // A float is acceptable in attrs, which are not indices.
  assert_true(
    load_error(
      head +
      "{\"op\":\"clamp\",\"attrs\":[\"x\"],\"shape\":[2,3],\"inputs\":[0]}" +
      tail,
    ) ==
    "IoError: node attrs holds a non-number",
  )
  assert_eq(
    load_error(
      "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]],\"nodes\":[],\"outputs\":[\"x\"]}",
    ),
    "IoError: graph outputs holds a non-number",
  )
}

///|
test "broken json is reported as such, not as a missing field" {
  let text = load_error("{")
  assert_true(text.has_prefix("IoError: invalid graph json:"))
  // The parse error is carried through, so the message is longer than the prefix.
  assert_true(text.length() > "IoError: invalid graph json:".length())
}
