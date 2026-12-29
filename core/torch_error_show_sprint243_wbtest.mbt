///|
/// A caught `TorchError` used to lose its payload the moment it was formatted
/// through the generic `Error` path: `e.to_string()` answered
/// `walkzzz/torch/core.TorchError.InvalidArgument` and nothing else, so every log
/// line, CI annotation and `check_gaps.py` style scan saw the variant name only.
/// The sentences in `docs/errors.md` were written to be read exactly there.
///
/// These cases pin the two ways out: the generic catch (where the loss actually
/// happened) and `Show::to_string` on the value itself. `To_str` stays the single
/// owner of the wording, so all three must agree.

///|
test "generic catch keeps the sentence and the reason" {
  let message = try {
    raise TorchError::InvalidArgument("matmul expects rank-2 tensors")
    ""
  } catch {
    e => e.to_string()
  }
  assert_eq(message, "InvalidArgument: matmul expects rank-2 tensors")
}

///|
test "every variant prints its own prefix, not just the name" {
  let cases : Array[(TorchError, String)] = [
    (ShapeMismatch("a"), "ShapeMismatch: a"),
    (DTypeMismatch("b"), "DTypeMismatch: b"),
    (IndexOutOfBounds("c"), "IndexOutOfBounds: c"),
    (InvalidArgument("d"), "InvalidArgument: d"),
    (BackendUnsupported("e"), "BackendUnsupported: e"),
    (IoError("f"), "IoError: f"),
  ]
  for c in cases {
    assert_eq(c.0.to_string(), c.1)
    // `to_str` stays the single owner of the wording; `Show` only forwards.
    assert_eq(c.0.to_str(), c.1)
  }
}

///|
test "Show and to_str agree on an empty reason" {
  // An empty payload must not fall back to the variant name.
  assert_eq(InvalidArgument("").to_string(), "InvalidArgument: ")
}
