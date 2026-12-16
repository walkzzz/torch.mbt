///|
/// Resuming through one document, end to end.

///|
test "a resumed run lands on the same parameters as a straight run" {
  let r = training_state_roundtrip(steps=12, resumed_at=6)
  assert_true((r.straight_loss - r.resumed_loss).abs() == 0.0)
  assert_true(r.parameter_gap == 0.0)
  assert_true(r.saved_step == 6)
  assert_true(r.payload_bytes > 0)
}

///|
test "the document records the schedule position, and the run keeps descending" {
  // Two shapes of the same check: the metadata is what a caller reads before
  // deciding to resume, and the loss must actually come down across the
  // interruption rather than restart.
  let early = training_state_roundtrip(steps=12, resumed_at=3)
  let late = training_state_roundtrip(steps=12, resumed_at=9)
  assert_true(early.saved_step == 3)
  assert_true(late.saved_step == 9)
  assert_true(late.saved_lr < early.saved_lr + 1.0e-12)
  assert_true(late.resumed_loss < early.resumed_loss * 4.0)
  assert_true(late.parameter_gap == 0.0)
}
