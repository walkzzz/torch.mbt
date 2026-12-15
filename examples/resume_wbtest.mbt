///|
/// The resume demo exists to make one claim checkable: serializing parameters
/// and optimizer state and rebuilding the objects loses nothing. If Adam's
/// moments or step count did not survive, the two runs would drift apart on the
/// very first step after the restart and the gap would be large.
test "an interrupted adam run lands on the uninterrupted result" {
  let report = resume_training(steps=12, resumed_at=6)
  assert_eq(report.steps(), 12)
  assert_eq(report.resumed_at(), 6)
  assert_eq(report.parameter_gap(), 0.0)
  assert_eq(report.straight_loss(), report.resumed_loss())
  // A run that resumed but restarted its moments would still be training, so
  // the loss assertion alone is not enough; the gap is the real evidence.
  assert_true(report.straight_loss() > 0.0)
}

///|
test "resuming at the first and last step both stay exact" {
  let early = resume_training(steps=6, resumed_at=0)
  assert_eq(early.parameter_gap(), 0.0)
  let late = resume_training(steps=6, resumed_at=5)
  assert_eq(late.parameter_gap(), 0.0)
}
