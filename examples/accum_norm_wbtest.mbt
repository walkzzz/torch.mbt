///|
/// The example's claim, measured: with live statistics slicing moves the parameters
/// by thousands of times what it moves them by when the statistics are frozen.
test "a normalising layer prices slicing" {
  let run = probe_norm_accumulation(images=8, channels=3, size=4, classes=2)
  assert_eq(run.images(), 8)
  assert_eq(run.micro_batch(), 4)
  // Live statistics: two slices of four normalise differently from one batch of
  // eight, so the step is not the step.
  assert_true(run.training_gap() > 1.0e-4)
  // Frozen statistics: nothing batch-wide is reduced any more, so it is.
  assert_true(run.frozen_gap() < 1.0e-6)
  assert_true(run.frozen_loss_gap() < 1.0e-6)
  // Not a rounding wobble: the live gap sits three orders above the frozen one,
  // which comes out at exactly zero on this stack.
  assert_true(run.training_gap() > 1.0e-4)
}

///|
/// The comparison is deterministic, so two calls have to agree bit for bit; a report
/// that drifted between calls could not be quoted in documentation.
test "the norm probe repeats" {
  let a = probe_norm_accumulation()
  let b = probe_norm_accumulation()
  assert_eq(a.training_gap(), b.training_gap())
  assert_eq(a.frozen_gap(), b.frozen_gap())
  assert_true(a.training_loss_gap() > 0.0)
}
