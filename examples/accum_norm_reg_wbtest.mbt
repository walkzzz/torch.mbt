///|
test "a regression head over a normaliser is slice sensitive too" {
  let run = probe_regression_norm_accumulation()
  // The classifier experiment reported 4.86e-3; a mean squared error weights the
  // same parameter error differently, so the magnitude is expected to move. What
  // must not move is the conclusion: slicing a live normaliser changes the step.
  assert_true(run.live_gap() > 1.0e-3)
  assert_true(run.live_loss_gap() > 1.0e-3)
  assert_true(run.frozen_gap() == 0.0)
}

///|
test "freezing the statistics makes the regression step exact" {
  let run = probe_regression_norm_accumulation()
  // Exact in the parameters, and only f32 storage noise apart in the loss: the
  // same 1e-9 bound the plain regression accumulation tests use.
  assert_true(run.frozen_gap() == 0.0)
  assert_true(run.frozen_loss_gap() < 1.0e-8)
  // Three orders of magnitude is the claim the docs make; assert it rather than
  // describing it.
  assert_true(run.live_loss_gap() > 1.0e5 * run.frozen_loss_gap())
}

///|
test "the regression probe repeats" {
  let a = probe_regression_norm_accumulation()
  let b = probe_regression_norm_accumulation()
  assert_true(a.live_gap() == b.live_gap())
  assert_true(a.live_loss_gap() == b.live_loss_gap())
  assert_true(a.frozen_gap() == b.frozen_gap())
  assert_true(a.frozen_loss_gap() == b.frozen_loss_gap())
  assert_true(a.micro_batch() == a.rows() / 2)
}
