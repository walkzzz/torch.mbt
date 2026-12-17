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

///|
test "the regression view does not matter: 1-D and 2-D agree bit for bit" {
  let run = probe_regression_norm_accumulation()
  // Same values, same head, same seed, different view: [N, C, L] through
  // BatchNorm1d against [N, C, 1, L] through BatchNorm2d. If the reshape or the
  // delegation reordered anything, these four pairs would drift apart.
  assert_true(run.live_gap() == run.image_live_gap())
  assert_true(run.live_loss_gap() == run.image_live_loss_gap())
  assert_true(run.frozen_gap() == run.image_frozen_gap())
  assert_true(run.frozen_loss_gap() == run.image_frozen_loss_gap())
  // And the shared number is a real penalty, not two zeros agreeing.
  assert_true(run.image_live_gap() > 1.0e-3)
}
