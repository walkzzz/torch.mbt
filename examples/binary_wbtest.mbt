///|
/// The loss assertions elsewhere compare against closed forms. This one checks
/// the property that actually matters: training on the loss has to descend, and
/// the labels it predicts have to become right. A sign error in the backward
/// pass would still satisfy a hand-computed value at the start.

///|
test "binary cross entropy trains a separable task to convergence" {
  let report = train_binary(steps=60)
  assert_eq(report.steps(), 60)
  assert_true(report.initial_accuracy() <= 0.75)
  assert_true(report.final_accuracy() >= 0.95)
  // A loss that only halved would mean the model found a threshold without
  // separating the classes; the accuracy ceiling is what makes this meaningful.
  assert_true(report.final_loss() < report.initial_loss() * 0.5)
}

///|
test "a longer run cannot do worse than a short one" {
  let short = train_binary(steps=10)
  let long = train_binary(steps=80)
  assert_true(long.final_loss() <= short.final_loss() + 1.0e-6)
  assert_true(long.final_accuracy() >= short.final_accuracy())
}
