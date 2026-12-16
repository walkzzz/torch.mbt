///|
/// RMSprop end to end on the MLP.

///|
test "rmsprop trains the mlp and moves the weights" {
  let r = train_mlp_rmsprop(steps=100, lr=0.02)
  // A step-size method with a fixed rate: half the initial loss is a bar it clears
  // without the schedule help the Adam demos get.
  assert_true(r.final_loss < r.initial_loss * 0.5)
  assert_true(r.first_weight_before != r.first_weight_after)
  assert_true(r.steps == 100)
}

///|
test "a rate large enough to overshoot ends worse than a moderate one" {
  // The rate is a step size, so what matters is the distance to the optimum, not
  // the loss scale. Forty steps at 0.01 land near the optimum; the same forty at
  // 0.05 walk past it, which is why a bigger rate is not automatically better.
  let moderate = train_mlp_rmsprop(steps=40, lr=0.01)
  let large = train_mlp_rmsprop(steps=40, lr=0.05)
  assert_true(moderate.final_loss < large.final_loss)
}

///|
test "momentum keeps a run stable" {
  // The buffer is a running sum of normalised updates, so it is a larger step per
  // iteration; the run must still stay in the converged range rather than diverge.
  let plain = train_mlp_rmsprop(steps=60, lr=0.02)
  let with_momentum = train_mlp_rmsprop(steps=60, lr=0.02, momentum=0.9)
  assert_true(with_momentum.final_loss < plain.initial_loss * 0.01)
  assert_true(with_momentum.final_loss > 0.0)
}
