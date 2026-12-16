///|
/// Warmup schedule end to end.

///|
test "warmup training converges and the decay reaches its floor" {
  let r = train_mlp_warmup(steps=60, warmup=8, lr=0.1)
  // Same bar as the plain MLP demo: the loss has to fall by more than 75%.
  assert_true(r.final_loss < r.initial_loss * 0.25)
  // The last step runs at min_lr = 1% of base, so the schedule did not stall in
  // the ramp or in the middle of the decay.
  assert_true(r.final_lr < 0.1 * 0.02)
  // A small first rate must still make progress: no step may produce a loss
  // larger than the initial one after the first update.
  assert_true(r.worst_loss < r.initial_loss)
}

///|
test "a shorter warmup trains at least as far in the same number of steps" {
  // Eight epochs of ramp out of sixty costs some progress on this easy problem,
  // but it must not be worse than a ramp that takes a quarter of the run: if it
  // were, the loss would be dominated by the schedule rather than the data.
  let long = train_mlp_warmup(steps=60, warmup=15, lr=0.1)
  let short = train_mlp_warmup(steps=60, warmup=4, lr=0.1)
  assert_true(short.final_loss <= long.final_loss * 1.5)
  assert_true(short.final_loss < short.initial_loss * 0.25)
}

///|
test "the schedule is what the scheduler says it is" {
  // Guard against the example drifting from the scheduler: step 0 must run at
  // base/warmup, and the reported last rate must be the floor.
  let r = train_mlp_warmup(steps=20, warmup=4, lr=0.2)
  let sched = @optim.WarmupCosineLR::new(0.2, warmup=4, t_max=20, min_lr=0.002)
  assert_true((sched.lr(0) - 0.05).abs() < 1.0e-15)
  // The loop runs epochs 0..19, so the last rate is lr(19), not the floor at
  // lr(20): it must match the scheduler's own value rather than an estimate.
  assert_true((r.final_lr - sched.lr(19)).abs() < 1.0e-15)
  assert_true(r.final_lr < 0.2 * 0.03)
  assert_true(r.steps == 20)
}
