///|
test "the first metric is the baseline, not a non-improvement" {
  let sched = ReduceLROnPlateau::new(0.1, factor=0.5, patience=0)
  // patience=0 would reduce on the very first bad epoch, so a baseline that
  // counted as bad would halve the rate before any evidence existed.
  assert_true(sched.observe(1.0) == 0.1)
  assert_eq(sched.bad_epochs(), 0)
  assert_true(sched.observe(0.9) == 0.1)
  assert_true(sched.best_metric() == 0.9)
}

///|
test "patience counts bad epochs and then reduces by the factor" {
  let sched = ReduceLROnPlateau::new(0.1, factor=0.5, patience=1)
  ignore(sched.observe(1.0))
  // First bad epoch: 1 > 1 is false, so nothing happens yet.
  assert_true(sched.observe(1.0) == 0.1)
  assert_eq(sched.bad_epochs(), 1)
  // Second: the counter passes patience and the rate halves.
  assert_true(sched.observe(1.0) == 0.05)
  assert_eq(sched.reductions(), 1)
  assert_eq(sched.bad_epochs(), 0)
}

///|
test "an improvement resets the counter so plateaus are judged fresh" {
  let sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
  ignore(sched.observe(1.0))
  ignore(sched.observe(1.0))
  assert_eq(sched.bad_epochs(), 1)
  ignore(sched.observe(0.5))
  assert_eq(sched.bad_epochs(), 0)
  assert_true(sched.best_metric() == 0.5)
  assert_true(sched.lr() == 1.0)
}

///|
test "the rate stops at the floor and stays a true reduction count" {
  // The floor is a power of two so the arithmetic is exact: a test that compared
  // decimal-rounded rates would fail on the last bit and say nothing about the
  // floor logic.
  let sched = ReduceLROnPlateau::new(
    1.0,
    factor=0.25,
    patience=0,
    min_lr=0.0625,
  )
  ignore(sched.observe(1.0))
  ignore(sched.observe(1.0))
  assert_true(sched.lr() == 0.25)
  ignore(sched.observe(1.0))
  assert_true(sched.lr() == 0.0625)
  assert_eq(sched.reductions(), 2)
  // Further bad epochs cannot move a rate that is already at the floor, and must
  // not claim a change.
  ignore(sched.observe(1.0))
  ignore(sched.observe(1.0))
  assert_true(sched.lr() == 0.0625)
  assert_eq(sched.reductions(), 2)
}

///|
test "cooldown skips the epochs right after a reduction" {
  let sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=0, cooldown=2)
  ignore(sched.observe(1.0))
  assert_true(sched.observe(1.0) == 0.5)
  assert_eq(sched.reductions(), 1)
  // Two bad epochs are absorbed by the cooldown...
  assert_true(sched.observe(1.0) == 0.5)
  assert_true(sched.observe(1.0) == 0.5)
  assert_eq(sched.reductions(), 1)
  // ...and the next one is counted again.
  assert_true(sched.observe(1.0) == 0.25)
  assert_eq(sched.reductions(), 2)
}

///|
test "a new best ends the cooldown early" {
  let sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=0, cooldown=5)
  ignore(sched.observe(1.0))
  ignore(sched.observe(1.0))
  assert_eq(sched.reductions(), 1)
  // Progress means the current rate is working, so waiting out the cooldown would
  // only delay a reduction the run does not need.
  ignore(sched.observe(0.05))
  ignore(sched.observe(0.05))
  assert_eq(sched.reductions(), 2)
}

///|
test "degenerate settings are refused" {
  let bad_factor = try {
    ignore(ReduceLROnPlateau::new(0.1, factor=1.0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_factor)
  let bad_floor = try {
    ignore(ReduceLROnPlateau::new(0.1, min_lr=0.1))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_floor)
  let bad_patience = try {
    ignore(ReduceLROnPlateau::new(0.1, patience=-1))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_patience)
}

///|
test "reset returns the object to its base rate" {
  let sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=0)
  ignore(sched.observe(1.0))
  ignore(sched.observe(1.0))
  assert_true(sched.lr() == 0.5)
  sched.reset()
  assert_true(sched.lr() == 1.0)
  assert_eq(sched.reductions(), 0)
  assert_eq(sched.seen(), 0)
  // The second run's first metric is its own baseline again.
  ignore(sched.observe(3.0))
  assert_true(sched.lr() == 1.0)
  assert_true(sched.best_metric() == 3.0)
}
