///|
/// A resumed run must not silently restart its schedule. These tests drive two
/// objects side by side: one that never stopped, and one restored from a document
/// halfway through. They must agree on every later rate.

///|
test "a restored schedule continues where the run stopped" {
  let original = ReduceLROnPlateau::new(1.0, factor=0.5, patience=1)
  ignore(original.observe(1.0))
  ignore(original.observe(1.0))
  ignore(original.observe(1.0))
  assert_true(original.lr() == 0.5)
  let payload = original.state_json()
  let restored = ReduceLROnPlateau::new(1.0, factor=0.5, patience=1)
  restored.load_state_json(payload)
  // The rate, not just the configuration, has to come back.
  assert_true(restored.lr() == 0.5)
  assert_eq(restored.reductions(), 1)
  assert_true(restored.best_metric() == 1.0)
  // And the two objects must produce the same later decisions.
  for _ in 0..<4 {
    assert_true(restored.observe(1.0) == original.observe(1.0))
  }
  assert_eq(restored.reductions(), original.reductions())
}

///|
test "the counters survive, so a plateau is not re-judged from zero" {
  let sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
  ignore(sched.observe(1.0))
  ignore(sched.observe(1.0))
  assert_eq(sched.bad_epochs(), 1)
  let restored = ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
  restored.load_state_json(sched.state_json())
  assert_eq(restored.bad_epochs(), 1)
  assert_eq(restored.seen(), 2)
  // The restored counter means only one more bad epoch is needed, exactly as it
  // would have been without the interruption.
  assert_true(restored.observe(1.0) == 1.0)
  assert_true(restored.observe(1.0) == 0.5)
}

///|
test "a schedule with different settings refuses the document" {
  let sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=1)
  ignore(sched.observe(1.0))
  let payload = sched.state_json()
  let other = ReduceLROnPlateau::new(1.0, factor=0.25, patience=1)
  let mismatch = try {
    other.load_state_json(payload)
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(mismatch)
  // The refusal must leave the object untouched, so a caller that catches it can
  // still train from a known state.
  assert_true(other.lr() == 1.0)
  assert_eq(other.seen(), 0)
}

///|
test "a document for something else is refused" {
  let sched = ReduceLROnPlateau::new(1.0)
  let wrong = try {
    sched.load_state_json("{\"format\":\"mtorch-history/1\"}")
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(wrong)
  let garbage = try {
    sched.load_state_json("not json at all")
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(garbage)
}
