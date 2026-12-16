///|
/// `resume_run` is the one call a training loop should need: it restores weights,
/// optimizer moments, the schedule and the curve, and it is the combinations that
/// matter -- a resume that restores three of four looks fine until the fourth
/// silently restarts.
test "one call restores weights, moments, schedule and curve" {
  let model = tiny_model(11)
  let params = (model : &@nn.Module).parameters()
  let opt = @optim.SGD::new(params, 0.2, momentum=0.9)
  let schedule = @optim.ReduceLROnPlateau::new(0.2, factor=0.5, patience=1)
  let history = History::new()
  // Two steps so the momentum buffers are non-zero, and a schedule that has
  // already reduced once: both are states that a naive resume would lose.
  for _ in 0..<2 {
    poke_grads((model : &@nn.Module), 0.4)
    opt.step()
  }
  ignore(schedule.observe(1.0))
  ignore(schedule.observe(1.2))
  ignore(schedule.observe(1.4))
  ignore(schedule.observe(1.6))
  assert_true(schedule.reductions() > 0)
  ignore(history.append(loss=1.0, metric=0.25))
  ignore(history.append(loss=0.8, metric=0.5))
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=2,
    epoch=2,
    lr=schedule.lr(),
    history~,
    plateau=schedule,
  )

  let restored = tiny_model(99)
  let restored_opt = @optim.SGD::new(
    (restored : &@nn.Module).parameters(),
    0.2,
    momentum=0.9,
  )
  let restored_schedule = @optim.ReduceLROnPlateau::new(
    0.2,
    factor=0.5,
    patience=1,
  )
  let restored_history = History::new()
  // A stale row the restore has to replace rather than append to.
  ignore(restored_history.append(loss=9.9))
  let state = resume_run(
    (restored : &@nn.Module),
    (restored_opt : &@optim.OptimizerState),
    payload,
    schedule=restored_schedule,
    history=restored_history,
  )
  assert_eq(state.step(), 2)
  assert_eq(state.epoch(), 2)
  assert_eq(
    gap_between(
      param_values((restored : &@nn.Module)),
      param_values((model : &@nn.Module)),
    ),
    0.0,
  )
  assert_true(restored_schedule.lr() == schedule.lr())
  assert_eq(restored_schedule.reductions(), schedule.reductions())
  assert_eq(restored_history.length(), 2)
  assert_eq(restored_history.to_csv(), history.to_csv())
}

///|
/// The optional arguments are opt-in: a caller that only wants weights and
/// moments must not be forced to carry a schedule, and one that asks for a
/// section the document lacks must be told rather than handed a default.
test "optional sections are opt-in and missing ones are reported" {
  let model = tiny_model(12)
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=1,
    epoch=1,
    lr=0.1,
  )
  let restored = tiny_model(13)
  let restored_opt = @optim.SGD::new((restored : &@nn.Module).parameters(), 0.1)
  let state = resume_run(
    (restored : &@nn.Module),
    (restored_opt : &@optim.OptimizerState),
    payload,
  )
  assert_eq(state.epoch(), 1)

  let schedule = @optim.ReduceLROnPlateau::new(0.1)
  let mut raised = false
  ignore(
    resume_run(
      (restored : &@nn.Module),
      (restored_opt : &@optim.OptimizerState),
      payload,
      schedule~,
    ),
  ) catch {
    _ => raised = true
  }
  assert_true(raised)
  // The failed call must not have left the schedule half-restored: its rate is
  // still the one it was built with.
  assert_true(schedule.lr() == 0.1)

  let mut raised2 = false
  ignore(
    resume_run(
      (restored : &@nn.Module),
      (restored_opt : &@optim.OptimizerState),
      payload,
      history=History::new(),
    ),
  ) catch {
    _ => raised2 = true
  }
  assert_true(raised2)
}

///|
/// The curve written back must be the file's rows, not the caller's leftovers:
/// `reset` then append has to reproduce the saved series exactly.
test "a restored curve replaces whatever the caller had" {
  let history = History::new()
  ignore(history.append(loss=0.3))
  ignore(history.append(loss=0.2, metric=0.9))
  let model = tiny_model(14)
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=2,
    epoch=2,
    lr=0.1,
    history~,
  )
  let restored = tiny_model(15)
  let restored_opt = @optim.SGD::new((restored : &@nn.Module).parameters(), 0.1)
  let target = History::new()
  ignore(target.append(loss=5.0))
  ignore(target.append(loss=4.0))
  ignore(target.append(loss=3.0))
  ignore(
    resume_run(
      (restored : &@nn.Module),
      (restored_opt : &@optim.OptimizerState),
      payload,
      history=target,
    ),
  )
  assert_eq(target.length(), 2)
  assert_eq(target.to_csv(), history.to_csv())
  assert_true(target.loss_at(0) == 0.3)
  assert_true(target.metric_at(1).unwrap() == 0.9)
}
