///|
/// The training document and the curve are one file, but they are read through
/// two entry points: `load` restores weights and optimizer moments, `load_history`
/// hands back the record. Keeping them apart means a run that never recorded a
/// curve still restores, and a caller who wants the curve is told when it is not
/// there instead of getting an empty one.

///|
test "a document carries the curve it was saved with" {
  let model = tiny_model(1)
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  let history = History::new()
  ignore(history.append(loss=1.5, metric=0.25))
  ignore(history.append(loss=1.0, metric=0.5))
  poke_grads((model : &@nn.Module), 0.5)
  opt.step()
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=1,
    epoch=2,
    lr=0.1,
    history~,
  )
  let curve = load_history(payload)
  assert_eq(curve.length(), 2)
  assert_true(curve.loss_at(0) == 1.5)
  assert_true(curve.metric_at(1).unwrap() == 0.5)
  assert_eq(curve.to_csv(), history.to_csv())
  // The weights in the same document still restore, and the curve section does not
  // confuse the reader that only wants parameters.
  let restored = tiny_model(9)
  let restored_opt = @optim.SGD::new((restored : &@nn.Module).parameters(), 0.1)
  let state = load(
    (restored : &@nn.Module),
    (restored_opt : &@optim.OptimizerState),
    payload,
  )
  assert_eq(state.step(), 1)
  assert_eq(state.epoch(), 2)
  assert_eq(
    gap_between(
      param_values((restored : &@nn.Module)),
      param_values((model : &@nn.Module)),
    ),
    0.0,
  )
}

///|
test "a document without a curve restores but has no history to hand back" {
  let model = tiny_model(2)
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=0,
    epoch=0,
    lr=0.1,
  )
  // Restoring must not care whether a curve was recorded.
  let restored = tiny_model(3)
  let restored_opt = @optim.SGD::new((restored : &@nn.Module).parameters(), 0.1)
  ignore(
    load(
      (restored : &@nn.Module),
      (restored_opt : &@optim.OptimizerState),
      payload,
    ),
  )
  let missing = try {
    ignore(load_history(payload))
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(missing)
}

///|
test "a curve saved with the document survives a second save" {
  let model = tiny_model(4)
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  let history = History::new()
  ignore(history.append(loss=2.0))
  let first = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=0,
    epoch=1,
    lr=0.1,
    history~,
  )
  // Take the curve back out and write it into a fresh document: the embedded
  // section has to be a complete history document, not a partial copy.
  let carried = load_history(first)
  let second = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=1,
    epoch=2,
    lr=0.1,
    history=carried,
  )
  let again = load_history(second)
  assert_eq(again.length(), 1)
  assert_true(again.loss_at(0) == 2.0)
  assert_eq(again.to_csv(), "epoch,loss,metric\n0,2,")
}
