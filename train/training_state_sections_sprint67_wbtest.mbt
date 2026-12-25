///|
/// S67: the two optional sections are embedded as values, not as text that gets
/// parsed straight back.
///
/// `save` used to do `@json.parse(curve.to_json_string())` and the same for the
/// schedule. That is one serialization nobody reads followed by one parse of a
/// string this package just produced, and each came with a `catch` whose message
/// ("cannot embed history") could only ever fire if the writer and the reader
/// disagreed about their own format -- a branch no test can reach and no user can
/// act on.
///
/// Handing the value over removes both branches. What has to be proved is that
/// nothing else changed: the embedded section must still be the writer's own
/// document, byte for byte, so a document saved before this change still loads
/// and a document saved after it is not missing a field.

///|
test "the history section embedded in a run document is the writer's own text" {
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 2, seed=6701),
  ])
  let opt = @optim.SGD::new(model.parameters(), 0.1)
  let curve = History::new()
  ignore(curve.append(loss=1.5, metric=0.25))
  ignore(curve.append(loss=1.1, metric=0.5))
  ignore(curve.append(loss=0.9))
  let payload = save(
    model,
    (opt : &@optim.OptimizerState),
    step=3,
    epoch=1,
    lr=0.1,
    history=curve,
  )
  // Embedded byte for byte: the section is exactly what `to_json_string` writes,
  // so nothing was lost or reordered on the way in.
  assert_true(payload.contains(curve.to_json_string()))
  // And the value form is the same document as the text form, one call apart.
  assert_eq(curve.to_json().stringify(), curve.to_json_string())
  // The third row has no metric, so the section must not invent an empty one.
  assert_true(!payload.contains("\"metric\":null"))
  let back = load_history(payload)
  assert_eq(back.length(), 3)
  assert_eq(back.loss_at(2), 0.9)
  match back.metric_at(2) {
    None => ()
    Some(_) => fail("absent metric came back as a value")
  }
}

///|
test "the plateau section embedded in a run document is the writer's own text" {
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 2, seed=6702),
  ])
  let opt = @optim.SGD::new(model.parameters(), 0.1)
  let plan = @optim.ReduceLROnPlateau::new(0.08, factor=0.5, patience=0)
  // Two reductions so the state is not the freshly-built one.
  ignore(plan.observe(1.0))
  ignore(plan.observe(1.0))
  ignore(plan.observe(2.0))
  ignore(plan.observe(2.0))
  let payload = save(
    model,
    (opt : &@optim.OptimizerState),
    step=4,
    epoch=2,
    lr=0.08,
    plateau=plan,
  )
  assert_eq(plan.state_json_value().stringify(), plan.state_json())
  assert_true(payload.contains(plan.state_json()))
  // The reduction count is the field a rebuild-from-scratch resume would lose,
  // so read it back through the document rather than through the object.
  let restored = @optim.ReduceLROnPlateau::new(0.08, factor=0.5, patience=0)
  load_plateau(payload, restored)
  assert_eq(restored.reductions(), plan.reductions())
  assert_eq(restored.current, plan.current)
  assert_true(restored.reductions() > 0)
}

///|
test "a document carrying both sections round-trips through the value path" {
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 2, seed=6703),
  ])
  let opt = @optim.SGD::new(model.parameters(), 0.1)
  let curve = History::new()
  ignore(curve.append(loss=0.5, metric=0.9))
  let plan = @optim.ReduceLROnPlateau::new(0.05, factor=0.5, patience=1)
  let payload = save(
    model,
    (opt : &@optim.OptimizerState),
    step=1,
    epoch=0,
    lr=0.05,
    history=curve,
    plateau=plan,
  )
  // Both sections present, and both readable back to the same numbers.
  let read_curve = load_history(payload)
  assert_eq(read_curve.length(), 1)
  assert_eq(read_curve.loss_at(0), 0.5)
  assert_true(read_curve.metric_at(0) == Some(0.9))
  let read_plan = @optim.ReduceLROnPlateau::new(0.05, factor=0.5, patience=1)
  load_plateau(payload, read_plan)
  assert_eq(read_plan.current, 0.05)
  // The text entry points still agree with the value ones after a round trip,
  // which is what keeps a document written by an older version loadable.
  assert_eq(curve.to_json().stringify(), curve.to_json_string())
  assert_eq(plan.state_json_value().stringify(), plan.state_json())
}
