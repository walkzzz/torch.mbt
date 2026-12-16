///|
/// The trait must agree with the inherent methods it delegates to, for every
/// optimizer: a payload written through the trait has to be readable through
/// `load_state_json` and the other way round.

///|
test "the three optimizers expose their state through one trait" {
  let w = scalar_param(2.0)
  let sgd = SGD::new([w], 0.1, momentum=0.9)
  let adam = Adam::new([w], lr=0.01)
  let rms = RMSprop::new([w], lr=0.01, momentum=0.5)
  w.set_grad([0.3])
  sgd.step()
  adam.step()
  rms.step()
  assert_true((sgd : &OptimizerState).dump_state() == sgd.state_json())
  assert_true((adam : &OptimizerState).dump_state() == adam.state_json())
  assert_true((rms : &OptimizerState).dump_state() == rms.state_json())
}

///|
test "restoring through the trait reproduces the moments" {
  let w = scalar_param(1.0)
  let source = Adam::new([w], lr=0.05)
  for _ in 0..<3 {
    w.set_grad([0.4])
    source.step()
    source.zero_grad()
  }
  let a = scalar_param(1.0)
  let b = scalar_param(1.0)
  let target = Adam::new([a], lr=0.05)
  (target : &OptimizerState).restore_state(source.state_json())
  // Same moments, same next step.
  let reference = Adam::new([b], lr=0.05)
  reference.load_state_json(source.state_json())
  a.set_grad([0.4])
  b.set_grad([0.4])
  target.step()
  reference.step()
  assert_true((a.data[0] - b.data[0]).abs() == 0.0)
}
