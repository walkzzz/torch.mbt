///|
test "the optimizer trait reports the rate each object was built with" {
  let p = @tensor.ones([2])
  let sgd : &Optimizer = SGD::new([p], 0.25)
  assert_true(sgd.learning_rate() == 0.25)
  let adam : &Optimizer = Adam::new([p], lr=0.125)
  assert_true(adam.learning_rate() == 0.125)
  let rms : &Optimizer = RMSprop::new([p], lr=0.0625)
  assert_true(rms.learning_rate() == 0.0625)
}

///|
test "the trait writes the rate back through the same door a scheduler uses" {
  let p = @tensor.ones([2])
  let sgd : &Optimizer = SGD::new([p], 0.5)
  sgd.set_learning_rate(0.125)
  assert_true(sgd.learning_rate() == 0.125)
  let adam : &Optimizer = Adam::new([p], lr=1.0e-3)
  adam.set_learning_rate(2.0e-3)
  assert_true(adam.learning_rate() == 2.0e-3)
  let rms : &Optimizer = RMSprop::new([p], lr=1.0e-2)
  rms.set_learning_rate(3.0e-2)
  assert_true(rms.learning_rate() == 3.0e-2)
}

///|
test "a step through the trait moves a parameter that has a gradient" {
  let p = @tensor.ones([2])
  p.set_requires_grad(true)
  // d(sum(p))/dp is one everywhere, so a single SGD step is exactly p - lr.
  let loss = @ops.sum(p)
  loss.backward()
  let opt : &Optimizer = SGD::new([p], 0.1)
  opt.step()
  assert_true((p.data[0] - 0.9).abs() < 1.0e-6)
  // A second step at a rate written back through the trait travels another
  // 0.05: proof that the setter reaches the field the step reads.
  opt.set_learning_rate(0.05)
  opt.step()
  assert_true((p.data[0] - 0.85).abs() < 1.0e-6)
}

///|
test "a step with no gradient is a no-op rather than a crash" {
  let p = @tensor.ones([2])
  let opt : &Optimizer = Adam::new([p], lr=1.0e-3)
  opt.step()
  assert_true(p.data[0] == 1.0)
  let rms : &Optimizer = RMSprop::new([p], lr=1.0e-2)
  rms.step()
  assert_true(p.data[0] == 1.0)
}
