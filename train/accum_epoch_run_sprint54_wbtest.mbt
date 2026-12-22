///|
/// S54: what the epoch runners do when there is nothing to average, when the
/// norm is clipped, and when a parameter has no gradient at all.
///
/// Three behaviours that only differ from the ordinary path in a corner:
///
///   an epoch over zero batches divides by zero unless it is guarded. A dataset
///   with no rows is legitimate -- a split can come back empty, or `drop_last`
///   can drop everything -- and the report it produces has to be usable, so
///   loss, accuracy and norm are all zero rather than NaN.
///
///   `clip_norm` moves the step, not the measurement. The reported norm is taken
///   before clipping on purpose: a caller watching the norm wants to know how big
///   the gradient was, not how big it was allowed to be. If the report were taken
///   after clipping it would be pinned at the clip value forever and a diverging
///   run would look calm.
///
///   a parameter without a gradient contributes nothing to the norm. Frozen
///   weights are still returned by `parameters()` (checkpointing and optimizer
///   construction rely on that), so the norm loop has to tolerate `None` rather
///   than assume every parameter was reached by the tape.

///|
test "an epoch with no batches reports zeros instead of dividing by zero" {
  let empty_inputs = @tensor.zeros([0, 2])
  let empty_targets = @tensor.zeros([0], dtype=@core.DType::I32)
  let model = accum_model(51)
  let net : &@nn.Module = model
  let optimizer = @optim.SGD::new(net.parameters(), 0.1)
  let opt : &@optim.Optimizer = optimizer
  let report = train_epoch(net, opt, empty_inputs, empty_targets, batch_size=4)
  assert_eq(report.samples(), 0)
  assert_eq(report.batches(), 0)
  assert_eq(report.loss(), 0.0)
  assert_eq(report.accuracy(), 0.0)
  assert_eq(report.grad_norm(), 0.0)
  // The same emptiness through the accumulated runner, where the divisor is the
  // slice count rather than the sample count.
  let accum = train_epoch_mse_accum(
    net,
    opt,
    @tensor.zeros([0, 2]),
    @tensor.zeros([0, 1]),
    batch_size=4,
    micro_batch=2,
  )
  assert_eq(accum.samples(), 0)
  assert_eq(accum.slices(), 0)
  assert_eq(accum.loss(), 0.0)
  assert_eq(accum.grad_norm(), 0.0)
}

///|
test "clip_norm bounds the step but not the number the report shows" {
  let (inputs, targets) = guard_regression_data()
  let plain_model = @nn.Sequential::new([
    @nn.Linear::new(2, 4, seed=52),
    @nn.Linear::new(4, 1, seed=53),
  ])
  let plain_net : &@nn.Module = plain_model
  let plain_opt = @optim.SGD::new(plain_net.parameters(), 0.5)
  let plain_optimizer : &@optim.Optimizer = plain_opt
  let plain = train_epoch_mse_accum(
    plain_net,
    plain_optimizer,
    inputs,
    targets,
    batch_size=10,
    micro_batch=5,
  )
  let clipped_model = @nn.Sequential::new([
    @nn.Linear::new(2, 4, seed=52),
    @nn.Linear::new(4, 1, seed=53),
  ])
  let clipped_net : &@nn.Module = clipped_model
  let clipped_opt = @optim.SGD::new(clipped_net.parameters(), 0.5)
  let clipped_optimizer : &@optim.Optimizer = clipped_opt
  // One logical batch of all ten rows, so both runs see the same forward pass
  // and the only difference between them is the clip.
  let clipped = train_epoch_mse_accum(
    clipped_net,
    clipped_optimizer,
    inputs,
    targets,
    batch_size=10,
    micro_batch=5,
    clip_norm=0.001,
  )
  assert_eq(plain.batches(), 1)
  assert_eq(plain.loss(), clipped.loss())
  // Same gradient, so the same reported norm, even though the clip is far below it.
  assert_true(plain.grad_norm() > 0.001)
  assert_eq(plain.grad_norm(), clipped.grad_norm())
  // The clip did reach the step itself: the two models no longer match.
  assert_true(
    accum_param_gap(plain_net.parameters(), clipped_net.parameters()) > 0.0,
  )
}

///|
test "a parameter with no gradient is left out of the norm, not counted as zero" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(54)
  let net : &@nn.Module = model
  // Freezing only the first layer's weight keeps the loss differentiable through
  // the bias and the second layer, so the epoch still runs -- and the frozen
  // weight is still in `parameters()`, which is exactly the case the norm loop
  // has to survive.
  let frozen = net.parameters()[0]
  frozen.set_requires_grad(false)
  let before = frozen.data.copy()
  let optimizer = @optim.SGD::new(net.parameters(), 0.1)
  let opt : &@optim.Optimizer = optimizer
  let report = train_epoch(net, opt, inputs, targets, batch_size=10)
  assert_true(frozen.grad is None)
  assert_true(report.grad_norm() > 0.0)
  assert_eq(frozen.data[0], before[0])
}

///|
test "resuming a regression curve keeps its entries and applies the schedule at its length" {
  let (inputs, targets) = guard_regression_data()
  let model = @nn.Sequential::new([
    @nn.Linear::new(2, 4, seed=55),
    @nn.Linear::new(4, 1, seed=56),
  ])
  let net : &@nn.Module = model
  let optimizer = @optim.SGD::new(net.parameters(), 0.05)
  let opt : &@optim.Optimizer = optimizer
  // No seed on the first call: the unsown shuffle is the branch the driver takes
  // when the caller does not ask for reproducibility.
  let warm = fit_regression_accum(
    net,
    opt,
    inputs,
    targets,
    epochs=1,
    batch_size=5,
    micro_batch=2,
  )
  assert_eq(warm.length(), 1)
  let plan = @optim.ExponentialLR::new(0.05, gamma=0.5)
  let resumed = fit_regression_accum(
    net,
    opt,
    inputs,
    targets,
    epochs=1,
    batch_size=5,
    micro_batch=2,
    history=warm,
    schedule=(plan : &@optim.LrSchedule),
  )
  // The carried entry is untouched and the new one is appended after it.
  assert_eq(resumed.length(), 2)
  assert_eq(resumed.loss_at(0), warm.loss_at(0))
  // The epoch index is the curve's length, so a resumed curve resumes the
  // schedule: this run is index 1, not index 0.
  assert_true(opt.learning_rate() == (plan : &@optim.LrSchedule).rate_at(1))
}
