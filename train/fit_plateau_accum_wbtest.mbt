///|
/// The plateau driver, run whole and run in slices. With `micro_batch` equal to the
/// logical batch there is nothing to accumulate, so the two drivers have to produce
/// the same schedule down to the rate at each epoch.
test "a plateau schedule does not care how the batch was assembled" {
  let (inputs, targets) = accum_dataset()
  let whole_model = accum_model(11)
  let sliced_model = accum_model(11)
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.5)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.5)
  let a = fit_plateau(
    whole,
    opt_whole,
    inputs,
    targets,
    epochs=8,
    base_rate=0.5,
    patience=1,
    batch_size=5,
  )
  let b = fit_plateau_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    epochs=8,
    base_rate=0.5,
    micro_batch=5,
    patience=1,
    batch_size=5,
  )
  assert_eq(a.epochs_run(), b.epochs_run())
  assert_eq(a.reductions(), b.reductions())
  assert_eq(a.final_rate(), b.final_rate())
  assert_eq(a.best_loss(), b.best_loss())
  assert_eq(a.rates(), b.rates())
  for i in 0..<a.rates() {
    assert_eq(a.rate_at(i), b.rate_at(i))
  }
  assert_eq(a.history().length(), b.history().length())
  for i in 0..<a.history().length() {
    assert_eq(a.history().loss_at(i), b.history().loss_at(i))
  }
  assert_true(accum_param_gap(whole.parameters(), sliced.parameters()) == 0.0)
}

///|
/// With real slices the schedule still moves once per epoch, and it still drops: the
/// decision reads the epoch loss, and the epoch loss is the one the whole batch would
/// have produced.
test "slices do not turn one learning rate into several" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(12)
  let net : &@nn.Module = model
  let opt : &@optim.Optimizer = @optim.SGD::new(net.parameters(), 0.5)
  // A rate small enough that an epoch does not move the loss leaves nothing to
  // improve on, so the plateau is certain and the test is about *where* the
  // reduction happens rather than whether the data cooperates.
  let report = fit_plateau_accum(
    net,
    opt,
    inputs,
    targets,
    epochs=8,
    base_rate=1.0e-8,
    micro_batch=2,
    patience=1,
    batch_size=4,
  )
  assert_eq(report.epochs_run(), 8)
  assert_eq(report.rates(), 8)
  assert_eq(report.history().length(), 8)
  // A rate that never rose is the invariant worth stating: the driver only ever
  // lowers it, and a slice boundary is not an epoch boundary.
  let mut previous = report.rate_at(0)
  for i in 1..<report.rates() {
    let rate = report.rate_at(i)
    assert_true(rate <= previous)
    previous = rate
  }
  assert_true(report.final_rate() <= 1.0e-8)
  assert_true(report.reductions() > 0)
}

///|
/// A slice wider than the batch, or none at all, is a caller error rather than a
/// silent fallback -- the same two refusals `train_epoch_accum` makes.
test "fit_plateau_accum refuses an impossible slice" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(13)
  let net : &@nn.Module = model
  let opt : &@optim.Optimizer = @optim.SGD::new(net.parameters(), 0.5)
  let too_wide = try {
    ignore(
      fit_plateau_accum(
        net,
        opt,
        inputs,
        targets,
        epochs=1,
        base_rate=0.5,
        micro_batch=9,
        batch_size=4,
      ),
    )
    false
  } catch {
    _ => true
  }
  assert_true(too_wide)
  let zero = try {
    ignore(
      fit_plateau_accum(
        net,
        opt,
        inputs,
        targets,
        epochs=1,
        base_rate=0.5,
        micro_batch=0,
        batch_size=4,
      ),
    )
    false
  } catch {
    _ => true
  }
  assert_true(zero)
}
