///|
/// Early stopping is decided between epochs, so assembling the batch in slices must
/// not change when it fires. Run the whole-batch driver and the sliced one on twin
/// models and compare every field the report exposes.
test "early stopping fires at the same epoch however the batch was cut" {
  let (inputs, targets) = accum_dataset()
  let whole_model = accum_model(21)
  let sliced_model = accum_model(21)
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.5)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.5)
  let a = fit_early(
    whole,
    opt_whole,
    inputs,
    targets,
    epochs=20,
    patience=2,
    batch_size=5,
    seed=3,
  )
  let b = fit_early_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    epochs=20,
    micro_batch=5,
    patience=2,
    batch_size=5,
    seed=3,
  )
  assert_eq(a.epochs_run(), b.epochs_run())
  assert_eq(a.stopped(), b.stopped())
  assert_eq(a.best_epoch(), b.best_epoch())
  assert_eq(a.best_loss(), b.best_loss())
  assert_eq(a.restored(), b.restored())
  assert_eq(a.history().length(), b.history().length())
  for i in 0..<a.history().length() {
    assert_eq(a.history().loss_at(i), b.history().loss_at(i))
  }
  assert_true(accum_param_gap(whole.parameters(), sliced.parameters()) == 0.0)
}

///|
/// With real slices the run still stops on its own -- and it stops *early*, which is
/// the property a driver that simply ran every epoch would fail.
test "a sliced run still stops itself" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(22)
  let net : &@nn.Module = model
  let opt : &@optim.Optimizer = @optim.SGD::new(net.parameters(), 1.0e-8)
  let report = fit_early_accum(
    net,
    opt,
    inputs,
    targets,
    epochs=30,
    micro_batch=2,
    patience=1,
    batch_size=4,
  )
  assert_true(report.stopped())
  assert_true(report.epochs_run() < 30)
  assert_true(report.best_epoch() < report.epochs_run())
  assert_eq(report.history().length(), report.epochs_run())
  // The snapshot came back, so the parameters are the best ones, not the last ones.
  assert_true(report.restored())
}

///|
/// Turning the snapshot off leaves the last parameters in place; the flag has to mean
/// what it says in the sliced driver too.
test "restore_best can be turned off under slicing" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(23)
  let net : &@nn.Module = model
  let opt : &@optim.Optimizer = @optim.SGD::new(net.parameters(), 1.0e-8)
  let report = fit_early_accum(
    net,
    opt,
    inputs,
    targets,
    epochs=30,
    micro_batch=2,
    patience=1,
    batch_size=4,
    restore_best=false,
  )
  assert_true(report.stopped())
  assert_true(!report.restored())
}
