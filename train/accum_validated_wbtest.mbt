///|
/// Twenty samples with a learnable split: with `every = 4`, five rows are held out
/// and fifteen train, which is enough for the early stop to have something to
/// watch.
fn accum_val_data() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<20 {
    let a = (i % 5).to_double() / 5.0 - 0.4
    let b = (i % 4).to_double() / 4.0 - 0.375
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [20, 2])
  let targets = @tensor.Tensor::from_data(ys, [20], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
fn accum_val_model(seed : Int32) -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed~),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=seed + 1),
  ])
}

///|
/// The sliced validated driver has to be the unsliced one when the slice size is
/// the batch size: same stop, same best epoch, same two accuracies. Anything less
/// means the slicing changed the decision the driver makes about the run.
test "validated accumulation reduces to fit_validated" {
  let (inputs, targets) = accum_val_data()
  let plain = accum_val_model(6100)
  let sliced = accum_val_model(6100)
  let m_plain : &@nn.Module = plain
  let m_sliced : &@nn.Module = sliced
  let opt_plain : &@optim.Optimizer = @optim.SGD::new(m_plain.parameters(), 0.5)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(
    m_sliced.parameters(),
    0.5,
  )
  let a = fit_validated(
    m_plain,
    opt_plain,
    inputs,
    targets,
    epochs=12,
    every=4,
    patience=3,
    batch_size=5,
    seed=2,
  )
  let b = fit_validated_accum(
    m_sliced,
    opt_sliced,
    inputs,
    targets,
    epochs=12,
    every=4,
    patience=3,
    batch_size=5,
    micro_batch=5,
    seed=2,
  )
  assert_eq(a.epochs_run(), b.epochs_run())
  assert_eq(a.stopped(), b.stopped())
  assert_eq(a.best_epoch(), b.best_epoch())
  assert_eq(a.restored(), b.restored())
  assert_eq(a.val_losses(), b.val_losses())
  assert_eq(a.train_accuracy(), b.train_accuracy())
  assert_eq(a.val_accuracy(), b.val_accuracy())
  for i in 0..<a.val_losses() {
    assert_true((a.val_loss_at(i) - b.val_loss_at(i)).abs() < 1.0e-6)
    assert_true(
      (a.history().loss_at(i) - b.history().loss_at(i)).abs() < 1.0e-6,
    )
  }
}

///|
/// With real slicing the run still stops on the validation loss, keeps its best
/// epoch, and ends with the snapshot back in place -- the three decisions the
/// driver exists to make.
test "sliced validated run still stops and restores" {
  let (inputs, targets) = accum_val_data()
  let model = accum_val_model(6200)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let report = fit_validated_accum(
    m,
    optimizer,
    inputs,
    targets,
    epochs=15,
    every=4,
    patience=2,
    min_delta=1.0e9,
    batch_size=15,
    micro_batch=4,
    seed=6,
  )
  // A min_delta nothing can beat means the stop fires as soon as patience allows.
  assert_true(report.stopped())
  assert_eq(report.epochs_run(), 3)
  assert_true(report.restored())
  assert_true(report.best_epoch() < report.epochs_run())
  // Every row of both curves exists, which is what makes the report printable.
  let rows = report.to_csv().split("\n").collect()
  assert_eq(rows.length(), report.epochs_run() + 1)
}

///|
/// The arguments that cannot mean anything are refused before any training
/// happens, including the slice sizes.
test "validated accumulation rejects impossible slices" {
  let (inputs, targets) = accum_val_data()
  let model = accum_val_model(6300)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.2)
  let zeroed = try {
    ignore(
      fit_validated_accum(
        m,
        optimizer,
        inputs,
        targets,
        epochs=2,
        batch_size=4,
        micro_batch=0,
      ),
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(zeroed)
  let oversized = try {
    ignore(
      fit_validated_accum(
        m,
        optimizer,
        inputs,
        targets,
        epochs=2,
        batch_size=4,
        micro_batch=6,
      ),
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(oversized)
}
