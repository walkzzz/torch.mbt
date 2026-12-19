///|
/// S42: the two guarded entry points of the accumulated drivers -- the epoch
/// count they refuse, and the seed they forward.
///
/// `fit_early_accum` and `fit_plateau_accum` are thin over `train_epoch_accum`,
/// so most of their behaviour is the epoch runner's. What is theirs alone:
///
///   a negative epoch count is rejected *before* the first epoch. That ordering
///   is the observable part -- a guard placed after the loop would still return
///   an error, but the model would already have moved by one update, and a
///   caller retrying with a corrected count would silently be training from a
///   different starting point.
///
///   the per-epoch seed is `base + index`, not `base`. With a fixed seed the
///   sliced driver would replay the same shuffle every epoch, so the run would
///   be deterministic for the wrong reason; the offset is what makes two seeded
///   runs comparable to each other *and* different across epochs.
///
///   the schedule in `fit_early_accum` is read at the epoch index, so slicing
///   does not change when the rate moves. The whole-batch driver has a test for
///   this; the sliced driver must inherit it, which is what the second case
///   checks by comparing against `rate_at(2)` after a stop at epoch three.

///|
test "both accumulated drivers refuse a negative epoch count before stepping" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(41)
  let twin = accum_model(41)
  let net : &@nn.Module = model
  let other : &@nn.Module = twin
  let optimizer = @optim.SGD::new(net.parameters(), 0.5)
  let opt : &@optim.Optimizer = optimizer
  let before = opt.learning_rate()
  let early = try {
    ignore(
      fit_early_accum(
        net,
        opt,
        inputs,
        targets,
        epochs=-1,
        micro_batch=2,
        batch_size=4,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    early, "InvalidArgument: fit_early_accum epochs must be non-negative, got -1",
  )
  let plateau = try {
    ignore(
      fit_plateau_accum(
        net,
        opt,
        inputs,
        targets,
        epochs=-2,
        base_rate=0.5,
        micro_batch=2,
        batch_size=4,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    plateau, "InvalidArgument: fit_plateau_accum epochs must be non-negative, got -2",
  )
  // Nothing moved: not the rate, not a single parameter.
  assert_eq(opt.learning_rate(), before)
  assert_eq(accum_param_gap(net.parameters(), other.parameters()), 0.0)
}

///|
test "a schedule advances per epoch through the sliced driver" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(42)
  let net : &@nn.Module = model
  let optimizer = @optim.SGD::new(net.parameters(), 0.5)
  let opt : &@optim.Optimizer = optimizer
  let plan = @optim.ExponentialLR::new(0.5, gamma=0.9)
  // A curve that already has one entry: the driver appends to it rather than
  // replacing it, and the epoch index still starts at the curve's own length.
  let prior = History::new()
  ignore(prior.append(loss=1.0, metric=0.0))
  // min_delta above any achievable improvement: every epoch "fails to improve",
  // so patience 2 stops the run at epoch three, deterministically.
  let report = fit_early_accum(
    net,
    opt,
    inputs,
    targets,
    epochs=20,
    micro_batch=5,
    patience=2,
    min_delta=1.0e9,
    batch_size=5,
    history=prior,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_true(report.stopped())
  assert_eq(report.epochs_run(), 3)
  // One carried entry plus three new ones, and the carried one is untouched.
  assert_eq(report.history().length(), 4)
  assert_eq(report.history().loss_at(0), 1.0)
  // The epoch index is the curve's length, so resuming a curve also resumes the
  // schedule: with one carried entry the three new epochs are indices 1..3 and
  // the rate left behind is the one for index 3 -- not `rate_at(2)`.
  assert_true(opt.learning_rate() == (plan : &@optim.LrSchedule).rate_at(3))
}

///|
test "the plateau driver forwards its seed, so two seeded runs agree" {
  let (inputs, targets) = accum_dataset()
  let first_model = accum_model(43)
  let second_model = accum_model(43)
  let first : &@nn.Module = first_model
  let second : &@nn.Module = second_model
  let opt_first : &@optim.Optimizer = @optim.SGD::new(first.parameters(), 0.2)
  let opt_second : &@optim.Optimizer = @optim.SGD::new(second.parameters(), 0.2)
  let a = fit_plateau_accum(
    first,
    opt_first,
    inputs,
    targets,
    epochs=4,
    base_rate=0.2,
    micro_batch=5,
    batch_size=5,
    seed=11,
  )
  let b = fit_plateau_accum(
    second,
    opt_second,
    inputs,
    targets,
    epochs=4,
    base_rate=0.2,
    micro_batch=5,
    batch_size=5,
    seed=11,
  )
  assert_eq(a.epochs_run(), 4)
  assert_eq(a.epochs_run(), b.epochs_run())
  assert_eq(a.final_rate(), b.final_rate())
  assert_eq(a.best_loss(), b.best_loss())
  assert_eq(a.history().length(), b.history().length())
  for i in 0..<a.history().length() {
    assert_eq(a.history().loss_at(i), b.history().loss_at(i))
  }
  // Same seed means same weights, not merely the same curve.
  assert_eq(accum_param_gap(first.parameters(), second.parameters()), 0.0)
}
