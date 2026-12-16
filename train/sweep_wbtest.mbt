///|
/// The sweep tries every rate from the same starting weights and keeps the
/// caller's ordering, so a row difference is the rate and nothing else.
test "a sweep runs each rate from one starting point" {
  let (inputs, targets) = val_dataset(64)
  let model = val_model(780)
  let m : &@nn.Module = model
  let before = anchor(m.parameters())
  let sweep = sweep_rate(
    m,
    inputs,
    targets,
    [0.05, 0.5],
    epochs=6,
    every=4,
    patience=10,
    batch_size=8,
  )
  assert_eq(sweep.length(), 2)
  assert_eq(sweep.trial_at(0).rate(), 0.05)
  assert_eq(sweep.trial_at(1).rate(), 0.5)
  assert_eq(sweep.trial_at(0).epochs_run(), 6)
  assert_true(sweep.trial_at(0).val_loss() > 0.0)
  // The larger rate fits this dataset further in six epochs.
  assert_true(sweep.trial_at(1).val_loss() < sweep.trial_at(0).val_loss())
  // Parameters are put back when the sweep ends, so a second sweep from the same
  // anchor is identical to the first.
  assert_true(before.matches(m.parameters()))
  assert_true(before.numel() == anchor(m.parameters()).numel())
  let again = sweep_rate(
    m,
    inputs,
    targets,
    [0.05, 0.5],
    epochs=6,
    every=4,
    patience=10,
    batch_size=8,
  )
  assert_true(again.trial_at(1).val_loss() == sweep.trial_at(1).val_loss())
}

///|
/// The winner is the lowest validation loss, and the CSV keeps every rate.
test "the sweep names the rate with the lowest validation loss" {
  let (inputs, targets) = val_dataset(48)
  let model = val_model(782)
  let m : &@nn.Module = model
  let sweep = sweep_rate(
    m,
    inputs,
    targets,
    [0.3, 0.05, 0.5],
    epochs=4,
    every=4,
    patience=10,
    batch_size=8,
  )
  assert_eq(sweep.length(), 3)
  let best = sweep.best_index()
  let mut lowest = 0
  for i in 1..<sweep.length() {
    if sweep.trial_at(i).val_loss() < sweep.trial_at(lowest).val_loss() {
      lowest = i
    }
  }
  assert_eq(best, lowest)
  match sweep.best_rate() {
    Some(rate) => assert_eq(rate, sweep.trial_at(lowest).rate())
    None => fail("a non-empty sweep has a best rate")
  }
  let lines = sweep.to_csv().split("\n").collect()
  assert_eq(lines.length(), 4)
  assert_eq(
    lines[0].to_owned(),
    "rate,epochs_run,train_loss,val_loss,val_accuracy",
  )
  assert_true(lines[1].to_owned().has_prefix("0.3,"))
}

///|
/// An empty request is a mistake worth naming rather than a sweep of nothing.
test "a sweep without rates is rejected" {
  let (inputs, targets) = val_dataset(16)
  let model = val_model(784)
  let m : &@nn.Module = model
  let failed = try {
    ignore(sweep_rate(m, inputs, targets, [], epochs=2))
    false
  } catch {
    _ => true
  }
  assert_true(failed)
  // A single-rate sweep is still a sweep: the winner is that rate.
  let one = sweep_rate(
    m,
    inputs,
    targets,
    [0.2],
    epochs=2,
    every=4,
    patience=10,
  )
  assert_eq(one.length(), 1)
  assert_eq(one.best_index(), 0)
  match one.best_rate() {
    Some(rate) => assert_eq(rate, 0.2)
    None => fail("a one-rate sweep has a best rate")
  }
}
