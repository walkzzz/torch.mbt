///|
/// The sweep, run twice. With `micro_batch` equal to the logical batch there is
/// nothing to accumulate, so the two functions must produce the same table: same
/// winner, same epochs per trial, same losses, same accuracy.
test "a sweep does not care how the batch was cut" {
  let (inputs, targets) = accum_dataset()
  let whole_model = accum_model(31)
  let sliced_model = accum_model(31)
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let rates = [0.05, 0.2, 0.8]
  let a = sweep_rate(
    whole,
    inputs,
    targets,
    rates,
    epochs=6,
    every=4,
    patience=3,
    batch_size=5,
    seed=7,
  )
  let b = sweep_rate_accum(
    sliced,
    inputs,
    targets,
    rates,
    epochs=6,
    micro_batch=5,
    every=4,
    patience=3,
    batch_size=5,
    seed=7,
  )
  assert_eq(a.length(), b.length())
  assert_eq(a.length(), 3)
  for i in 0..<a.length() {
    let x = a.trial_at(i)
    let y = b.trial_at(i)
    assert_eq(x.rate(), y.rate())
    assert_eq(x.epochs_run(), y.epochs_run())
    assert_eq(x.train_loss(), y.train_loss())
    assert_eq(x.val_loss(), y.val_loss())
    assert_eq(x.val_accuracy(), y.val_accuracy())
  }
  assert_eq(a.best_index(), b.best_index())
}

///|
/// The claim that makes the function worth having: narrowing the slices must not
/// change which rate wins. The trials are ranks of the same candidates, and a ranking
/// that flipped with the slice width would mean the sweep was measuring the slicing
/// rather than the rate.
test "the winner survives narrower slices" {
  let (inputs, targets) = accum_dataset()
  let wide_model = accum_model(32)
  let narrow_model = accum_model(32)
  let wide : &@nn.Module = wide_model
  let narrow : &@nn.Module = narrow_model
  let rates = [0.05, 0.2, 0.8]
  let a = sweep_rate_accum(
    wide,
    inputs,
    targets,
    rates,
    epochs=6,
    micro_batch=5,
    every=4,
    patience=3,
    batch_size=5,
    seed=7,
  )
  let b = sweep_rate_accum(
    narrow,
    inputs,
    targets,
    rates,
    epochs=6,
    micro_batch=2,
    every=4,
    patience=3,
    batch_size=5,
    seed=7,
  )
  assert_eq(a.length(), b.length())
  assert_eq(a.best_index(), b.best_index())
  // Same winner, and the losses it was chosen on agree to rounding rather than
  // merely ranking the same way.
  for i in 0..<a.length() {
    let gap = (a.trial_at(i).val_loss() - b.trial_at(i).val_loss()).abs()
    assert_true(gap < 1.0e-5)
  }
}

///|
/// An empty candidate list is a caller error, not an empty table to be misread as
/// "no rate works".
test "a sweep with no candidates is refused" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(33)
  let net : &@nn.Module = model
  let none : Array[Double] = []
  let refused = try {
    ignore(
      sweep_rate_accum(net, inputs, targets, none, epochs=2, micro_batch=2),
    )
    false
  } catch {
    _ => true
  }
  assert_true(refused)
}
