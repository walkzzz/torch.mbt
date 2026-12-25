///|
/// S63: the corners of the training layer that no run reaches by accident.
///
/// Four guards share one property: each protects a path that a well-formed
/// training script never takes, so none of them shows up in a normal epoch.
///   * `batches_per_epoch` on a negative row count (a caller who subtracted too
///     much) -- versus zero rows, which is legal and must stay zero.
///   * `accuracy` on a label that is integral but wider than `Int32`: the
///     integrality check alone would let `3e9` convert to garbage and compare as a
///     class, which is a silently wrong score rather than an error.
///   * `sweep_rate_accum` without `seed`: the unseeded branch must still be
///     repeatable (the batch order falls back to the default seed) and must still
///     hand the anchor parameters back.
///   * `BestWeights::restore` against a parameter of a different *rank* with the
///     same element count: the `[2, 3]` vs `[3, 2]` case is covered by
///     `snapshot_shape_sprint78_wbtest.mbt`; `[2, 2]` vs `[4]` leaves `same_dims`
///     through its length check instead of its element loop.

///|
test "batches_per_epoch refuses a negative row count and stays zero for zero rows" {
  let msg = try {
    ignore(batches_per_epoch(-1, batch_size=2))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "InvalidArgument: batches_per_epoch: n must be non-negative")
  // Zero rows is not a negative count: it is an empty epoch, zero batches.
  assert_eq(batches_per_epoch(0, batch_size=2), 0)
  assert_eq(batches_per_epoch(0, batch_size=2, drop_last=true), 0)
  // And the predicted count matches the list the training loop actually walks.
  for n in [0, 1, 2, 3, 5, 9] {
    assert_eq(
      epoch_batches(n, batch_size=2).length(),
      batches_per_epoch(n, batch_size=2),
    )
    assert_eq(
      epoch_batches(n, batch_size=2, drop_last=true).length(),
      batches_per_epoch(n, batch_size=2, drop_last=true),
    )
  }
}

///|
test "accuracy refuses a class label above the Int32 range before converting it" {
  // I64 on purpose: `DType` has no F64, and the default `from_data` dtype is F32,
  // where `Int32` max itself rounds up to 2147483648.0 so the boundary below
  // would be untestable. I64 keeps the exact integer value.
  let big = @tensor.Tensor::from_data(
    [3000000000.0],
    [1],
    dtype=@core.DType::I64,
  )
  let msg = try {
    ignore(accuracy([0], big))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(msg.has_prefix("IndexOutOfBounds: accuracy target class "))
  assert_true(msg.has_suffix(" is above the Int32 range"))
  // The bound itself is not above the bound: `Int32` max still matches.
  let top = @tensor.Tensor::from_data(
    [2147483647.0],
    [1],
    dtype=@core.DType::I64,
  )
  assert_eq(accuracy([2147483647], top), 1.0)
  // One past it is refused, so the check is on the value and not on `3e9` alone.
  let over = @tensor.Tensor::from_data(
    [2147483648.0],
    [1],
    dtype=@core.DType::I64,
  )
  let msg2 = try {
    ignore(accuracy([0], over))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(msg2.has_suffix(" is above the Int32 range"))
}

///|
test "a seedless accumulated sweep is repeatable and hands the anchor back" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(63)
  let net : &@nn.Module = model
  let rates = [0.05, 0.2]
  let anchor : Array[@tensor.Tensor] = []
  for p in net.parameters() {
    anchor.push(@tensor.Tensor::from_data(p.data, p.shape))
  }
  // No `seed`: this is the branch the seeded sweep never enters.
  let a = sweep_rate_accum(
    net,
    inputs,
    targets,
    rates,
    epochs=3,
    micro_batch=2,
    every=2,
    batch_size=5,
  )
  assert_eq(accum_param_gap(net.parameters(), anchor), 0.0)
  let b = sweep_rate_accum(
    net,
    inputs,
    targets,
    rates,
    epochs=3,
    micro_batch=2,
    every=2,
    batch_size=5,
  )
  assert_eq(accum_param_gap(net.parameters(), anchor), 0.0)
  assert_eq(a.length(), rates.length())
  assert_eq(b.length(), rates.length())
  for i in 0..<a.length() {
    let x = a.trial_at(i)
    let y = b.trial_at(i)
    assert_eq(x.rate(), rates[i])
    assert_eq(x.epochs_run(), y.epochs_run())
    assert_eq(x.train_loss(), y.train_loss())
    assert_eq(x.val_loss(), y.val_loss())
    assert_eq(x.val_accuracy(), y.val_accuracy())
  }
}

///|
test "a snapshot refuses a parameter of another rank with the same element count" {
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let best = BestWeights::new()
  assert_true(best.update(0.5, [w]))
  let flat = @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0], [4])
  let msg = try {
    ignore(best.restore([flat]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: best snapshot tensor 0 is [2, 2] but the parameter is [4]",
  )
  // The refusal comes before the scatter: the flat parameter is still zeros.
  for i in 0..<4 {
    assert_eq(flat.data[i], 0.0)
  }
}
