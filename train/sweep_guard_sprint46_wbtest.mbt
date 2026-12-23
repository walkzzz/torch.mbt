///|
/// S46: the refusal surface of the sweep's anchor and the empty ends of a
/// `RateSweep`.
///
/// `ParameterAnchor` exists so a sweep can put the same starting weights back
/// before every trial. The interesting failures are the ones that would
/// otherwise scatter values into the wrong parameter: a different tensor count,
/// and the same count with a different number of values per tensor. Both must be
/// refused, and the message must say which tensor and how many values disagreed
/// (the same-count case previously reported "covers 2 tensors but the model has
/// 2", which named no mismatch at all).
///
/// `RateSweep` asks "which trial is the winner" without requiring a non-empty
/// sweep: `best` and `best_rate` answer `None` and `best_index` refuses with its
/// own sentence. Ties go to the earlier trial -- the rate the caller listed
/// first -- which is an ordering contract, not an implementation detail.

///|
test "an anchor refuses a different tensor count and a different value count" {
  let small = @nn.Linear::new(2, 2, seed=4601)
  let wide = @nn.Linear::new(2, 3, seed=4602)
  let ms : &@nn.Module = small
  let mw : &@nn.Module = wide
  let params = ms.parameters()
  let start = anchor(params)
  assert_true(start.matches(params))
  let fewer : Array[@tensor.Tensor] = []
  assert_true(!start.matches(fewer))
  assert_true(!start.matches(mw.parameters()))
  let count = try {
    ignore(start.restore(fewer))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    count, "InvalidArgument: anchor covers 2 tensors but the model has 0",
  )
  // Same tensor count (weight + bias) but [2, 2] vs [3, 2] weight: the old
  // sentence would have said "covers 2 tensors but the model has 2". Since S78
  // the sentence names the shape, which is what the check is really about.
  let size = try {
    ignore(start.restore(mw.parameters()))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    size, "InvalidArgument: anchor tensor 0 is [2, 2] but the model is [3, 2]",
  )
}

///|
test "an empty sweep answers none and refuses best_index and trial_at" {
  let empty : RateSweep = { trials: [], }
  assert_eq(empty.length(), 0)
  assert_eq(empty.to_csv(), "rate,epochs_run,train_loss,val_loss,val_accuracy")
  assert_true(empty.best() is None)
  assert_true(empty.best_rate() is None)
  let best = try {
    ignore(empty.best_index())
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(best, "InvalidArgument: best_index called on an empty sweep")
  let trial = try {
    ignore(empty.trial_at(0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(trial, "InvalidArgument: trial 0 is out of range for 0 trials")
}

///|
test "a one-rate sweep still refuses out-of-range trial lookups" {
  let (inputs, targets) = val_dataset(12)
  let model = val_model(4610)
  let m : &@nn.Module = model
  let sweep = sweep_rate(
    m,
    inputs,
    targets,
    [0.2],
    epochs=1,
    every=4,
    patience=10,
    batch_size=4,
  )
  assert_eq(sweep.length(), 1)
  let negative = try {
    ignore(sweep.trial_at(-1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(negative, "InvalidArgument: trial -1 is out of range for 1 trials")
  let past = try {
    ignore(sweep.trial_at(1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(past, "InvalidArgument: trial 1 is out of range for 1 trials")
}

///|
test "ties go to the earlier trial" {
  let tied : RateSweep = {
    trials: [
      {
        rate: 0.1,
        epochs_run: 4,
        train_loss: 0.5,
        val_loss: 0.25,
        val_accuracy: 0.7,
      },
      {
        rate: 0.2,
        epochs_run: 4,
        train_loss: 0.4,
        val_loss: 0.25,
        val_accuracy: 0.8,
      },
      {
        rate: 0.3,
        epochs_run: 4,
        train_loss: 0.3,
        val_loss: 0.3,
        val_accuracy: 0.9,
      },
    ],
  }
  assert_eq(tied.best_index(), 0)
  match tied.best() {
    Some(trial) => assert_eq(trial.rate(), 0.1)
    None => fail("a non-empty sweep has a best trial")
  }
  match tied.best_rate() {
    Some(rate) => assert_eq(rate, 0.1)
    None => fail("a non-empty sweep has a best rate")
  }
}
