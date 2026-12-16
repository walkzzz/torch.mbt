///|
/// Overwrites both tensors so a later epoch looks like a different model.
fn set_pair(w : @tensor.Tensor, b : @tensor.Tensor, value : Double) -> Unit {
  for i in 0..<w.numel() {
    w.data[i] = value
  }
  for i in 0..<b.numel() {
    b.data[i] = value
  }
}

///|
/// Two tensors the tests can move by hand: a `[2]` and a `[1, 2]`, so the
/// snapshot has to track per-tensor sizes rather than one flat length.
fn best_pair() -> (@tensor.Tensor, @tensor.Tensor) raise {
  let w = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let b = @tensor.Tensor::from_data([0.5, 0.5], [1, 2])
  (w, b)
}

///|
test "the best epoch keeps its weights and a worse epoch does not" {
  let keeper = BestWeights::new()
  let (w, b) = best_pair()
  assert_eq(keeper.have_best(), false)
  assert_eq(keeper.best_epoch(), -1)
  // Epoch 0 at loss 2.0: recorded.
  assert_true(keeper.update(2.0, [w, b]))
  assert_eq(keeper.best_epoch(), 0)
  // Move the weights, then report a worse loss: the snapshot must stay put.
  set_pair(w, b, 9.0)
  assert_false(keeper.update(2.5, [w, b]))
  assert_eq(keeper.best_epoch(), 0)
  // A better loss at epoch 2 is captured.
  assert_true(keeper.update(1.5, [w, b]))
  assert_eq(keeper.best_epoch(), 2)
  assert_eq(keeper.seen(), 3)
  assert_true(keeper.best_loss() == 1.5)
  // Restoring brings back the 9.0 values that earned 1.5.
  set_pair(w, b, 0.0)
  keeper.restore([w, b])
  assert_eq(w.data, [9.0, 9.0])
  assert_eq(b.data, [9.0, 9.0])
}

///|
test "an equal loss is not an improvement" {
  let keeper = BestWeights::new()
  let (w, b) = best_pair()
  ignore(keeper.update(1.0, [w, b]))
  set_pair(w, b, 3.0)
  // Ties keep the earlier epoch: preferring the later one would make `best_epoch`
  // depend on how many ties happened, which is not information anyone wants.
  assert_false(keeper.update(1.0, [w, b]))
  assert_eq(keeper.best_epoch(), 0)
  keeper.restore([w, b])
  assert_eq(w.data, [1.0, 2.0])
}

///|
test "restoring before any update is refused" {
  let keeper = BestWeights::new()
  let (w, b) = best_pair()
  let refused = try {
    keeper.restore([w, b])
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(refused)
}

///|
test "restoring into a different model is refused" {
  let keeper = BestWeights::new()
  let (w, b) = best_pair()
  ignore(keeper.update(1.0, [w, b]))
  // One tensor instead of two.
  let single = try {
    keeper.restore([w])
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(single)
  // Right count, wrong element count.
  let wrong_size = try {
    keeper.restore([@tensor.zeros([3]), b])
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(wrong_size)
}

///|
test "best weights pair with early stopping" {
  // The end-to-end shape of the two pieces: a run that stops on a plateau and
  // then recovers the model from before the plateau.
  let stop = EarlyStopping::new(patience=2)
  let keeper = BestWeights::new()
  let (w, b) = best_pair()
  let losses : Array[Double] = [2.0, 1.2, 1.0, 1.05, 1.2]
  let mut stopped_at = -1
  for i, loss in losses {
    ignore(keeper.update(loss, [w, b]))
    if stop.update(loss) {
      stopped_at = i
      break
    }
  }
  assert_eq(stopped_at, 4)
  // The best epoch was 2 (loss 1.0); the loop ended on 1.2.
  assert_eq(keeper.best_epoch(), 2)
  assert_true(keeper.best_loss() == 1.0)
  w.data[0] = 42.0
  w.data[1] = 42.0
  keeper.restore([w, b])
  // The snapshot is the state at the update for epoch 2, which is [1.0, 2.0].
  assert_eq(w.data, [1.0, 2.0])
}
