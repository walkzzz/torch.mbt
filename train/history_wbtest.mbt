///|
test "rows are appended in order and carry their own epoch" {
  let history = History::new()
  assert_true(history.is_empty())
  assert_eq(history.append(loss=1.5), 0)
  assert_eq(history.append(loss=1.0), 1)
  assert_eq(history.append(loss=0.5), 2)
  assert_eq(history.length(), 3)
  assert_eq(history.epoch_at(0), 0)
  assert_eq(history.epoch_at(2), 2)
  assert_true(history.loss_at(1) == 1.0)
  assert_true(history.last_loss().unwrap() == 0.5)
}

///|
test "bad indices are refused, not clamped" {
  let history = History::new()
  ignore(history.append(loss=1.0))
  let too_far = try {
    ignore(history.loss_at(1))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(too_far)
  let negative = try {
    ignore(history.epoch_at(-1))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(negative)
}

///|
test "the best epoch is the first row to reach the best loss" {
  let empty = History::new()
  assert_true(empty.best_index() is None)
  ignore(empty.append(loss=2.0))
  ignore(empty.append(loss=1.0))
  ignore(empty.append(loss=1.0))
  ignore(empty.append(loss=3.0))
  assert_eq(empty.best_index().unwrap(), 1)
  assert_eq(empty.best_epoch().unwrap(), 1)
  assert_true(empty.best_loss().unwrap() == 1.0)
  // One baseline plus the single improvement at epoch 1.
  assert_eq(empty.improvements(), 2)
}

///|
test "metrics are optional per row" {
  let history = History::new()
  ignore(history.append(loss=1.0))
  ignore(history.append(loss=0.8, metric=0.25))
  assert_true(history.metric_at(0) is None)
  assert_true(history.metric_at(1).unwrap() == 0.25)
  assert_true(history.last_metric().unwrap() == 0.25)
  // A missing metric does not hide a missing row.
  let out_of_range = try {
    ignore(history.metric_at(2))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(out_of_range)
}

///|
test "the csv keeps a parseable shape with and without metrics" {
  let empty = History::new()
  assert_eq(empty.to_csv(), "epoch,loss,metric")
  ignore(empty.append(loss=2.0, metric=0.5))
  ignore(empty.append(loss=1.0))
  let lines = empty.to_csv().split("\n").to_array()
  assert_eq(lines.length(), 3)
  assert_eq(lines[0].to_owned(), "epoch,loss,metric")
  assert_eq(lines[1].to_owned(), "0,2,0.5")
  // The metric field stays present but empty, so columns do not shift.
  assert_eq(lines[2].to_owned(), "1,1,")
}

///|
test "the trailing window averages only what it covers" {
  let history = History::new()
  assert_true(history.window_mean_loss(2) is None)
  ignore(history.append(loss=4.0))
  ignore(history.append(loss=2.0))
  ignore(history.append(loss=0.0))
  // Window larger than the record falls back to the whole record.
  assert_true(history.window_mean_loss(10).unwrap() == 2.0)
  assert_true(history.window_mean_loss(2).unwrap() == 1.0)
  let bad = try {
    ignore(history.window_mean_loss(0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad)
}

///|
test "non-finite losses are refused before they poison the record" {
  let history = History::new()
  ignore(history.append(loss=1.0))
  let nan = try {
    ignore(history.append(loss=0.0 / 0.0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(nan)
  let inf = try {
    ignore(history.append(loss=1.0e308 * 1.0e10))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(inf)
  // Nothing was written, so the best epoch is still the only real one.
  assert_eq(history.length(), 1)
  assert_eq(history.best_index().unwrap(), 0)
}

///|
test "reset makes the record reusable" {
  let history = History::new()
  ignore(history.append(loss=1.0))
  history.reset()
  assert_true(history.is_empty())
  assert_true(history.best_loss() is None)
  // Epoch numbering restarts with the record.
  assert_eq(history.append(loss=9.0), 0)
}
