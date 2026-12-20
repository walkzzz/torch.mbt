///|
/// S47: the empty ends of `History` and the non-finite metric guard.
///
/// The record refuses a non-finite loss at the point it arrives, but the metric
/// travels through a separate optional branch: a NaN metric must be refused the
/// same way (it would poison `last_metric` just as a NaN loss poisons
/// `best_index`), and it must be refused before the row is pushed.
///
/// On an empty curve every "last / best" accessor has to answer `None` rather
/// than panic or invent a first row, `improvements` is 0, and when the last row
/// was appended without a metric `last_metric` is `None` even if earlier rows
/// carried one.

///|
test "an empty history answers none everywhere and counts zero improvements" {
  let empty = History::new()
  assert_true(empty.is_empty())
  assert_true(empty.last_loss() is None)
  assert_true(empty.last_metric() is None)
  assert_true(empty.best_index() is None)
  assert_true(empty.best_epoch() is None)
  assert_true(empty.best_loss() is None)
  assert_eq(empty.improvements(), 0)
  assert_true(empty.window_mean_loss(3) is None)
}

///|
test "a non-finite metric is refused before the row is written" {
  let history = History::new()
  ignore(history.append(loss=1.0, metric=0.5))
  let nan = try {
    ignore(history.append(loss=0.5, metric=0.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(nan, "InvalidArgument: history metric must be finite, got NaN")
  let inf = try {
    ignore(history.append(loss=0.5, metric=1.0e308 * 1.0e10))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(inf, "InvalidArgument: history metric must be finite, got Infinity")
  // Nothing was appended by the two refused calls.
  assert_eq(history.length(), 1)
  assert_true(history.metric_at(0).unwrap() == 0.5)
  assert_true(history.last_metric().unwrap() == 0.5)
  assert_true(history.last_loss().unwrap() == 1.0)
}

///|
test "the last metric is none when the last row carried none" {
  let history = History::new()
  ignore(history.append(loss=1.0, metric=0.25))
  ignore(history.append(loss=0.75))
  assert_eq(history.length(), 2)
  assert_true(history.metric_at(0).unwrap() == 0.25)
  assert_true(history.metric_at(1) is None)
  assert_true(history.last_metric() is None)
  assert_true(history.last_loss().unwrap() == 0.75)
}
