///|
test "percentile uses nearest rank" {
  let sorted = sort_copy([4.0, 1.0, 5.0, 2.0, 3.0])
  assert_true(sorted[0] == 1.0)
  assert_true(sorted[4] == 5.0)
  assert_true(percentile(sorted, 0.0) == 1.0)
  assert_true(percentile(sorted, 20.0) == 1.0)
  assert_true(percentile(sorted, 50.0) == 3.0)
  assert_true(percentile(sorted, 99.0) == 5.0)
  assert_true(percentile(sorted, 100.0) == 5.0)
}

///|
test "summarize reports order statistics and mean" {
  let s = summarize([3.0, 1.0, 2.0])
  assert_true(s.min == 1.0)
  assert_true(s.max == 3.0)
  assert_true(s.p50 == 2.0)
  assert_true(s.mean == 2.0)
}

///|
test "empty sample set degrades to zero instead of raising" {
  let s = summarize([])
  assert_true(s.p50 == 0.0)
  assert_true(s.mean == 0.0)
}

///|
/// S72: the round length has to follow the workload. `graph compilation` rows cost
/// 1-25 us (`mlp graph: verify` is the cheapest), so a fixed five-iteration round
/// timed a few microseconds in total, where one scheduler tick is a 2x error; the
/// same five iterations are already 100 ms on a 20 ms row. These are the four
/// branch shapes the sizing can take.
test "a round is sized to the workload, between the two clamps" {
  // 25 us per call: 20 ms of work is 800 calls, far below the ceiling.
  assert_eq(plan_iterations(25.0, 20000.0, 5, 20000), 800)
  // 1 us per call would ask for 20000 calls, which is exactly the ceiling.
  assert_eq(plan_iterations(1.0, 20000.0, 5, 20000), 20000)
  // Below the ceiling by a hair: 1.02 us asks for 19608 calls.
  assert_eq(plan_iterations(1.02, 20000.0, 5, 20000), 19608)
  // 20 ms per call cannot be shortened; the floor keeps a few samples.
  assert_eq(plan_iterations(20000.0, 20000.0, 5, 20000), 5)
  assert_eq(plan_iterations(4500.0, 20000.0, 5, 20000), 5)
}

///|
/// A calibration call that returns zero, a negative or a NaN cannot size a round,
/// and rounding up to fewer iterations is the only safe direction: the ceiling
/// keeps the round long rather than short.
test "an unusable calibration falls back to the ceiling" {
  assert_eq(plan_iterations(0.0, 20000.0, 5, 20000), 20000)
  assert_eq(plan_iterations(-3.0, 20000.0, 5, 20000), 20000)
  assert_eq(plan_iterations(0.0 / 0.0, 20000.0, 5, 20000), 20000)
  assert_eq(plan_iterations(25.0, 0.0, 5, 20000), 20000)
}
