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
