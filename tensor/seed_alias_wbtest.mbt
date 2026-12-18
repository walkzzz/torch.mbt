///|
/// `seed` is derived with `seed % 100000000`, so the integer space of seeds is
/// not injective: the streams fold every `1e8`. That is a deliberate trade (a
/// fixed-width seed string), but it is observable - two runs numbered a hundred
/// million apart initialise identically - so it is pinned here rather than left
/// to be rediscovered. A negative seed is the third case: it is not entropy, it
/// is the fixed `chacha8` stream, so two calls agree exactly.
fn same_stream(a : Tensor, b : Tensor) -> Bool {
  if a.numel() != b.numel() {
    return false
  }
  for i in 0..<a.data.length() {
    if a.data[i] != b.data[i] {
      return false
    }
  }
  true
}

///|
test "a seed and its mirror one hundred million away draw the same numbers" {
  let low = randn([16], seed=1)
  let high = randn([16], seed=100000001)
  assert_true(same_stream(low, high))
  // The fold is modulo, so the boundary itself maps to zero rather than to a
  // unique stream either.
  let zero = randn([16], seed=0)
  let folded = randn([16], seed=100000000)
  assert_true(same_stream(zero, folded))
}

///|
test "seeds inside the window still separate" {
  let a = randn([16], seed=1)
  let b = randn([16], seed=2)
  assert_false(same_stream(a, b))
  let u = rand([16], seed=7)
  let v = rand([16], seed=8)
  assert_false(same_stream(u, v))
  // And the same seed twice is the reproducibility the API promises.
  assert_true(same_stream(a, randn([16], seed=1)))
}

///|
test "a negative seed is a fixed stream, not entropy" {
  let first = randn([16])
  let second = randn([16])
  assert_true(same_stream(first, second))
  // It is also not the same stream as any small non-negative seed.
  assert_false(same_stream(first, randn([16], seed=0)))
  let u1 = rand([16])
  let u2 = rand([16])
  assert_true(same_stream(u1, u2))
}

///|
test "uniform draws stay inside the half-open unit interval" {
  let u = rand([256], seed=99)
  for v in u.data {
    assert_true(v >= 0.0)
    assert_true(v < 1.0)
  }
}
