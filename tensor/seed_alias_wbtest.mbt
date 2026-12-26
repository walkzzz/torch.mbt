///|
/// The seed is written as a decimal string and padded to a fixed 32 bytes, so the
/// ChaCha8 key width never depends on the value. S192 found that the string used
/// to be built from `seed % 100000000` first: the fold bought nothing (the padding
/// already fixed the width) and cost injectivity -- `seed=1` and `seed=100000001`
/// drew byte-identical streams. The fold is gone; this file pins the property it
/// was supposed to buy instead of the collision it caused, and keeps the negative
/// case, which is a separate contract: a negative seed is not entropy, it is the
/// fixed `chacha8` stream, so two calls agree exactly.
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
/// The whole `Int32` is the key now, so nothing folds: a seed and the value one
/// hundred million away must differ, and so must the pair that used to collapse to
/// zero (`0` and `1e8`). Before S192 both of these were equal.
test "a seed and its neighbour one hundred million away draw different numbers" {
  let low = randn([16], seed=1)
  let high = randn([16], seed=100000001)
  assert_false(
    same_stream(low, high),
    msg="1 and 100000001 still share a stream",
  )
  let zero = randn([16], seed=0)
  let near = randn([16], seed=100000000)
  assert_false(
    same_stream(zero, near),
    msg="0 and 100000000 still share a stream",
  )
}

///|
/// The width the fold was protecting: the widest seed (`Int32::max`, 10 digits)
/// still leaves room for the padding, and the extremes separate from each other.
test "the widest seed still fits the 32-byte key" {
  let top = rand([8], seed=2147483647)
  let next = rand([8], seed=2147483646)
  assert_false(same_stream(top, next))
  assert_true(same_stream(top, rand([8], seed=2147483647)))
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
