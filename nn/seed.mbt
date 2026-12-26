///|
/// The seed a layer's **bias** is filled from, given the seed its weight used.
///
/// Why this is not just `seed + 1`:
///
/// `-1` means "do not reproduce" (a fresh stream per construction), and every
/// derived seed is checked against the same sentinel. `seed + 1` in `Int32`
/// wraps at the top of the range: `seed = Int32::max` gives
/// `-2147483648`, which is negative, so the bias fell back to the sentinel and
/// was filled from the *unseeded* stream. Measured before the fix (S198):
/// `Linear::new(2, 2, seed=2147483647)` and `Linear::new(2, 2)` had
/// **bit-identical biases**, while their weights differed — a model whose
/// weight followed the seed and whose bias did not.
///
/// The arithmetic is done in `Int64` for the same reason `conv2d` does its
/// padding arithmetic there (S156): a parameter that the caller chose freely
/// should not be able to wrap into a different meaning. On overflow the
/// derivation wraps to `0`, which is reachable only from `seed = -1` — and `-1`
/// never reaches this branch.
fn bias_seed_of(seed : Int32) -> Int32 {
  if seed < 0 {
    return -1
  }
  let next = seed.to_int64() + 1L
  if next > 2147483647L {
    0
  } else {
    next.to_int()
  }
}
