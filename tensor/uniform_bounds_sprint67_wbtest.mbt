///|
/// S67: the bounds of `uniform` are a caller parameter, and the sampler can only
/// honour `low < high`.
///
/// A reversed range used to reach `@random.Rand::double`, whose precondition is
/// `min < max`, so `uniform([2], 3.0, 1.0)` ended the process with `PanicError`
/// (`0xc0000409`) instead of raising. Two neighbouring inputs failed the same
/// way: a non-finite bound and `low == high`, which the generator also rejects
/// even though "sample from a one-point range" has an obvious answer -- the point
/// itself, which is what PyTorch returns for `uniform_(c, c)`.
///
/// The rule this pins: an unhonourable range is `InvalidArgument` naming both
/// bounds, finiteness is checked before ordering (a NaN bound is non-finite
/// whichever side it sits on), `low == high` fills a constant, and a legal range
/// still draws exactly what `rand` draws from the same seed.

///|
test "uniform refuses a reversed range instead of aborting the process" {
  let reversed = try {
    ignore(uniform([2], 3.0, 1.0, seed=1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    reversed, "InvalidArgument: uniform expects low <= high, got low=3, high=1",
  )
  // A reversed range is refused before the empty-shape shortcut: the arguments
  // are wrong whether or not anyone is listening for samples.
  let empty = try {
    ignore(uniform([0], 5.0, 0.0, seed=1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    empty, "InvalidArgument: uniform expects low <= high, got low=5, high=0",
  )
}

///|
test "uniform refuses non-finite bounds, and finiteness is judged first" {
  let nan_low = try {
    ignore(uniform([2], 0.0 / 0.0, 1.0, seed=1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    nan_low, "InvalidArgument: uniform expects finite bounds, got low=NaN, high=1",
  )
  let inf_high = try {
    ignore(uniform([2], 0.0, 1.0 / 0.0, seed=1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    inf_high, "InvalidArgument: uniform expects finite bounds, got low=0, high=Infinity",
  )
  // `low > high` is false when both sides are infinite, so ordering alone would
  // let `[Infinity, Infinity]` through: the finite check has to come first.
  let both_inf = try {
    ignore(uniform([2], 1.0 / 0.0, 1.0 / 0.0, seed=1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    both_inf, "InvalidArgument: uniform expects finite bounds, got low=Infinity, high=Infinity",
  )
  let neg_inf = try {
    ignore(uniform([2], 0.0 - 1.0 / 0.0, 1.0, seed=1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    neg_inf, "InvalidArgument: uniform expects finite bounds, got low=-Infinity, high=1",
  )
}

///|
test "uniform with low == high is a constant, and costs no random draws" {
  let flat = uniform([3], 2.5, 2.5, seed=1)
  assert_eq(flat.shape, [3])
  for i in 0..<3 {
    assert_eq(flat.data[i], 2.5)
  }
  // Nothing drawn: the empty case and the constant case share the same shortcut,
  // so a constant request on an empty shape is still a legal empty tensor.
  let empty = uniform([0], -4.0, -4.0, seed=1)
  assert_eq(empty.numel(), 0)
  // dtype is honoured on the constant path too, not just on the sampled one.
  let half = uniform([2], 0.25, 0.25, dtype=@core.F16, seed=1)
  assert_true(half.dtype == @core.F16)
  assert_eq(half.data[0], 0.25)
}

///|
test "a legal range still draws from the same generator rand draws from" {
  // `uniform(0, 1)` and `rand` are the same request, so they must be bit-identical.
  let drawn = uniform([6], 0.0, 1.0, seed=7)
  let same = rand([6], seed=7)
  for i in 0..<6 {
    assert_eq(drawn.data[i], same.data[i])
  }
  // A shifted range stays inside its own half-open interval, and repeats for the
  // same seed: the bounds are the only thing the caller changed.
  let scaled = uniform([6], 2.0, 4.0, seed=7)
  let again = uniform([6], 2.0, 4.0, seed=7)
  for i in 0..<6 {
    assert_true(scaled.data[i] >= 2.0 && scaled.data[i] < 4.0)
    assert_eq(scaled.data[i], again.data[i])
  }
}

///|
test "uniform takes the device its siblings take" {
  let moved = uniform([2], 0.0, 1.0, device=@core.WASM, seed=1)
  assert_true(moved.device == @core.WASM)
  assert_eq(moved.shape, [2])
}
