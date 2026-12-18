///|
/// The formatting helpers are the part of the benchmark that can be wrong on its
/// own: a ratio printed without a denominator, or a rate that divides by an
/// unmeasured zero, would make the number table look fine and mean nothing.

///|
test "ratios divide by their own denominator" {
  let r : BundleBenchReport = {
    eager_ms: 2.0,
    plain_ms: 4.0,
    bundle_ms: 3.0,
    elements: 100,
  }
  inspect(r.bundle_ratio(), content="1.5")
  inspect(r.plain_ratio(), content="0.75")
  let same : BundleBenchReport = {
    eager_ms: 0.5,
    plain_ms: 0.5,
    bundle_ms: 0.5,
    elements: 100,
  }
  inspect(same.bundle_ratio(), content="1")
  let free : BundleBenchReport = {
    eager_ms: 0.0,
    plain_ms: 0.0,
    bundle_ms: 1.0,
    elements: 100,
  }
  // A zero denominator must not produce infinity in a table a human reads.
  inspect(free.bundle_ratio(), content="0")
  inspect(free.plain_ratio(), content="0")
}

///|
test "ms keeps four decimals below one and two above" {
  inspect(format_ms(0.000123), content="0.0001")
  inspect(format_ms(0.25), content="0.25")
  inspect(format_ms(12.345), content="12.35")
}

///|
test "ratio string carries the x and two decimals" {
  inspect(format_ratio(1.0), content="1x")
  inspect(format_ratio(0.5), content="0.5x")
  inspect(format_ratio(1.234), content="1.23x")
}

///|
test "rate is million elements per second, and zero cost is not infinity" {
  // 1000 elements in 1 ms is 1e6 elements/s.
  inspect(format_rate(1000, 1.0), content="1")
  inspect(format_rate(2000, 1.0), content="2")
  inspect(format_rate(1000, 0.0), content="0")
}
