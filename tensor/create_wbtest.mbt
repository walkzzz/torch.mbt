///|
/// Statistical sanity checks for the samplers. `randn` now goes through
/// `@numerics.fast_ln`, so this pins the distribution rather than a golden
/// sequence: moment checks catch a systematically wrong logarithm.
test "randn is standard normal" {
  let t = randn([400, 500], seed=12345)
  let n = t.data.length().to_double()
  let mut sum = 0.0
  let mut sum_sq = 0.0
  let mut within_one_sigma = 0
  for v in t.data {
    sum = sum + v
    sum_sq = sum_sq + v * v
    if v.abs() <= 1.0 {
      within_one_sigma = within_one_sigma + 1
    }
  }
  let mean = sum / n
  let variance = sum_sq / n - mean * mean
  assert_true(mean.abs() < 0.01, msg="randn mean = \{mean}")
  assert_true((variance - 1.0).abs() < 0.02, msg="randn variance = \{variance}")
  // ~68.3% of a standard normal lies within one sigma.
  let fraction = within_one_sigma.to_double() / n
  assert_true(
    fraction > 0.66 && fraction < 0.71,
    msg="randn within-1-sigma fraction = \{fraction}",
  )
}

///|
test "rand is uniform on [0, 1)" {
  let t = rand([400, 500], seed=7)
  let n = t.data.length().to_double()
  let mut sum = 0.0
  let mut min = 1.0
  let mut max = 0.0
  for v in t.data {
    sum = sum + v
    if v < min {
      min = v
    }
    if v > max {
      max = v
    }
  }
  let mean = sum / n
  assert_true((mean - 0.5).abs() < 0.01, msg="rand mean = \{mean}")
  assert_true(min >= 0.0 && max < 1.0, msg="rand range = [\{min}, \{max}]")
}

///|
test "seeded samplers are reproducible" {
  let a = randn([64, 64], seed=2024)
  let b = randn([64, 64], seed=2024)
  let c = randn([64, 64], seed=2025)
  for i in 0..<a.data.length() {
    assert_true(a.data[i] == b.data[i])
  }
  let mut differs = false
  for i in 0..<a.data.length() {
    if a.data[i] != c.data[i] {
      differs = true
    }
  }
  assert_true(differs, msg="different seeds produced identical samples")
}
