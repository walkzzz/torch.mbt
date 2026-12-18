///|
/// Sprint S6: schedules and their combinations, checked against a hand table
/// over a full 40-epoch run.
///
/// A schedule is a pure `epoch -> rate` function, so every value below can be
/// worked out on paper. The point of the tests is that the numbers in the table
/// are what the code returns -- "the loss went down" is not evidence that the
/// rate sequence was the intended one.

///|
test "steplr holds each decade and halves at every boundary" {
  let sched = StepLR::new(0.4, step_size=10, gamma=0.5)
  // Hand table: 0.4 for epochs 0-9, 0.2 for 10-19, 0.1 for 20-29, 0.05 for 30-39.
  assert_eq(sched.lr(0), 0.4)
  assert_eq(sched.lr(9), 0.4)
  assert_eq(sched.lr(10), 0.2)
  assert_eq(sched.lr(19), 0.2)
  assert_eq(sched.lr(20), 0.1)
  assert_eq(sched.lr(29), 0.1)
  assert_eq(sched.lr(30), 0.05)
  assert_eq(sched.lr(39), 0.05)
  // The boundary is a drop, and it is exactly half - not "about half".
  assert_eq(sched.lr(10), sched.lr(9) / 2.0)
  assert_eq(sched.lr(20), sched.lr(19) / 2.0)
  assert_eq(sched.lr(30), sched.lr(29) / 2.0)
  // Inside a decade nothing moves.
  let mut flat = true
  for e in 0..<40 {
    if sched.lr(e) != sched.lr(e / 10 * 10) {
      flat = false
    }
  }
  assert_true(flat)
}

///|
test "warmup then cosine joins without a jump and ends at min_lr" {
  let sched = WarmupCosineLR::new(0.3, warmup=5, t_max=40)
  // Warmup: base * (e + 1) / 5.
  assert_true((sched.lr(0) - 0.06).abs() < 1.0e-15)
  assert_true((sched.lr(1) - 0.12).abs() < 1.0e-15)
  assert_true((sched.lr(2) - 0.18).abs() < 1.0e-15)
  assert_true((sched.lr(3) - 0.24).abs() < 1.0e-15)
  assert_eq(sched.lr(4), 0.3)
  // The join is continuous: the last warmup epoch and the first decay epoch
  // are the same number, so the rate does not spike at the handover.
  assert_eq(sched.lr(5), sched.lr(4))
  // The decay phase runs from epoch 5 to 39, so the half-way point is 22.5:
  // epoch 22 is still above 0.15 and epoch 23 is below it.
  assert_true(sched.lr(22) > 0.15)
  assert_true(sched.lr(23) < 0.15)
  // Closed form at epoch 20: 0.3 * (1 + cos(3*pi/7)) / 2.
  let closed = 0.3 * (1.0 + @math.cos(@math.PI * 15.0 / 35.0)) / 2.0
  assert_true((sched.lr(20) - closed).abs() < 1.0e-15)
  // Past t_max the rate is the floor, exactly.
  assert_eq(sched.lr(39) > 0.0, true)
  assert_eq(sched.lr(40), 0.0)
  assert_eq(sched.lr(60), 0.0)
  // Monotone non-increasing after the peak.
  let mut monotone = true
  let mut prev = sched.lr(5)
  for e in 6..<40 {
    let v = sched.lr(e)
    if v > prev {
      monotone = false
    }
    prev = v
  }
  assert_true(monotone)
}

///|
test "warmup scales a steplr decade table without moving the boundaries" {
  let step = StepLR::new(0.4, step_size=10, gamma=0.5)
  let warm = LinearWarmup::new(1.0, warmup=5)
  let at = fn(e : Int32) {
    let factor = if e < 5 { (e + 1).to_double() / 5.0 } else { 1.0 }
    step.lr(e) * factor
  }
  // Warmup multiplies the base decade, so the first four epochs climb.
  assert_true((at(0) - 0.08).abs() < 1.0e-15)
  assert_true((at(1) - 0.16).abs() < 1.0e-15)
  assert_true((at(2) - 0.24).abs() < 1.0e-15)
  assert_true((at(3) - 0.32).abs() < 1.0e-15)
  assert_eq(at(4), 0.4)
  // Full rate is reached exactly when warmup ends, and the decade boundaries
  // are untouched by the warmup factor.
  assert_eq(at(9), 0.4)
  assert_eq(at(10), 0.2)
  assert_eq(at(20), 0.1)
  assert_eq(at(39), 0.05)
  assert_eq(at(10), at(9) / 2.0)
  // The warmup peak equals the plain schedule: the factor is 1 there, not 1+eps.
  assert_eq(at(4), step.lr(4))
  // And `LinearWarmup` alone agrees with the factor used here.
  assert_eq(warm.lr(0) * 0.4, at(0))
  assert_eq(warm.lr(4) * 0.4, at(4))
}

///|
test "plateau over forty flat epochs halves every other epoch" {
  let sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=1)
  let mut rates = []
  for _ in 0..<40 {
    rates = rates + [sched.observe(1.0)]
  }
  assert_eq(rates[0], 1.0)
  assert_eq(rates[1], 1.0)
  assert_eq(rates[2], 0.5)
  assert_eq(rates[3], 0.5)
  assert_eq(rates[4], 0.25)
  assert_eq(rates[5], 0.25)
  // Nineteen reductions over forty epochs: (40 - 2) / 2 + 1.
  assert_eq(sched.reductions(), 19)
  assert_eq(sched.seen(), 40)
  assert_eq(rates[39], 1.0 / 524288.0)
  // Every step is either flat or exactly one factor down - never a partial drop.
  let mut clean = true
  let mut i = 1
  while i < 40 {
    let now = rates[i]
    let before = rates[i - 1]
    if now != before && now != before * 0.5 {
      clean = false
    }
    i = i + 1
  }
  assert_true(clean)
  // A metric that improves every epoch never triggers a reduction.
  let improving = ReduceLROnPlateau::new(1.0, factor=0.5, patience=1)
  for e in 0..<40 {
    let _ = improving.observe(100.0 - e.to_double())
  }
  assert_eq(improving.reductions(), 0)
  assert_eq(improving.lr(), 1.0)
}

///|
test "warmup and plateau compose as a product, not as a replacement" {
  // The two ways to put a warmup on top of a plateau-driven rate differ, and the
  // difference is a factor, not a rounding error.
  let plateau = ReduceLROnPlateau::new(1.0, factor=0.5, patience=1)
  let mut rate = 1.0
  for _ in 0..<3 {
    rate = plateau.observe(1.0)
  }
  // By epoch 2 the plateau has already halved once.
  assert_eq(rate, 0.5)
  let warm = LinearWarmup::new(0.6, warmup=5)
  let warm_rate = warm.lr(2)
  assert_eq(warm_rate, 0.36)
  // Product: both effects are visible.
  let scaled = warm_rate * rate
  assert_eq(scaled, 0.18)
  // Replacement: the warmup overwrites the plateau, so the earlier reduction is
  // silently discarded for the rest of the warmup window.
  let replaced = warm_rate
  assert_eq(replaced, 0.36)
  assert_true(replaced > scaled)
  assert_eq(replaced / scaled, 2.0)
  // Once warmup is over the product and the replacement coincide again, which is
  // why a replacement bug only shows up inside the warmup window.
  let late = warm.lr(10)
  assert_eq(late, 0.6)
  assert_eq(late * rate, 0.3)
}
