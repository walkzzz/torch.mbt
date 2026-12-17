///|
/// The initialiser decides the first step of every run, and its two output
/// surfaces -- the closed-form bound and the tensor actually filled -- have to
/// agree. The old tests checked a couple of closed forms; `kaiming_normal`, the
/// `normal` policy and the zero fan-in guard had never been exercised at all.
fn stats(data : Array[Double]) -> (Double, Double) {
  let mut sum = 0.0
  for v in data {
    sum = sum + v
  }
  let mean = sum / data.length().to_double()
  let mut acc = 0.0
  for v in data {
    let d = v - mean
    acc = acc + d * d
  }
  (mean, (acc / data.length().to_double()).sqrt())
}

///|
test "kaiming normal draws a normal with the advertised spread" {
  // The bare constructor carries the ReLU gain sqrt(2), so with fan_in 2 the
  // standard deviation is sqrt(2) -- not 1.
  let policy = Init::kaiming_normal()
  let announced = policy.normal_std(fan_in=2, fan_out=64).unwrap()
  assert_true((announced - relu_gain).abs() < 1.0e-12)
  assert_eq(policy.uniform_bound(fan_in=2, fan_out=64), None)
  let t = policy.tensor([64, 2], fan_in=2, fan_out=64, seed=7)
  assert_eq(t.shape, [64, 2])
  let (mean, std) = stats(t.data)
  assert_true(mean.abs() < 0.2)
  // 128 samples, so the sample std lands within a few percent of sqrt(2).
  assert_true((std - relu_gain).abs() < 0.25)
  // A normal draw is not the zero tensor: the fallback branch would give a std
  // of exactly 0 and train nothing at all.
  assert_true(std > 0.7)
}

///|
test "the normal policy keeps its mean and its standard deviation" {
  let policy = Init::normal(mean=3.0, std=0.5)
  assert_eq(policy.normal_std(fan_in=4, fan_out=4), Some(0.5))
  assert_eq(policy.uniform_bound(fan_in=4, fan_out=4), None)
  let t = policy.tensor([256], fan_in=4, fan_out=4, seed=11)
  let (mean, std) = stats(t.data)
  assert_true((mean - 3.0).abs() < 0.15)
  assert_true((std - 0.5).abs() < 0.1)
}

///|
test "zeros writes nothing and keeps the gradient flag it was given" {
  let policy = Init::zeros()
  let t = policy.tensor([3, 4], fan_in=3, fan_out=4, requires_grad=false)
  for v in t.data {
    assert_eq(v, 0.0)
  }
  assert_true(!t.requires_grad)
  assert_eq(policy.uniform_bound(fan_in=3, fan_out=4), None)
  assert_eq(policy.normal_std(fan_in=3, fan_out=4), None)
}

///|
test "a zero fan-in falls back to a unit bound rather than dividing by zero" {
  // inv_sqrt(0) is 1, so a shape that reports no fan-in still yields a finite
  // bound: a zero-width draw would make the layer dead from the first step.
  let policy : Init = Default
  assert_eq(policy.uniform_bound(fan_in=0, fan_out=8), Some(1.0))
  let t = policy.tensor([32], fan_in=0, fan_out=8, seed=3)
  for v in t.data {
    assert_true(v >= -1.0 && v <= 1.0)
  }
  // A real fan-in is the reciprocal square root, not the fallback.
  assert_true(
    (policy.uniform_bound(fan_in=4, fan_out=4).unwrap() - 0.5).abs() < 1.0e-12,
  )
}

///|
test "the closed forms follow xavier and kaiming gain" {
  let xavier_uniform = Init::xavier_uniform().uniform_bound(
    fan_in=3,
    fan_out=12,
  )
  assert_true((xavier_uniform.unwrap() - (6.0 / 15.0).sqrt()).abs() < 1.0e-12)
  let xavier_normal = Init::xavier_normal().normal_std(fan_in=3, fan_out=12)
  assert_true((xavier_normal.unwrap() - (2.0 / 15.0).sqrt()).abs() < 1.0e-12)
  // A gain scales the uniform bound linearly: 0.5 * sqrt(6 / 3).
  let kaiming = Init::KaimingUniform(0.5)
  assert_true(
    (kaiming.uniform_bound(fan_in=3, fan_out=6).unwrap() -
    0.5 * 6.0.sqrt() * (1.0 / 3.0.sqrt())).abs() <
    1.0e-12,
  )
}

///|
test "every policy names itself once" {
  let names : Array[String] = [
    (Default : Init).describe(),
    Init::xavier_uniform().describe(),
    Init::xavier_normal().describe(),
    Init::KaimingUniform(2.0).describe(),
    Init::kaiming_normal().describe(),
    Init::normal(mean=0.5, std=0.25).describe(),
    Init::zeros().describe(),
  ]
  assert_eq(names, [
    "default", "xavier_uniform", "xavier_normal", "kaiming_uniform(gain=2)", "kaiming_normal(gain=1.4142135623730951)",
    "normal(mean=0.5, std=0.25)", "zeros",
  ])
}
