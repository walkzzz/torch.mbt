///|
/// Initialization policies.
///
/// The bounds are asserted directly and the realized variance is asserted
/// against its closed form with a sample size chosen so that the estimator's own
/// relative error (about 1/√(2n)) is an order of magnitude below the tolerance.
/// That keeps the tests informative without turning them into a coin flip.

///|
fn realized(
  shape : Array[Int32],
  kind~ : Init,
  fan_in~ : Int32,
  fan_out~ : Int32,
  seed~ : Int32,
) -> Array[Double] raise @core.TorchError {
  let t = kind.tensor(shape, fan_in~, fan_out~, requires_grad=false, seed~)
  t.data
}

///|
fn mean_of(xs : Array[Double]) -> Double {
  let mut s = 0.0
  for x in xs {
    s = s + x
  }
  s / xs.length().to_double()
}

///|
fn std_of(xs : Array[Double], mean~ : Double = 0.0) -> Double {
  let mut s = 0.0
  for x in xs {
    let d = x - mean
    s = s + d * d
  }
  (s / xs.length().to_double()).sqrt()
}

///|
fn max_abs(xs : Array[Double]) -> Double {
  let mut m = 0.0
  for x in xs {
    let a = if x < 0.0 { -x } else { x }
    if a > m {
      m = a
    }
  }
  m
}

///|
/// `-1.0` when the policy is not uniform, so a wrong variant shows up as a
/// failed numeric comparison instead of an unreadable `Option` diff.
fn bound_or_negative(kind : Init, fan_in~ : Int32, fan_out~ : Int32) -> Double {
  match kind.uniform_bound(fan_in~, fan_out~) {
    Some(b) => b
    None => -1.0
  }
}

///|
fn std_or_negative(kind : Init, fan_in~ : Int32, fan_out~ : Int32) -> Double {
  match kind.normal_std(fan_in~, fan_out~) {
    Some(s) => s
    None => -1.0
  }
}

///|
test "fan counts fold the shape correctly" {
  let (fi1, fo1) = Init::fans([8, 4])
  inspect(fi1, content="4")
  inspect(fo1, content="8")
  let (fi2, fo2) = Init::fans([8, 3, 3, 3])
  inspect(fi2, content="27")
  inspect(fo2, content="72")
  let (fi3, fo3) = Init::fans([16])
  inspect(fi3, content="16")
  inspect(fo3, content="16")
}

///|
test "the default bound is unchanged from the hard-coded rule" {
  // 1/√fan_in, which is what Linear::new always did. Turning this into an enum
  // must not move any number a user already depends on.
  let (fi, fo) = Init::fans([8, 4])
  inspect(
    bound_or_negative(Init::Default, fan_in=fi, fan_out=fo),
    content="0.5",
  )
  let w = realized([8, 4], kind=Init::Default, fan_in=fi, fan_out=fo, seed=3)
  inspect(max_abs(w) < 0.5, content="true")
  let conv = Conv2d::new(3, 8, 3, seed=4)
  inspect(
    max_abs(conv.weight.data) < 1.0 / 27.0.sqrt() + 1.0e-6,
    content="true",
  )
}

///|
test "xavier uniform lands inside its bound and carries the intended variance" {
  let kind = Init::XavierUniform
  let (fi, fo) = Init::fans([64, 32])
  // √(6/96) = 0.25 exactly: 96 is (32 + 64), a case worth picking because a
  // factor-of-two slip in the fan sum is visible by eye.
  let bound = bound_or_negative(kind, fan_in=fi, fan_out=fo)
  inspect((bound - 0.25).abs() < 1.0e-12, content="true")
  let w = realized([64, 32], kind~, fan_in=fi, fan_out=fo, seed=11)
  inspect(w.length(), content="2048")
  inspect(max_abs(w) <= bound + 1.0e-12, content="true")
  // std of U(-b, b) is b/√3 = 0.14434.
  inspect((std_of(w) - bound / 3.0.sqrt()).abs() < 0.02, content="true")
}

///|
test "xavier normal matches its closed form and is not uniform" {
  let kind = Init::XavierNormal
  let (fi, fo) = Init::fans([64, 32])
  // √(2/96): the same variance as the uniform variant, which is the whole point
  // of the pair -- a test that only checked one of them would miss a drift.
  let std = std_or_negative(kind, fan_in=fi, fan_out=fo)
  inspect((std - (2.0 / 96.0).sqrt()).abs() < 1.0e-12, content="true")
  let w = realized([64, 32], kind~, fan_in=fi, fan_out=fo, seed=12)
  inspect((std_of(w, mean=mean_of(w)) - std).abs() < 0.02, content="true")
  // A normal draw goes past 1.5σ sometimes; assert that it does, so this cannot
  // silently devolve into the uniform policy.
  inspect(max_abs(w) > std * 1.5, content="true")
  inspect(bound_or_negative(kind, fan_in=fi, fan_out=fo), content="-1")
}

///|
test "kaiming applies the gain and the root-three factor once" {
  let (fi, fo) = Init::fans([64, 32])
  let kind = Init::KaimingUniform(2.0)
  // 2·√(6/32) = 0.86603. Doubling the gain doubles the bound; writing it as
  // gain·√(6/fan_in) rather than √(6·gain/fan_in) is what this pins down.
  let bound = bound_or_negative(kind, fan_in=fi, fan_out=fo)
  inspect((bound - 2.0 * (6.0 / 32.0).sqrt()).abs() < 1.0e-12, content="true")
  let w = realized([64, 32], kind~, fan_in=fi, fan_out=fo, seed=13)
  inspect(max_abs(w) <= bound + 1.0e-12, content="true")
  inspect((std_of(w) - bound / 3.0.sqrt()).abs() < 0.02, content="true")
  // The ReLU preset carries gain √2, not 1.
  let preset = bound_or_negative(Init::kaiming_uniform(), fan_in=fi, fan_out=fo)
  inspect((preset - 0.6123724356957946).abs() < 1.0e-12, content="true")
}

///|
test "normal takes its mean from the policy" {
  let kind = Init::normal(mean=1.5, std=0.1)
  let w = realized([64, 32], kind~, fan_in=32, fan_out=64, seed=14)
  let m = mean_of(w)
  inspect((m - 1.5).abs() < 0.02, content="true")
  inspect((std_of(w, mean=m) - 0.1).abs() < 0.01, content="true")
}

///|
test "zeros produces exact zeros that still carry the flag" {
  let t = Init::zeros().tensor(
    [4, 3],
    fan_in=3,
    fan_out=4,
    requires_grad=true,
    seed=1,
  )
  inspect(t.shape[0], content="4")
  inspect(t.shape[1], content="3")
  inspect(t.requires_grad, content="true")
  inspect(max_abs(t.data), content="0")
  inspect(Init::zeros().describe(), content="zeros")
}

///|
test "the same seed rebuilds the same parameters" {
  let a = Linear::new(8, 4, seed=99, init=Init::xavier_uniform())
  let b = Linear::new(8, 4, seed=99, init=Init::xavier_uniform())
  let c = Linear::new(8, 4, seed=100, init=Init::xavier_uniform())
  let mut same = true
  let mut differs = false
  for i, v in a.weight().data {
    if v != b.weight().data[i] {
      same = false
    }
    if v != c.weight().data[i] {
      differs = true
    }
  }
  inspect(same, content="true")
  inspect(differs, content="true")
}

///|
test "policies describe themselves" {
  inspect(Init::Default.describe(), content="default")
  inspect(Init::xavier_normal().describe(), content="xavier_normal")
  inspect(
    Init::normal(mean=0.0, std=0.5).describe(),
    content="normal(mean=0, std=0.5)",
  )
}
