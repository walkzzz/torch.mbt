///|
/// Warmup schedules.
///
/// These are checked against exact arithmetic rather than a shape: `warmup = 4`
/// makes `base/4`, `base/2`, `3*base/4` and `base` the only four rates in the
/// ramp, and the cosine branch must return exactly `base` at the join and
/// exactly `min_lr` at `t_max`.

///|
test "linear warmup ramps by exactly one step per epoch" {
  let s = LinearWarmup::new(0.4, warmup=4)
  assert_true((s.lr(0) - 0.1).abs() < 1.0e-15)
  assert_true((s.lr(1) - 0.2).abs() < 1.0e-15)
  assert_true((s.lr(2) - 0.3).abs() < 1.0e-15)
  assert_true((s.lr(3) - 0.4).abs() < 1.0e-15)
  // Plateau, not a decay: a warmup that fell back after the ramp would defeat
  // the point of having a separate schedule.
  assert_true((s.lr(4) - 0.4).abs() < 1.0e-15)
  assert_true((s.lr(1000) - 0.4).abs() < 1.0e-15)
  // Epoch 0 is the first step of the ramp, not zero.
  assert_true(s.lr(0) > 0.0)
}

///|
test "warmup cosine starts small, peaks at the join and lands on the floor" {
  let s = WarmupCosineLR::new(0.8, warmup=4, t_max=12, min_lr=0.08)
  // Ramp: 0.2, 0.4, 0.6, 0.8.
  assert_true((s.lr(0) - 0.2).abs() < 1.0e-15)
  assert_true((s.lr(3) - 0.8).abs() < 1.0e-15)
  // The join is continuous: the decay branch's phase is zero at epoch == warmup.
  assert_true((s.lr(4) - 0.8).abs() < 1.0e-12)
  // Endpoints of the cosine.
  assert_true((s.lr(12) - 0.08).abs() < 1.0e-15)
  assert_true((s.lr(200) - 0.08).abs() < 1.0e-15)
  // Half-way through the decay the cosine term vanishes: (0.8 + 0.08) / 2.
  assert_true((s.lr(8) - 0.44).abs() < 1.0e-12)
}

///|
test "the ramp is monotone up and the decay monotone down" {
  let s = WarmupCosineLR::new(0.5, warmup=5, t_max=20)
  let mut previous = 0.0
  for e in 0..<5 {
    let v = s.lr(e)
    assert_true(v > previous)
    previous = v
  }
  // The decay branch starts at phase zero, i.e. at `base` on epoch `warmup`
  // itself, so strict decrease begins one epoch later.
  let mut previous_decay = s.lr(5)
  for e in 6..<20 {
    let v = s.lr(e)
    assert_true(v < previous_decay)
    previous_decay = v
  }
}

///|
test "warmup cosine with warmup 1 is a plain cosine starting at the peak" {
  // The degenerate case a caller reaches by passing warmup=1; it must not
  // produce a divide-by-zero in the ramp or a phase of -1 in the decay.
  // t_max = 7 keeps the decay span at 6 epochs, so epoch 4 is the exact middle.
  let s = WarmupCosineLR::new(0.6, warmup=1, t_max=7)
  assert_true((s.lr(0) - 0.6).abs() < 1.0e-12)
  assert_true((s.lr(7) - 0.0).abs() < 1.0e-15)
  assert_true((s.lr(4) - 0.3).abs() < 1.0e-12)
}

///|
test "bad schedules are rejected at construction" {
  // warmup = 0 would divide by zero in the ramp.
  let mut raised = false
  ignore(LinearWarmup::new(0.1, warmup=0)) catch {
    _ => raised = true
  }
  assert_true(raised)
  // t_max <= warmup leaves no decay phase, and the phase would divide by zero.
  let mut raised2 = false
  ignore(WarmupCosineLR::new(0.1, warmup=10, t_max=10)) catch {
    _ => raised2 = true
  }
  assert_true(raised2)
  // min_lr must be below base, otherwise "decay" would be a rise.
  let mut raised3 = false
  ignore(WarmupCosineLR::new(0.1, warmup=2, t_max=5, min_lr=0.1)) catch {
    _ => raised3 = true
  }
  assert_true(raised3)
  // Negative base.
  let mut raised4 = false
  ignore(LinearWarmup::new(-0.1, warmup=2)) catch {
    _ => raised4 = true
  }
  assert_true(raised4)
}

///|
test "a warmup schedule drives a real optimizer step" {
  // The schedule is only useful if pushing it into an optimizer works: one step
  // at the first (smallest) rate must move parameters less than one step at the
  // peak rate would.
  let make = fn() -> @tensor.Tensor raise @core.TorchError {
    @tensor.Tensor::from_data([1.0, -1.0], [2], requires_grad=true)
  }
  let a = make()
  let b = make()
  let s = LinearWarmup::new(0.4, warmup=4)
  let opt_a = SGD::new([a], s.lr(0))
  let loss_a = @ops.sum(@ops.mul(a, a))
  opt_a.zero_grad()
  loss_a.backward()
  opt_a.step()
  let opt_b = SGD::new([b], s.lr(3))
  let loss_b = @ops.sum(@ops.mul(b, b))
  opt_b.zero_grad()
  loss_b.backward()
  opt_b.step()
  let moved_a = (a.data[0] - 1.0).abs()
  let moved_b = (b.data[0] - 1.0).abs()
  assert_true(moved_a > 0.0)
  assert_true(moved_b > moved_a)
}
