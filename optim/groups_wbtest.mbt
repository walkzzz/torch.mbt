///|
/// Two parameters with a fixed, non-zero gradient so a step's size is readable
/// directly off the weights.
fn scale_pair() -> (@tensor.Tensor, @tensor.Tensor) raise {
  let trunk = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let head = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  trunk.set_grad([1.0, 1.0])
  head.set_grad([1.0, 1.0])
  (trunk, head)
}

///|
test "an empty scale list means all ones" {
  let (a, b) = scale_pair()
  let plain = lr_scale_or_ones([a, b], [])
  assert_eq(plain, [1.0, 1.0])
  // And a provided list is copied, so a later mutation cannot change a live
  // optimizer's ratios.
  let given : Array[Double] = [0.1, 1.0]
  let copied = lr_scale_or_ones([a, b], given)
  given[0] = 9.0
  assert_eq(copied, [0.1, 1.0])
}

///|
test "scale lists must match the parameter count and stay positive" {
  let (a, b) = scale_pair()
  let wrong_length = try {
    ignore(lr_scale_or_ones([a, b], [1.0]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(wrong_length)
  let zero_scale = try {
    ignore(lr_scale_or_ones([a, b], [1.0, 0.0]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(zero_scale)
  let negative_scale = try {
    ignore(uniform_lr_scale([a, b], -1.0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(negative_scale)
}

///|
test "grouped scales are built from counts" {
  let (a, b) = scale_pair()
  assert_eq(grouped_lr_scale([a, b], [(1, 0.1), (1, 1.0)]), [0.1, 1.0])
  assert_eq(uniform_lr_scale([a, b], 0.5), [0.5, 0.5])
  // Counts that do not cover the parameters are refused rather than padded.
  let short = try {
    ignore(grouped_lr_scale([a, b], [(1, 0.1)]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(short)
  let empty_group = try {
    ignore(grouped_lr_scale([a, b], [(0, 1.0), (2, 1.0)]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(empty_group)
}

///|
test "sgd moves a scaled parameter proportionally less" {
  let (trunk, head) = scale_pair()
  let opt = SGD::new([trunk, head], 0.5, lr_scale=[0.1, 1.0])
  opt.step()
  // gradient 1.0 on both: trunk moves 0.5 * 0.1 = 0.05, head moves 0.5.
  assert_true((trunk.get1(0) - 0.95).abs() < 1.0e-6)
  assert_true((head.get1(0) - 0.5).abs() < 1.0e-6)
  assert_true((head.get1(1) - 1.5).abs() < 1.0e-6)
}

///|
test "an unscaled optimizer is bit for bit unchanged" {
  // The default has to be a no-op on arithmetic, not merely "almost the same":
  // an extra multiply by 1.0 would still round differently in f32 for some
  // values, and every existing result would drift.
  let (a1, b1) = scale_pair()
  let (a2, b2) = scale_pair()
  let scaled = SGD::new([a1, b1], 0.3, momentum=0.9, lr_scale=[1.0, 1.0])
  let plain = SGD::new([a2, b2], 0.3, momentum=0.9)
  for _ in 0..<5 {
    scaled.step()
    plain.step()
  }
  assert_eq(a1.get1(0), a2.get1(0))
  assert_eq(b1.get1(1), b2.get1(1))
}

///|
test "adam and rmsprop honour the scale too" {
  let (t1, h1) = scale_pair()
  let opt = Adam::new([t1, h1], lr=0.1, lr_scale=[0.1, 1.0])
  opt.step()
  // Adam's first step is ~lr * sign(g) after bias correction, so the ratio
  // between the two parameters is the ratio of the scales.
  let trunk_move = (1.0 - t1.get1(0)).abs()
  let head_move = (1.0 - h1.get1(0)).abs()
  assert_true(trunk_move < head_move)
  assert_true((trunk_move / head_move - 0.1).abs() < 1.0e-4)
  let (t2, h2) = scale_pair()
  let rms = RMSprop::new([t2, h2], lr=0.1, lr_scale=[0.1, 1.0])
  rms.step()
  let rms_trunk = (1.0 - t2.get1(0)).abs()
  let rms_head = (1.0 - h2.get1(0)).abs()
  assert_true(rms_trunk < rms_head)
}

///|
test "a schedule rewriting the rate keeps the group ratio" {
  let (trunk, head) = scale_pair()
  let opt = SGD::new([trunk, head], 0.5, lr_scale=[0.1, 1.0])
  opt.set_learning_rate(0.05)
  opt.step()
  // halving the base rate halves both moves; the 1:10 ratio survives.
  assert_true((trunk.get1(0) - 0.995).abs() < 1.0e-6)
  assert_true((head.get1(0) - 0.95).abs() < 1.0e-6)
}

///|
test "adamw decay is scaled with the parameter" {
  // Decoupled decay multiplies the weight by the same effective rate, so a
  // frozen-ish group also decays slower — the intent of a small trunk scale.
  let (trunk, head) = scale_pair()
  trunk.set_grad([0.0, 0.0])
  head.set_grad([0.0, 0.0])
  let opt = adamw([trunk, head], lr=0.1, weight_decay=0.5, lr_scale=[0.1, 1.0])
  opt.step()
  assert_true((trunk.get1(0) - 0.995).abs() < 1.0e-6)
  assert_true((head.get1(0) - 0.95).abs() < 1.0e-6)
}
