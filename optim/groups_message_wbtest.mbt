///|
/// The message a refusal carries is part of the contract: a fine-tune that
/// mis-sizes its scale list reads this text to find out which number is wrong.
/// These assertions pin the wording and the order the checks run in, so a
/// reordering cannot quietly report the wrong complaint.
fn scale_refusal(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
}

///|
test "a scale list of the wrong length names both counts" {
  let a = @tensor.ones([2])
  let b = @tensor.ones([2])
  let msg = scale_refusal(() => ignore(lr_scale_or_ones([a, b], [1.0])))
  assert_eq(msg, "lr_scale has 1 entries for 2 parameters")
  let too_many = scale_refusal(() => ignore(lr_scale_or_ones([a], [0.5, 0.5])))
  assert_eq(too_many, "lr_scale has 2 entries for 1 parameters")
}

///|
test "a non-positive scale names its value, and an integral one prints bare" {
  // `0.0` shows as `0`, not `0.0` — worth pinning because the text is what a
  // caller greps for when a config file supplies the list.
  let a = @tensor.ones([2])
  let b = @tensor.ones([2])
  assert_eq(
    scale_refusal(() => ignore(lr_scale_or_ones([a, b], [1.0, 0.0]))),
    "lr_scale entries must be positive, got 0",
  )
  assert_eq(
    scale_refusal(() => ignore(lr_scale_or_ones([a, b], [1.0, -0.5]))),
    "lr_scale entries must be positive, got -0.5",
  )
  assert_eq(
    scale_refusal(() => ignore(uniform_lr_scale([a, b], -1.0))),
    "lr_scale entries must be positive, got -1",
  )
}

///|
test "a group size that is not positive is refused before its scale is read" {
  let a = @tensor.ones([2])
  let b = @tensor.ones([2])
  assert_eq(
    scale_refusal(() => ignore(grouped_lr_scale([a, b], [(0, 1.0), (2, 1.0)]))),
    "lr_scale group sizes must be positive, got 0",
  )
  assert_eq(
    scale_refusal(() => ignore(grouped_lr_scale([a, b], [(-2, 1.0)]))),
    "lr_scale group sizes must be positive, got -2",
  )
  // Both fields are bad: the size is reported, because a group of -1 tensors is
  // the contradiction and the scale would only be read for a group that exists.
  assert_eq(
    scale_refusal(() => ignore(grouped_lr_scale([a, b], [(-1, 0.0)]))),
    "lr_scale group sizes must be positive, got -1",
  )
}

///|
test "a group scale that is not positive is refused rather than used" {
  let a = @tensor.ones([2])
  let b = @tensor.ones([2])
  assert_eq(
    scale_refusal(() => ignore(grouped_lr_scale([a, b], [(2, 0.0)]))),
    "lr_scale entries must be positive, got 0",
  )
  assert_eq(
    scale_refusal(() => ignore(grouped_lr_scale([a, b], [(1, 1.0), (1, -2.0)]))),
    "lr_scale entries must be positive, got -2",
  )
}

///|
test "groups that do not cover the parameters are counted, not padded" {
  let a = @tensor.ones([2])
  let b = @tensor.ones([2])
  assert_eq(
    scale_refusal(() => ignore(grouped_lr_scale([a, b], []))),
    "lr_scale groups cover 0 parameters, expected 2",
  )
  assert_eq(
    scale_refusal(() => ignore(grouped_lr_scale([a, b], [(1, 1.0)]))),
    "lr_scale groups cover 1 parameters, expected 2",
  )
  // Over-covering is refused too: padding down to the count would silently drop
  // the tail of the last group.
  assert_eq(
    scale_refusal(() => ignore(grouped_lr_scale([a, b], [(2, 1.0), (1, 1.0)]))),
    "lr_scale groups cover 3 parameters, expected 2",
  )
}

///|
test "three parameters split two and one keep their group order" {
  let a = @tensor.ones([2])
  let b = @tensor.ones([2])
  let c = @tensor.ones([2])
  assert_eq(grouped_lr_scale([a, b, c], [(2, 0.1), (1, 1.0)]), [0.1, 0.1, 1.0])
  // The layout has to survive into the step: the trunk moves a tenth as far.
  for t in [a, b, c] {
    t.set_grad([1.0, 1.0])
  }
  let opt = SGD::new([a, b, c], 0.5, lr_scale=[0.1, 0.1, 1.0])
  opt.step()
  assert_true((a.get1(0) - 0.95).abs() < 1.0e-6)
  assert_true((b.get1(0) - 0.95).abs() < 1.0e-6)
  assert_true((c.get1(0) - 0.5).abs() < 1.0e-6)
}
