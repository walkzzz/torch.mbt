///|
/// Two parameters with unit gradients, matching `scale_pair` in `groups_wbtest`.
fn state_scale_pair() -> (@tensor.Tensor, @tensor.Tensor) raise {
  let trunk = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let head = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  trunk.set_grad([0.5, 0.5])
  head.set_grad([0.5, 0.5])
  (trunk, head)
}

///|
/// A scaled run that is interrupted and restored must keep its ratios: they are
/// not derivable from the weights, so a payload that drops them silently turns
/// a fine-tune into a full-rate run.
test "sgd state keeps the learning-rate scales" {
  let (trunk, head) = state_scale_pair()
  let saved = SGD::new([trunk, head], 0.2, momentum=0.9, lr_scale=[0.1, 1.0])
  saved.step()
  let payload = saved.state_json()
  assert_true(payload.contains("lr_scale"))
  let (trunk2, head2) = state_scale_pair()
  let restored = SGD::new([trunk2, head2], 0.2, momentum=0.9, lr_scale=[
    0.1, 1.0,
  ])
  // One step puts the fresh tensors where the interrupted run was; only then
  // do the two runs describe the same moment.
  restored.step()
  restored.load_state_json(payload)
  // Continuing both runs must land on the same weights.
  for _ in 0..<3 {
    saved.step()
    restored.step()
  }
  assert_eq(trunk.get1(0), trunk2.get1(0))
  assert_eq(head.get1(1), head2.get1(1))
}

///|
/// The mismatch direction matters: restoring scales into an optimizer built
/// without them would quietly ignore the saved ratios.
test "restoring scales into an unscaled optimizer is refused" {
  let (trunk, head) = state_scale_pair()
  let saved = SGD::new([trunk, head], 0.2, lr_scale=[0.1, 1.0])
  let payload = saved.state_json()
  let (a, b) = state_scale_pair()
  let plain = SGD::new([a, b], 0.2)
  let refused = try {
    plain.load_state_json(payload)
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(refused)
}

///|
/// The opposite direction is refused too, and for the same reason: a payload
/// written before scales existed says "every parameter at the base rate", which
/// is not what a scaled optimizer means.
test "an unscaled payload is refused by a scaled optimizer" {
  let (trunk, head) = state_scale_pair()
  let plain = SGD::new([trunk, head], 0.2)
  let payload = plain.state_json()
  // Byte-for-byte compatible with what earlier versions wrote.
  assert_false(payload.contains("lr_scale"))
  let (a, b) = state_scale_pair()
  let scaled = SGD::new([a, b], 0.2, lr_scale=[0.1, 1.0])
  let refused = try {
    scaled.load_state_json(payload)
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(refused)
}

///|
test "adam and rmsprop state keep the scales as well" {
  let (t1, h1) = state_scale_pair()
  let adam = Adam::new([t1, h1], lr=0.01, lr_scale=[0.25, 1.0])
  adam.step()
  let adam_payload = adam.state_json()
  assert_true(adam_payload.contains("lr_scale"))
  let (t2, h2) = state_scale_pair()
  let adam_back = Adam::new([t2, h2], lr=0.01, lr_scale=[0.25, 1.0])
  adam_back.step()
  adam_back.load_state_json(adam_payload)
  for _ in 0..<2 {
    adam.step()
    adam_back.step()
  }
  assert_eq(t1.get1(0), t2.get1(0))
  let (r1, r2) = state_scale_pair()
  let rms = RMSprop::new([r1, r2], lr=0.01, lr_scale=[0.5, 1.0])
  rms.step()
  let rms_payload = rms.state_json()
  assert_true(rms_payload.contains("lr_scale"))
  let (s1, s2) = state_scale_pair()
  let rms_back = RMSprop::new([s1, s2], lr=0.01, lr_scale=[0.5, 1.0])
  rms_back.step()
  rms_back.load_state_json(rms_payload)
  for _ in 0..<2 {
    rms.step()
    rms_back.step()
  }
  assert_eq(r1.get1(1), s1.get1(1))
}

///|
/// A different scale list is a different optimizer, so the loader has to say so
/// rather than keep whichever side it happens to trust.
test "a different scale list is a mismatch" {
  let (trunk, head) = state_scale_pair()
  let saved = SGD::new([trunk, head], 0.2, lr_scale=[0.1, 1.0])
  let payload = saved.state_json()
  let (a, b) = state_scale_pair()
  let other = SGD::new([a, b], 0.2, lr_scale=[0.5, 1.0])
  let refused = try {
    other.load_state_json(payload)
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(refused)
}
