///|
/// Resuming is the only reason to persist optimizer state, so the tests compare
/// a run that was interrupted against a run that was not: if the moments or the
/// step count were dropped, the resumed run would take a visibly different step
/// on its first update and the two parameter values would diverge.

///|
test "adam state restores an interrupted run exactly" {
  let straight = scalar_param(1.5)
  let broken = scalar_param(1.5)
  let cont = Adam::new([straight], lr=0.05)
  let first = Adam::new([broken], lr=0.05)
  for _ in 0..<3 {
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
    @ops.mul(broken, broken).backward()
    first.step()
    first.zero_grad()
  }
  let payload = first.state_json()
  let resumed = Adam::new([broken], lr=0.05)
  resumed.load_state_json(payload)
  assert_eq(resumed.steps, 3)
  for _ in 0..<3 {
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
    @ops.mul(broken, broken).backward()
    resumed.step()
    resumed.zero_grad()
  }
  // Six uninterrupted steps and 3 + 3 restored steps are the same arithmetic in
  // the same order, so the values have to agree to the bit.
  assert_eq((straight.data[0] - broken.data[0]).abs(), 0.0)
}

///|
test "sgd velocity survives a round trip" {
  let straight = scalar_param(2.0)
  let broken = scalar_param(2.0)
  let cont = SGD::new([straight], 0.1, momentum=0.9)
  let first = SGD::new([broken], 0.1, momentum=0.9)
  for _ in 0..<2 {
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
    @ops.mul(broken, broken).backward()
    first.step()
    first.zero_grad()
  }
  let payload = first.state_json()
  let resumed = SGD::new([broken], 0.1, momentum=0.9)
  resumed.load_state_json(payload)
  assert_eq(resumed.steps, 2)
  for _ in 0..<2 {
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
    @ops.mul(broken, broken).backward()
    resumed.step()
    resumed.zero_grad()
  }
  assert_eq((straight.data[0] - broken.data[0]).abs(), 0.0)
}

///|
test "loading state across optimizer kinds is rejected" {
  let w = scalar_param(1.0)
  let decoupled = adamw([w], lr=0.01)
  let plain = Adam::new([w], lr=0.01)
  // AdamW state restored into Adam would quietly change what weight decay
  // means, so the kind is checked before any buffer is read.
  let rejected = try {
    plain.load_state_json(decoupled.state_json())
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
  let sgd = SGD::new([w], 0.1)
  let also_rejected = try {
    sgd.load_state_json(decoupled.state_json())
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(also_rejected)
}

///|
test "state for the wrong parameter count is rejected" {
  let a = scalar_param(1.0)
  let b = scalar_param(1.0)
  let two = Adam::new([a, b], lr=0.01)
  let one = Adam::new([a], lr=0.01)
  let rejected = try {
    one.load_state_json(two.state_json())
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "a payload that is not optimizer state is rejected" {
  let w = scalar_param(1.0)
  let opt = Adam::new([w], lr=0.01)
  let bad_json = try {
    opt.load_state_json("{not json")
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(bad_json)
  // Valid JSON with the wrong tag must fail the same way: a module checkpoint
  // handed to an optimizer is a caller mistake, not a corrupt file.
  let bad_tag = try {
    opt.load_state_json("{\"format\":\"mtorch-checkpoint/1\"}")
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(bad_tag)
}

///|
test "state records the learning rate it was trained with" {
  let w = scalar_param(1.0)
  let opt = Adam::new([w], lr=0.02)
  @ops.mul(w, w).backward()
  opt.step()
  opt.zero_grad()
  let payload = opt.state_json()
  let restored = Adam::new([w], lr=0.5)
  restored.load_state_json(payload)
  assert_eq(restored.learning_rate(), 0.02)
}
