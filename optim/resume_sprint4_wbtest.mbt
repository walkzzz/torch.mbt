///|
/// Sprint S4: every optimizer path has to survive an interruption with its
/// arithmetic intact. Each test runs the same steps twice -- once straight
/// through, once with the state serialised at the midpoint and reloaded into a
/// fresh optimiser -- and requires the parameters to agree to the bit, not to a
/// tolerance.
///
/// A tolerance would hide exactly the bug this is looking for: a dropped moment
/// or a reset step counter still lands near the same place after a few more
/// steps, but it does not reproduce the same arithmetic.

///|
test "nesterov keeps the lookahead across a restart" {
  let straight = scalar_param(2.0)
  let broken = scalar_param(2.0)
  let cont = SGD::new([straight], 0.1, momentum=0.9, nesterov=true)
  let first = SGD::new([broken], 0.1, momentum=0.9, nesterov=true)
  for _ in 0..<5 {
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
    @ops.mul(broken, broken).backward()
    first.step()
    first.zero_grad()
  }
  let payload = first.state_json()
  let resumed = SGD::new([broken], 0.1, momentum=0.9, nesterov=true)
  resumed.load_state_json(payload)
  assert_eq(resumed.steps, 5)
  for _ in 0..<5 {
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
    @ops.mul(broken, broken).backward()
    resumed.step()
    resumed.zero_grad()
  }
  // Ten straight steps against five + five restored ones: same arithmetic in
  // the same order, so the parameters and the loss agree to the bit.
  assert_eq((straight.data[0] - broken.data[0]).abs(), 0.0)
  assert_eq(
    @ops.mul(straight, straight).sum_all(),
    @ops.mul(broken, broken).sum_all(),
  )
}

///|
test "rmsprop keeps its running mean square across a restart" {
  let straight = scalar_param(3.0)
  let broken = scalar_param(3.0)
  let cont = RMSprop::new([straight], lr=0.05, alpha=0.9)
  let first = RMSprop::new([broken], lr=0.05, alpha=0.9)
  for _ in 0..<4 {
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
    @ops.mul(broken, broken).backward()
    first.step()
    first.zero_grad()
  }
  let payload = first.state_json()
  let resumed = RMSprop::new([broken], lr=0.05, alpha=0.9)
  resumed.load_state_json(payload)
  for _ in 0..<4 {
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
test "adamw keeps the decoupled decay history across a restart" {
  let straight = scalar_param(1.0)
  let broken = scalar_param(1.0)
  let cont = adamw([straight], lr=0.02, weight_decay=0.1)
  let first = adamw([broken], lr=0.02, weight_decay=0.1)
  for _ in 0..<3 {
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
    @ops.mul(broken, broken).backward()
    first.step()
    first.zero_grad()
  }
  let payload = first.state_json()
  let resumed = adamw([broken], lr=0.02, weight_decay=0.1)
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
  assert_eq((straight.data[0] - broken.data[0]).abs(), 0.0)
}

///|
test "two parameters restart independently and stay bit-identical" {
  let w_straight = scalar_param(1.5)
  let b_straight = scalar_param(-0.5)
  let w_broken = scalar_param(1.5)
  let b_broken = scalar_param(-0.5)
  let cont = Adam::new([w_straight, b_straight], lr=0.03)
  let first = Adam::new([w_broken, b_broken], lr=0.03)
  // Coupled loss, so a state mix-up between the two slots shows up in the
  // result rather than being hidden by independent quadratics.
  let total = fn(
    w : @tensor.Tensor,
    b : @tensor.Tensor,
  ) raise @core.TorchError {
    @ops.add(@ops.mul(w, w), @ops.mul(b, b))
  }
  for _ in 0..<3 {
    total(w_straight, b_straight).backward()
    cont.step()
    cont.zero_grad()
    total(w_broken, b_broken).backward()
    first.step()
    first.zero_grad()
  }
  let payload = first.state_json()
  let resumed = Adam::new([w_broken, b_broken], lr=0.03)
  resumed.load_state_json(payload)
  for _ in 0..<3 {
    total(w_straight, b_straight).backward()
    cont.step()
    cont.zero_grad()
    total(w_broken, b_broken).backward()
    resumed.step()
    resumed.zero_grad()
  }
  assert_eq((w_straight.data[0] - w_broken.data[0]).abs(), 0.0)
  assert_eq((b_straight.data[0] - b_broken.data[0]).abs(), 0.0)
}

///|
test "plateau schedule and optimizer restart together" {
  let metrics = [5.0, 5.0, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0]
  // Straight run: one scheduler and one optimizer for all eight epochs.
  let straight = scalar_param(2.0)
  let cont = SGD::new([straight], 1.0, momentum=0.9)
  let cont_sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
  let mut cont_rates = []
  for i in 0..<8 {
    let rate = cont_sched.observe(metrics[i])
    cont.set_learning_rate(rate)
    cont_rates = cont_rates + [rate]
    @ops.mul(straight, straight).backward()
    cont.step()
    cont.zero_grad()
  }
  // Interrupted run: three epochs, checkpoint, four more from the payload.
  let broken = scalar_param(2.0)
  let first = SGD::new([broken], 1.0, momentum=0.9)
  let first_sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
  let mut first_rates = []
  for i in 0..<3 {
    let rate = first_sched.observe(metrics[i])
    first.set_learning_rate(rate)
    first_rates = first_rates + [rate]
    @ops.mul(broken, broken).backward()
    first.step()
    first.zero_grad()
  }
  let optimizer_payload = first.state_json()
  let schedule_payload = first_sched.state_json()
  assert_eq(first_sched.seen(), 3)
  let resumed = SGD::new([broken], 1.0, momentum=0.9)
  resumed.load_state_json(optimizer_payload)
  let resumed_sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
  resumed_sched.load_state_json(schedule_payload)
  assert_eq(resumed_sched.seen(), 3)
  let mut resumed_rates = []
  for i in 3..<8 {
    let rate = resumed_sched.observe(metrics[i])
    resumed.set_learning_rate(rate)
    resumed_rates = resumed_rates + [rate]
    @ops.mul(broken, broken).backward()
    resumed.step()
    resumed.zero_grad()
  }
  // The rate sequence after the restart is the one the straight run produced
  // at the same epochs, and the reduction count matches.
  assert_eq(resumed_rates, cont_rates[3:].to_owned())
  assert_eq(resumed_sched.reductions(), cont_sched.reductions())
  assert_eq(resumed_sched.best_metric(), cont_sched.best_metric())
  assert_eq(resumed_sched.bad_epochs(), cont_sched.bad_epochs())
  assert_eq((straight.data[0] - broken.data[0]).abs(), 0.0)
}
