///|
/// Interrupting a run and resuming it, through a single document.
///
/// The earlier `resume_training` example did this with two payloads and the
/// caller's own bookkeeping; this one uses `train`, where the module state, the
/// optimizer state and the position in the schedule travel together, so a
/// resumed run cannot silently restart at step 0 with a fresh learning rate.
pub struct TrainingStateReport {
  /// Loss of the run that was never interrupted.
  straight_loss : Double
  /// Loss of the run that was torn down at `resumed_at` and restored.
  resumed_loss : Double
  /// Largest absolute parameter difference between the two runs at the end.
  parameter_gap : Double
  /// Step recorded in the document and read back with `peek`.
  saved_step : Int32
  saved_epoch : Int32
  saved_lr : Double
  payload_bytes : Int32
}

///|
pub fn TrainingStateReport::straight_loss(self : TrainingStateReport) -> Double {
  self.straight_loss
}

///|
pub fn TrainingStateReport::resumed_loss(self : TrainingStateReport) -> Double {
  self.resumed_loss
}

///|
pub fn TrainingStateReport::parameter_gap(self : TrainingStateReport) -> Double {
  self.parameter_gap
}

///|
pub fn TrainingStateReport::saved_step(self : TrainingStateReport) -> Int32 {
  self.saved_step
}

///|
pub fn TrainingStateReport::saved_epoch(self : TrainingStateReport) -> Int32 {
  self.saved_epoch
}

///|
pub fn TrainingStateReport::saved_lr(self : TrainingStateReport) -> Double {
  self.saved_lr
}

///|
pub fn TrainingStateReport::payload_bytes(self : TrainingStateReport) -> Int32 {
  self.payload_bytes
}

///|
fn flat_parameters(model : &@nn.Module) -> Array[Double] {
  let out : Array[Double] = []
  for p in model.parameters() {
    for v in p.data {
      out.push(v)
    }
  }
  out
}

///|
/// Trains one model straight through and another with a save/restore at
/// `resumed_at`, then compares them.
///
/// Both runs get the same seed, the same batch and the same step count, so any
/// difference at the end comes from the document and not from the data. The
/// schedule is a warmup-then-cosine one, because that is where a resumed run is
/// most likely to be wrong: the rate depends on the epoch, and the epoch is the
/// part a parameter checkpoint does not carry.
pub fn training_state_roundtrip(
  steps~ : Int32 = 12,
  resumed_at~ : Int32 = 6,
  batch_size~ : Int32 = 16,
  lr~ : Double = 0.05,
  seed~ : Int32 = 4,
) -> TrainingStateReport raise @core.TorchError {
  let in_features = 16
  let hidden = 32
  let out_features = 4
  let (x, y) = make_dataset(batch_size, in_features, out_features, seed)
  let straight = make_model(in_features, hidden, out_features, seed)
  let resumed = make_model(in_features, hidden, out_features, seed)
  let opt_a = @optim.Adam::new(straight.params(), lr~)
  let opt_b = @optim.Adam::new(resumed.params(), lr~)
  let sched = @optim.WarmupCosineLR::new(
    lr,
    warmup=3,
    t_max=steps,
    min_lr=lr * 0.01,
  )
  let mut saved_step = 0
  let mut saved_epoch = 0
  let mut saved_lr = lr
  let mut payload = ""
  let mut straight_loss = 0.0
  let mut resumed_loss = 0.0
  for step in 0..<steps {
    let rate = sched.lr(step)
    opt_a.set_learning_rate(rate)
    let loss_a = @ops.mse_loss(straight.apply(x), y)
    opt_a.zero_grad()
    loss_a.backward()
    opt_a.step()
    straight_loss = loss_a.data[0]
    if step < resumed_at {
      opt_b.set_learning_rate(rate)
      let loss_b = @ops.mse_loss(resumed.apply(x), y)
      opt_b.zero_grad()
      loss_b.backward()
      opt_b.step()
      resumed_loss = loss_b.data[0]
    }
    if step == resumed_at - 1 {
      // Save after the step, so the document describes the state a resumed run
      // has to start from: `step` steps done, not `step + 1`.
      saved_step = step + 1
      saved_epoch = (step + 1) / 4
      saved_lr = rate
      payload = @train.save(
        (resumed : &@nn.Module),
        (opt_b : &@optim.OptimizerState),
        step=saved_step,
        epoch=saved_epoch,
        lr=saved_lr,
      )
    }
  }
  // Tear it down and rebuild from the document alone.
  let restored = make_model(in_features, hidden, out_features, 0)
  let restored_opt = @optim.Adam::new(restored.params(), lr~)
  let state = @train.load(
    (restored : &@nn.Module),
    (restored_opt : &@optim.OptimizerState),
    payload,
  )
  // `peek` is what a caller uses to decide whether to resume at all: it answers
  // "which step is this, and at what rate" without building the model.
  let peeked = @train.peek(payload)
  let mut step = resumed_at
  while step < steps {
    let rate = sched.lr(step)
    restored_opt.set_learning_rate(rate)
    let loss = @ops.mse_loss(restored.apply(x), y)
    restored_opt.zero_grad()
    loss.backward()
    restored_opt.step()
    resumed_loss = loss.data[0]
    step = step + 1
  }
  let a = flat_parameters((straight : &@nn.Module))
  let b = flat_parameters((restored : &@nn.Module))
  let mut gap = 0.0
  for i in 0..<a.length() {
    gap = gap + (a[i] - b[i]).abs()
  }
  {
    straight_loss,
    resumed_loss,
    parameter_gap: gap,
    saved_step: state.step(),
    saved_epoch: peeked.epoch(),
    saved_lr: peeked.lr(),
    payload_bytes: payload.length().to_int(),
  }
}
