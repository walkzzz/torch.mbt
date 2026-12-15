///|
/// A run that is interrupted and resumed must end up in the same place as a run
/// that was never interrupted. This demo makes that checkable: two models start
/// from the same seed, both take the same number of Adam steps, but the second
/// one is torn down at the halfway point — parameters and optimizer state go
/// through their JSON payloads into freshly constructed objects — before the
/// remaining steps run.

///|
/// Outcome of the interrupted-versus-straight comparison.
pub struct ResumeReport {
  straight_loss : Double
  resumed_loss : Double
  parameter_gap : Double
  steps : Int32
  resumed_at : Int32
}

///|
pub fn ResumeReport::straight_loss(self : ResumeReport) -> Double {
  self.straight_loss
}

///|
pub fn ResumeReport::resumed_loss(self : ResumeReport) -> Double {
  self.resumed_loss
}

///|
/// Largest absolute difference between the two parameter sets at the end. Zero
/// means the interruption was invisible to the arithmetic.
pub fn ResumeReport::parameter_gap(self : ResumeReport) -> Double {
  self.parameter_gap
}

///|
pub fn ResumeReport::steps(self : ResumeReport) -> Int32 {
  self.steps
}

///|
/// Step at which the second run was torn down and restored.
pub fn ResumeReport::resumed_at(self : ResumeReport) -> Int32 {
  self.resumed_at
}

///|
fn loss_of(
  model : @nn.Sequential,
  x : @tensor.Tensor,
  y : @tensor.Tensor,
) -> Double raise @core.TorchError {
  @ops.mse_loss(model.apply(x), y).data[0]
}

///|
/// Trains two identical MLPs with Adam, restarting one of them from serialized
/// state at `resumed_at`, and reports both final losses plus the parameter gap.
pub fn resume_training(
  steps~ : Int32 = 24,
  resumed_at~ : Int32 = 12,
  batch_size~ : Int32 = 16,
  lr~ : Double = 0.01,
  seed~ : Int32 = 3,
) -> ResumeReport raise @core.TorchError {
  let in_features = 16
  let hidden = 32
  let out_features = 4
  let (x, y) = make_dataset(batch_size, in_features, out_features, seed)
  let straight = make_model(in_features, hidden, out_features, seed)
  let straight_opt = @optim.Adam::new(straight.params(), lr~)
  let mut resumed = make_model(in_features, hidden, out_features, seed)
  let mut resumed_opt = @optim.Adam::new(resumed.params(), lr~)
  let mut step = 0
  while step < steps {
    if step == resumed_at {
      // What a crashed process would leave behind: two JSON documents.
      let params = @nn.save_parameters((resumed : &@nn.Module))
      let state = resumed_opt.state_json()
      // What the next process starts with: freshly seeded objects.
      let restored = make_model(in_features, hidden, out_features, seed)
      let restored_opt = @optim.Adam::new(restored.params(), lr~)
      ignore(@nn.load_parameters((restored : &@nn.Module), params))
      restored_opt.load_state_json(state)
      resumed = restored
      resumed_opt = restored_opt
    }
    let straight_loss = @ops.mse_loss(straight.apply(x), y)
    straight_opt.zero_grad()
    straight_loss.backward()
    straight_opt.step()
    let resumed_loss = @ops.mse_loss(resumed.apply(x), y)
    resumed_opt.zero_grad()
    resumed_loss.backward()
    resumed_opt.step()
    step = step + 1
  }
  let mut gap = 0.0
  let a = straight.params()
  let b = resumed.params()
  for i in 0..<a.length() {
    for j in 0..<a[i].numel() {
      let d = (a[i].data[j] - b[i].data[j]).abs()
      if d > gap {
        gap = d
      }
    }
  }
  {
    straight_loss: loss_of(straight, x, y),
    resumed_loss: loss_of(resumed, x, y),
    parameter_gap: gap,
    steps,
    resumed_at,
  }
}
