///|
/// A flat copy of a model's parameter values, taken so the same starting point
/// can be used more than once.
///
/// Training mutates parameters in place and no step ever rewinds them, so any
/// procedure that wants two runs from the same start -- comparing learning rates,
/// re-running with another seed, measuring a change -- has to hold the values
/// itself. `anchor` copies them; `restore` writes them back after checking the
/// shapes, because a snapshot from a differently shaped model would otherwise be
/// scattered into whatever memory lines up. Element count alone is not the
/// check: a `[2, 3]` weight and a `[3, 2]` weight both hold six values, and
/// putting one into the other is a silent transposition, not a restore.
pub struct ParameterAnchor {
  values : Array[Double]
  shapes : Array[Array[Int32]]
}

///|
/// Copies the current values of `params`.
pub fn anchor(params : Array[@tensor.Tensor]) -> ParameterAnchor {
  let values : Array[Double] = []
  let shapes : Array[Array[Int32]] = []
  for p in params {
    shapes.push(copy_shape(p.shape))
    for v in p.data {
      values.push(v)
    }
  }
  { values, shapes, }
}

///|
/// Number of parameter values the anchor holds.
pub fn ParameterAnchor::numel(self : ParameterAnchor) -> Int32 {
  self.values.length()
}

///|
/// Whether `params` still has the shapes this anchor was taken from.
pub fn ParameterAnchor::matches(
  self : ParameterAnchor,
  params : Array[@tensor.Tensor],
) -> Bool {
  if params.length() != self.shapes.length() {
    return false
  }
  for i, p in params {
    if !same_dims(p.shape, self.shapes[i]) {
      return false
    }
  }
  true
}

///|
/// Writes the anchored values back into `params`, casting each value to its
/// parameter's dtype.
pub fn ParameterAnchor::restore(
  self : ParameterAnchor,
  params : Array[@tensor.Tensor],
) -> Unit raise @core.TorchError {
  if self.shapes.length() != params.length() {
    raise @core.InvalidArgument(
      "anchor covers \{self.shapes.length()} tensors but the model has \{params.length()}",
    )
  }
  for i, p in params {
    if !same_dims(p.shape, self.shapes[i]) {
      raise @core.InvalidArgument(
        "anchor tensor \{i} is \{@core.shape_to_str(self.shapes[i])} but the model is \{@core.shape_to_str(p.shape)}",
      )
    }
  }
  let mut at = 0
  for p in params {
    for j in 0..<p.numel() {
      p.data[j] = p.dtype.cast_value(self.values[at])
      at = at + 1
    }
  }
}

///|
/// One learning rate's outcome: what it reached, and how far it got there.
pub struct RateTrial {
  rate : Double
  epochs_run : Int32
  train_loss : Double
  val_loss : Double
  val_accuracy : Double
}

///|
pub fn RateTrial::rate(self : RateTrial) -> Double {
  self.rate
}

///|
pub fn RateTrial::epochs_run(self : RateTrial) -> Int32 {
  self.epochs_run
}

///|
pub fn RateTrial::train_loss(self : RateTrial) -> Double {
  self.train_loss
}

///|
pub fn RateTrial::val_loss(self : RateTrial) -> Double {
  self.val_loss
}

///|
pub fn RateTrial::val_accuracy(self : RateTrial) -> Double {
  self.val_accuracy
}

///|
/// The trials of one sweep, in the order they were asked for.
pub struct RateSweep {
  trials : Array[RateTrial]
}

///|
pub fn RateSweep::length(self : RateSweep) -> Int32 {
  self.trials.length()
}

///|
pub fn RateSweep::trial_at(
  self : RateSweep,
  index : Int32,
) -> RateTrial raise @core.TorchError {
  if index < 0 || index >= self.trials.length() {
    raise @core.InvalidArgument(
      "trial \{index} is out of range for \{self.trials.length()} trials",
    )
  }
  self.trials[index]
}

///|
/// Index of the trial with the lowest validation loss, ties going to the earlier
/// trial (which is the rate the caller listed first).
pub fn RateSweep::best_index(self : RateSweep) -> Int32 raise @core.TorchError {
  if self.trials.length() == 0 {
    raise @core.InvalidArgument("best_index called on an empty sweep")
  }
  let mut best = 0
  for i in 1..<self.trials.length() {
    if self.trials[i].val_loss < self.trials[best].val_loss {
      best = i
    }
  }
  best
}

///|
pub fn RateSweep::best(self : RateSweep) -> RateTrial? {
  if self.trials.length() == 0 {
    return None
  }
  let mut best = 0
  for i in 1..<self.trials.length() {
    if self.trials[i].val_loss < self.trials[best].val_loss {
      best = i
    }
  }
  Some(self.trials[best])
}

///|
pub fn RateSweep::best_rate(self : RateSweep) -> Double? {
  match self.best() {
    Some(trial) => Some(trial.rate())
    None => None
  }
}

///|
/// `rate,epochs_run,train_loss,val_loss,val_accuracy`, one row per trial.
pub fn RateSweep::to_csv(self : RateSweep) -> String {
  let lines : Array[String] = [
    "rate,epochs_run,train_loss,val_loss,val_accuracy",
  ]
  for trial in self.trials {
    lines.push(
      "\{trial.rate.to_string()},\{trial.epochs_run},\{trial.train_loss.to_string()},\{trial.val_loss.to_string()},\{trial.val_accuracy.to_string()}",
    )
  }
  lines.join("\n")
}

///|
/// Runs the same fit once per learning rate and reports what each one reached.
///
/// A rate is not something to guess from an example: too small and the run ends
/// where it started, too large and the loss diverges, and the only way to know
/// which side of that a number falls on is to try it. The trials share a starting
/// point, so the difference between rows is the rate and nothing else -- this is
/// why the parameters are anchored and put back between trials rather than letting
/// each trial start from the previous one's weights.
///
/// Each trial is a `fit_validated` run judged by validation loss, which is the
/// number that says what the model would do on data it was not fitted to; the
/// training loss travels along for comparison. Trials run in the order given, so
/// the CSV keeps the caller's ordering, and the win goes to the lowest validation
/// loss with ties kept by the earlier rate.
pub fn sweep_rate(
  model : &@nn.Module,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  rates : Array[Double],
  epochs~ : Int32,
  every~ : Int32 = 4,
  patience~ : Int32 = 3,
  min_delta~ : Double = 0.0,
  batch_size~ : Int32 = 32,
  seed? : Int32,
) -> RateSweep raise @core.TorchError {
  if rates.length() == 0 {
    raise @core.InvalidArgument("sweep_rate needs at least one rate")
  }
  let params = model.parameters()
  let start = anchor(params)
  let trials : Array[RateTrial] = []
  for rate in rates {
    start.restore(params)
    model.set_training(true)
    let optimizer = @optim.SGD::new(params, rate)
    let o : &@optim.Optimizer = optimizer
    let report = if seed is Some(base) {
      fit_validated(
        model,
        o,
        inputs,
        targets,
        epochs~,
        every~,
        patience~,
        min_delta~,
        batch_size~,
        seed=base,
      )
    } else {
      fit_validated(
        model,
        o,
        inputs,
        targets,
        epochs~,
        every~,
        patience~,
        min_delta~,
        batch_size~,
      )
    }
    trials.push({
      rate,
      epochs_run: report.epochs_run(),
      train_loss: report.history().loss_at(report.epochs_run() - 1),
      val_loss: report.best_val_loss(),
      val_accuracy: report.val_accuracy(),
    })
  }
  start.restore(params)
  model.set_training(false)
  { trials, }
}
