///|
/// A fit whose learning rate is decided by the loss curve rather than by a step
/// count.
///
/// `optim.LrSchedule` answers "what rate belongs to step 12", which is the right
/// question when the length of a run is known in advance. It is the wrong question
/// when it is not: a cosine curve placed over 40 epochs cuts a run that converged
/// at 12, and stretches one that needed 80. `ReduceLROnPlateau` instead watches
/// the training loss and lowers the rate when the loss stops improving, which is
/// the metric-driven counterpart. This driver is the loop that wires the two
/// together, so a metric-driven run does not have to be hand-written.
pub struct PlateauFitReport {
  history : History
  rates : Array[Double]
  epochs_run : Int32
  reductions : Int32
  final_rate : Double
  best_loss : Double
}

///|
pub fn PlateauFitReport::history(self : PlateauFitReport) -> History {
  self.history
}

///|
pub fn PlateauFitReport::epochs_run(self : PlateauFitReport) -> Int32 {
  self.epochs_run
}

///|
/// How many times the rate was lowered.
pub fn PlateauFitReport::reductions(self : PlateauFitReport) -> Int32 {
  self.reductions
}

///|
/// The rate the next epoch would have used, which may already be lower than the
/// rate of the last epoch that ran.
pub fn PlateauFitReport::final_rate(self : PlateauFitReport) -> Double {
  self.final_rate
}

///|
pub fn PlateauFitReport::best_loss(self : PlateauFitReport) -> Double {
  self.best_loss
}

///|
pub fn PlateauFitReport::rates(self : PlateauFitReport) -> Int32 {
  self.rates.length()
}

///|
/// The rate that was in effect during epoch `index`.
pub fn PlateauFitReport::rate_at(
  self : PlateauFitReport,
  index : Int32,
) -> Double raise @core.TorchError {
  if index < 0 || index >= self.rates.length() {
    raise @core.InvalidArgument(
      "rate row \{index} is out of range for \{self.rates.length()} epochs",
    )
  }
  self.rates[index]
}

///|
/// `epoch,loss,accuracy,rate` -- the rate column is the whole point of the run, so
/// it is exported next to the loss it reacted to.
pub fn PlateauFitReport::to_csv(
  self : PlateauFitReport,
) -> String raise @core.TorchError {
  let lines : Array[String] = ["epoch,loss,accuracy,rate"]
  for i in 0..<self.rates.length() {
    let accuracy = match self.history.metric_at(i) {
      Some(value) => value.to_string()
      None => ""
    }
    lines.push(
      "\{i},\{self.history.loss_at(i).to_string()},\{accuracy},\{self.rates[i].to_string()}",
    )
  }
  lines.join("\n")
}

///|
/// Runs `epochs` epochs, letting the training loss decide when to lower the rate.
///
/// `base_rate` is where the run starts; the optimizer's current rate is overwritten
/// so the reported rate column is the rate that actually ran. The decision to lower
/// is taken after an epoch from the loss of that epoch, and it applies to the
/// *next* one, which is why a reduction at epoch `k` shows up in `rate_at(k + 1)`
/// rather than at `k`: the epoch that produced the evidence cannot also act on it.
/// `final_rate` is therefore the rate the run would use next, and it can differ
/// from `rate_at(epochs_run - 1)` by exactly one pending reduction.
pub fn fit_plateau(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  base_rate~ : Double,
  factor~ : Double = 0.5,
  patience~ : Int32 = 2,
  min_lr~ : Double = 0.0,
  cooldown~ : Int32 = 0,
  batch_size~ : Int32 = 32,
  drop_last~ : Bool = false,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
  seed? : Int32,
) -> PlateauFitReport raise @core.TorchError {
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit_plateau epochs must be non-negative, got \{epochs}",
    )
  }
  let plateau = @optim.ReduceLROnPlateau::new(
    base_rate,
    factor~,
    patience~,
    min_lr~,
    cooldown~,
  )
  let curve = History::new()
  let rates : Array[Double] = []
  let mut run = 0
  for index in 0..<epochs {
    optimizer.set_learning_rate(plateau.lr())
    rates.push(plateau.lr())
    let report = if seed is Some(base) {
      train_epoch(
        model,
        optimizer,
        inputs,
        targets,
        batch_size~,
        seed=base + index,
        drop_last~,
        epoch=index,
        clip_norm~,
        on_nonfinite~,
      )
    } else {
      train_epoch(
        model,
        optimizer,
        inputs,
        targets,
        batch_size~,
        drop_last~,
        epoch=index,
        clip_norm~,
        on_nonfinite~,
      )
    }
    ignore(curve.append(loss=report.loss(), metric=report.accuracy()))
    run = run + 1
    ignore(plateau.observe(report.loss()))
  }
  optimizer.set_learning_rate(plateau.lr())
  {
    history: curve,
    rates,
    epochs_run: run,
    reductions: plateau.reductions(),
    final_rate: plateau.lr(),
    best_loss: plateau.best_metric(),
  }
}
