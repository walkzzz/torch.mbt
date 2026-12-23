///|
/// What a budgeted fit did: the curve it built, how many epochs it actually ran,
/// and which epoch it considers best.
pub struct EarlyFitReport {
  history : History
  epochs_run : Int32
  stopped : Bool
  best_loss : Double
  best_epoch : Int32
  restored : Bool
}

///|
pub fn EarlyFitReport::history(self : EarlyFitReport) -> History {
  self.history
}

///|
pub fn EarlyFitReport::epochs_run(self : EarlyFitReport) -> Int32 {
  self.epochs_run
}

///|
pub fn EarlyFitReport::stopped(self : EarlyFitReport) -> Bool {
  self.stopped
}

///|
pub fn EarlyFitReport::best_loss(self : EarlyFitReport) -> Double {
  self.best_loss
}

///|
pub fn EarlyFitReport::best_epoch(self : EarlyFitReport) -> Int32 {
  self.best_epoch
}

///|
pub fn EarlyFitReport::restored(self : EarlyFitReport) -> Bool {
  self.restored
}

///|
/// Fits until `epochs` are done or `patience` epochs stop improving.
///
/// `fit` answers "run this many epochs". A budget usually is not what you want:
/// running past the point where the loss stops moving spends compute and, worse,
/// leaves the model in a worse state than the best epoch did. This driver stops
/// on its own, keeps the best snapshot, and -- by default -- puts those weights
/// back before returning, so the model you get is the best one the run saw rather
/// than the last one.
///
/// `schedule` behaves as in `fit`: the rate of epoch `i` is written into the
/// optimizer before that epoch runs, so a run that stops early leaves the rate of the
/// last epoch it actually ran, not of the epoch it would have run next.
///
/// `restored` reports whether a rollback happened, because a caller who wants the
/// final epoch's weights (and only wanted the early stop) can ask for that with
/// `restore_best=false` and check the flag.
pub fn fit_early(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  patience~ : Int32 = 3,
  min_delta~ : Double = 0.0,
  batch_size~ : Int32 = 32,
  seed? : Int32,
  drop_last~ : Bool = false,
  restore_best~ : Bool = true,
  history? : History,
  schedule? : &@optim.LrSchedule,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> EarlyFitReport raise @core.TorchError {
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit_early epochs must be non-negative, got \{epochs}",
    )
  }
  let curve = match history {
    Some(existing) => existing
    None => History::new()
  }
  let stopper = EarlyStopping::new(patience~, min_delta~)
  let keeper = BestWeights::new()
  let params = model.parameters()
  let mut stopped = false
  let mut run = 0
  for _ in 0..<epochs {
    let index = curve.length()
    match schedule {
      Some(plan) => optimizer.set_learning_rate(plan.rate_at(index))
      None => ()
    }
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
    ignore(keeper.update(report.loss(), params))
    run = run + 1
    if stopper.update(report.loss()) {
      stopped = true
      break
    }
  }
  let restored = if restore_best && keeper.have_best() {
    ignore(keeper.restore(params))
    true
  } else {
    false
  }
  {
    history: curve,
    epochs_run: run,
    stopped,
    best_loss: keeper.best_loss(),
    best_epoch: keeper.best_epoch(),
    restored,
  }
}
