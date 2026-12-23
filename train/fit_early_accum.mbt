///|
/// Early stopping, with the batch assembled from slices.
///
/// `fit_early` stops when the training loss stops improving and keeps the best
/// snapshot it saw. Both of those are epoch-level ideas: the loss it watches is the
/// epoch's size-weighted mean, and the snapshot is taken between epochs. Slicing
/// therefore only changes how an epoch is computed, not what the stopper sees -- the
/// same relationship `fit_plateau_accum` has to its schedule.
///
/// The test worth having here is again an equality, but a sharper one: the number of
/// epochs run, where the run stopped, which epoch was best, whether the snapshot came
/// back, and the curve. A driver that stopped one epoch early would satisfy a
/// "loss went down" check and fail this one.
pub fn fit_early_accum(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  micro_batch~ : Int32,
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
      "fit_early_accum epochs must be non-negative, got \{epochs}",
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
      train_epoch_accum(
        model,
        optimizer,
        inputs,
        targets,
        batch_size~,
        micro_batch~,
        seed=base + index,
        drop_last~,
        epoch=index,
        clip_norm~,
        on_nonfinite~,
      )
    } else {
      train_epoch_accum(
        model,
        optimizer,
        inputs,
        targets,
        batch_size~,
        micro_batch~,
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
