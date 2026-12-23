///|
/// The one driver that decides its own learning rate, and what happens to it when
/// the batch no longer fits.
///
/// `fit_plateau` watches the training loss and halves the rate when it stops
/// improving. Nothing about that decision depends on how the batch was assembled --
/// it reads the epoch loss, which accumulation already reports as the size-weighted
/// mean over the logical batch. So the accumulated form only has to forward
/// `micro_batch` and let `train_epoch_accum` do the rest, which is why this file is
/// short and why its test is an equality: with `micro_batch == batch_size` the two
/// drivers must agree on the rate at every epoch, on how often it dropped, and on
/// the whole curve.
///
/// A learning-rate schedule that reacted to *slices* instead of epochs would be a
/// different algorithm; the point of keeping the decision at epoch granularity is
/// that slicing is a memory detail, not a change in what is being optimised.
pub fn fit_plateau_accum(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  base_rate~ : Double,
  micro_batch~ : Int32,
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
      "fit_plateau_accum epochs must be non-negative, got \{epochs}",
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
