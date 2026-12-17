///|
/// Learning-rate search under a memory ceiling.
///
/// `sweep_rate` tries each rate in turn, restoring the anchor parameters before every
/// trial so the only difference between rows is the rate. Every trial is a
/// `fit_validated` run, which means every trial is also a place where batch 64 may
/// not fit: the search is exactly the situation where a caller cannot simply raise
/// `batch_size` to make the sweep quick.
///
/// So the accumulated form only has to forward `micro_batch`. The interesting claim
/// is stronger than the usual equality, though: because the accumulated step lands
/// on the same parameters as the whole-batch step, the *ranking* of the candidates
/// cannot depend on how the batch was cut. Two runs with different slice widths pick
/// the same winner, and the reported validation losses agree to rounding.
///
/// The winner is still validated on the same held-out rows, so a rate that only looks
/// good because it was measured on slices would not survive: the validation half never
/// sees a gradient.
pub fn sweep_rate_accum(
  model : &@nn.Module,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  rates : Array[Double],
  epochs~ : Int32,
  micro_batch~ : Int32,
  every~ : Int32 = 4,
  patience~ : Int32 = 3,
  min_delta~ : Double = 0.0,
  batch_size~ : Int32 = 32,
  seed? : Int32,
) -> RateSweep raise @core.TorchError {
  if rates.length() == 0 {
    raise @core.InvalidArgument("sweep_rate_accum needs at least one rate")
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
      fit_validated_accum(
        model,
        o,
        inputs,
        targets,
        epochs~,
        every~,
        patience~,
        min_delta~,
        batch_size~,
        micro_batch~,
        seed=base,
      )
    } else {
      fit_validated_accum(
        model,
        o,
        inputs,
        targets,
        epochs~,
        every~,
        patience~,
        min_delta~,
        batch_size~,
        micro_batch~,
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
