///|
/// `fit_validated`, with the training forward pass sliced.
///
/// The held-out split, the early stop and the best-weights snapshot are the same
/// code paths as `fit_validated` -- only the training epoch changes, from
/// `train_epoch` to `train_epoch_accum`. That is the point of putting it here
/// rather than in a second copy of the driver: a slicing bug would otherwise have
/// to be found twice, and the two versions would drift apart at the first fix.
///
/// The report is `ValidatedFitReport`, deliberately: a sliced run answers exactly
/// the same questions about itself, so a caller can swap one driver for the other
/// and keep its reporting.
pub fn fit_validated_accum(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  every~ : Int32 = 4,
  patience~ : Int32 = 3,
  min_delta~ : Double = 0.0,
  batch_size~ : Int32 = 32,
  micro_batch~ : Int32 = 8,
  seed? : Int32,
  drop_last~ : Bool = false,
  restore_best~ : Bool = true,
  schedule? : &@optim.LrSchedule,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> ValidatedFitReport raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "fit_validated_accum expects an [N, ...] input, got rank \{inputs.rank()}",
    )
  }
  if every <= 1 {
    raise @core.InvalidArgument(
      "fit_validated_accum needs every > 1 to leave a training split, got \{every}",
    )
  }
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit_validated_accum epochs must be non-negative, got \{epochs}",
    )
  }
  // `batch_size` first, on its own: see the long note in `train/accum.mbt`.
  if batch_size <= 0 {
    raise @core.InvalidArgument(
      "batch_size must be positive, got \{batch_size}",
    )
  }
  if micro_batch <= 0 {
    raise @core.InvalidArgument(
      "micro_batch must be positive, got \{micro_batch}",
    )
  }
  if micro_batch > batch_size {
    raise @core.InvalidArgument(
      "micro_batch \{micro_batch} exceeds batch_size \{batch_size}",
    )
  }
  let samples = inputs.shape[0]
  if targets.numel() != samples {
    raise @core.ShapeMismatch(
      "fit_validated_accum needs one target per row: \{targets.numel()} vs \{samples}",
    )
  }
  let train_rows : Array[Int32] = []
  let val_rows : Array[Int32] = []
  for i in 0..<samples {
    if i % every == 0 {
      val_rows.push(i)
    } else {
      train_rows.push(i)
    }
  }
  if train_rows.length() == 0 || val_rows.length() == 0 {
    raise @core.InvalidArgument(
      "fit_validated_accum split left \{train_rows.length()} training and \{val_rows.length()} validation rows",
    )
  }
  let train_x = @ops.take_rows(inputs, train_rows)
  let train_y = @ops.take_rows(targets, train_rows)
  let val_x = @ops.take_rows(inputs, val_rows)
  let val_y = @ops.take_rows(targets, val_rows)
  let curve = History::new()
  let val_losses : Array[Double] = []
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
        train_x,
        train_y,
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
        train_x,
        train_y,
        batch_size~,
        micro_batch~,
        drop_last~,
        epoch=index,
        clip_norm~,
        on_nonfinite~,
      )
    }
    ignore(curve.append(loss=report.loss(), metric=report.accuracy()))
    model.set_training(false)
    let val = evaluate(model, val_x, val_y, batch_size~, drop_last~)
    model.set_training(true)
    val_losses.push(val.loss())
    ignore(keeper.update(val.loss(), params))
    run = run + 1
    if stopper.update(val.loss()) {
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
  model.set_training(false)
  let train = evaluate(model, train_x, train_y, batch_size~, drop_last~)
  let val = evaluate(model, val_x, val_y, batch_size~, drop_last~)
  {
    history: curve,
    val_losses,
    epochs_run: run,
    stopped,
    best_epoch: keeper.best_epoch(),
    best_val_loss: keeper.best_loss(),
    train_accuracy: train.accuracy(),
    val_accuracy: val.accuracy(),
    restored,
  }
}
