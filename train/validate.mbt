///|
/// A fit supervised by a validation split instead of the training loss.
///
/// `history` records the training loss of each epoch (that is what `History`
/// holds); `val_losses` records the validation loss of the same epoch, so the two
/// curves can be compared row by row. Everything else describes the run: how far
/// it got, whether it stopped early, which epoch it kept, and how both sides score
/// once the best snapshot is back in place.
pub struct ValidatedFitReport {
  history : History
  val_losses : Array[Double]
  epochs_run : Int32
  stopped : Bool
  best_epoch : Int32
  best_val_loss : Double
  train_accuracy : Double
  val_accuracy : Double
  restored : Bool
}

///|
pub fn ValidatedFitReport::history(self : ValidatedFitReport) -> History {
  self.history
}

///|
pub fn ValidatedFitReport::val_loss_at(
  self : ValidatedFitReport,
  index : Int32,
) -> Double raise @core.TorchError {
  if index < 0 || index >= self.val_losses.length() {
    raise @core.InvalidArgument(
      "validation row \{index} is out of range for \{self.val_losses.length()} epochs",
    )
  }
  self.val_losses[index]
}

///|
pub fn ValidatedFitReport::val_losses(self : ValidatedFitReport) -> Int32 {
  self.val_losses.length()
}

///|
pub fn ValidatedFitReport::epochs_run(self : ValidatedFitReport) -> Int32 {
  self.epochs_run
}

///|
pub fn ValidatedFitReport::stopped(self : ValidatedFitReport) -> Bool {
  self.stopped
}

///|
pub fn ValidatedFitReport::best_epoch(self : ValidatedFitReport) -> Int32 {
  self.best_epoch
}

///|
pub fn ValidatedFitReport::best_val_loss(self : ValidatedFitReport) -> Double {
  self.best_val_loss
}

///|
pub fn ValidatedFitReport::train_accuracy(self : ValidatedFitReport) -> Double {
  self.train_accuracy
}

///|
pub fn ValidatedFitReport::val_accuracy(self : ValidatedFitReport) -> Double {
  self.val_accuracy
}

///|
/// Both curves as CSV: `epoch,train_loss,val_loss,train_accuracy`.
///
/// `History::to_csv` cannot express this on its own -- it pairs one loss with one
/// metric, and here the second number of interest is another loss. Reporting a
/// validation-driven run means printing the two side by side, which is what this
/// is for.
pub fn ValidatedFitReport::to_csv(
  self : ValidatedFitReport,
) -> String raise @core.TorchError {
  let lines : Array[String] = ["epoch,train_loss,val_loss,train_accuracy"]
  for i in 0..<self.val_losses.length() {
    let accuracy = match self.history.metric_at(i) {
      Some(value) => value.to_string()
      None => ""
    }
    lines.push(
      "\{i},\{self.history.loss_at(i).to_string()},\{self.val_losses[i].to_string()},\{accuracy}",
    )
  }
  lines.join("\n")
}

///|
pub fn ValidatedFitReport::restored(self : ValidatedFitReport) -> Bool {
  self.restored
}

///|
/// Fits on a training split while watching a validation split, and keeps the
/// epoch the *validation* loss liked best.
///
/// This is the difference from `fit_early`: that one monitors the training loss,
/// which is the number the model is being optimised towards and therefore the
/// number most likely to keep improving after generalisation has stopped. Here the
/// stopping decision and the snapshot decision both read the held-out loss, and the
/// training loss is recorded only so the two curves can be compared afterwards.
///
/// Rows are partitioned by index (`i % every == 0` is validation), so the split is
/// reproducible and disjoint. Validation is measured with `evaluate` under
/// `no_grad` in inference mode, since a training-mode measurement would score a
/// different function than the one being kept. The model is left in inference mode
/// after the final measurement.
pub fn fit_validated(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  every~ : Int32 = 4,
  patience~ : Int32 = 3,
  min_delta~ : Double = 0.0,
  batch_size~ : Int32 = 32,
  seed? : Int32,
  drop_last~ : Bool = false,
  restore_best~ : Bool = true,
  schedule? : &@optim.LrSchedule,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> ValidatedFitReport raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "fit_validated expects an [N, ...] input, got rank \{inputs.rank()}",
    )
  }
  if every <= 1 {
    raise @core.InvalidArgument(
      "fit_validated needs every > 1 to leave a training split, got \{every}",
    )
  }
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit_validated epochs must be non-negative, got \{epochs}",
    )
  }
  let samples = inputs.shape[0]
  if targets.numel() != samples {
    raise @core.ShapeMismatch(
      "fit_validated needs one target per row: \{targets.numel()} vs \{samples}",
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
      "fit_validated split left \{train_rows.length()} training and \{val_rows.length()} validation rows",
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
      train_epoch(
        model,
        optimizer,
        train_x,
        train_y,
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
        train_x,
        train_y,
        batch_size~,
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
