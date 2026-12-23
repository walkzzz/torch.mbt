///|
/// A regression run supervised by a held-out split.
///
/// `fit_regression` optimizes and records; it has no opinion about whether the fit
/// is getting better for anyone but the training rows. That is exactly the decision
/// a validation split exists to make, and it is the same decision `fit_validated`
/// makes for a classifier -- the only difference is which loss is watched. Mean
/// squared error replaces cross-entropy, and there is no accuracy to report on
/// either side, since a real-valued target has nothing to match.

///|
pub struct RegressionValidatedReport {
  history : History
  val_mses : Array[Double]
  epochs_run : Int32
  stopped : Bool
  best_epoch : Int32
  best_val_mse : Double
  train_mse : Double
  val_mse : Double
  val_r2 : Double
  val_r2_defined : Bool
  restored : Bool
}

///|
pub fn RegressionValidatedReport::history(
  self : RegressionValidatedReport,
) -> History {
  self.history
}

///|
pub fn RegressionValidatedReport::epochs_run(
  self : RegressionValidatedReport,
) -> Int32 {
  self.epochs_run
}

///|
pub fn RegressionValidatedReport::stopped(
  self : RegressionValidatedReport,
) -> Bool {
  self.stopped
}

///|
pub fn RegressionValidatedReport::best_epoch(
  self : RegressionValidatedReport,
) -> Int32 {
  self.best_epoch
}

///|
pub fn RegressionValidatedReport::best_val_mse(
  self : RegressionValidatedReport,
) -> Double {
  self.best_val_mse
}

///|
/// Mean squared error over the training split, measured after the best snapshot was
/// put back.
pub fn RegressionValidatedReport::train_mse(
  self : RegressionValidatedReport,
) -> Double {
  self.train_mse
}

///|
pub fn RegressionValidatedReport::val_mse(
  self : RegressionValidatedReport,
) -> Double {
  self.val_mse
}

///|
/// `r2` on the validation split, with the same caveat `evaluate_regression` has:
/// on constant targets there is no variance to explain, so this reads 0 and
/// `val_r2_defined` says whether that was a real answer.
pub fn RegressionValidatedReport::val_r2(
  self : RegressionValidatedReport,
) -> Double {
  self.val_r2
}

///|
pub fn RegressionValidatedReport::val_r2_defined(
  self : RegressionValidatedReport,
) -> Bool {
  self.val_r2_defined
}

///|
pub fn RegressionValidatedReport::val_mse_at(
  self : RegressionValidatedReport,
  index : Int32,
) -> Double raise @core.TorchError {
  if index < 0 || index >= self.val_mses.length() {
    raise @core.InvalidArgument(
      "validation row \{index} is out of range for \{self.val_mses.length()} epochs",
    )
  }
  self.val_mses[index]
}

///|
pub fn RegressionValidatedReport::val_losses(
  self : RegressionValidatedReport,
) -> Int32 {
  self.val_mses.length()
}

///|
pub fn RegressionValidatedReport::restored(
  self : RegressionValidatedReport,
) -> Bool {
  self.restored
}

///|
/// Both curves as CSV: `epoch,train_mse,val_mse`. Two losses, no accuracy column --
/// the third column a classification report carries has no meaning here, and an
/// empty column would only invite a reader to fill it in.
pub fn RegressionValidatedReport::to_csv(
  self : RegressionValidatedReport,
) -> String raise @core.TorchError {
  let lines : Array[String] = ["epoch,train_mse,val_mse"]
  for i in 0..<self.val_mses.length() {
    lines.push(
      "\{i},\{self.history.loss_at(i).to_string()},\{self.val_mses[i].to_string()}",
    )
  }
  lines.join("\n")
}

///|
/// Fits a regression model while watching a held-out split, and keeps the epoch the
/// validation error liked best.
///
/// Rows are partitioned by index (`i % every == 0` is validation), the same
/// deterministic split `fit_validated` uses, so the two drivers can be compared on
/// one dataset. The stopping rule reads validation MSE and ignores the training
/// curve entirely: a regression fit that keeps lowering its training error while
/// the held-out error climbs has already told you what it is doing.
pub fn fit_regression_validated(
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
) -> RegressionValidatedReport raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "fit_regression_validated expects an [N, ...] input, got rank \{inputs.rank()}",
    )
  }
  if every <= 1 {
    raise @core.InvalidArgument(
      "fit_regression_validated needs every > 1 to leave a training split, got \{every}",
    )
  }
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit_regression_validated epochs must be non-negative, got \{epochs}",
    )
  }
  let samples = inputs.shape[0]
  if targets.shape[0] != samples {
    raise @core.ShapeMismatch(
      "fit_regression_validated needs one target row per input: \{targets.shape[0]} vs \{samples}",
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
      "fit_regression_validated split left \{train_rows.length()} training and \{val_rows.length()} validation rows",
    )
  }
  let train_x = @ops.take_rows(inputs, train_rows)
  let train_y = @ops.take_rows(targets, train_rows)
  let val_x = @ops.take_rows(inputs, val_rows)
  let val_y = @ops.take_rows(targets, val_rows)
  let curve = History::new()
  let val_mses : Array[Double] = []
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
      train_epoch_mse(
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
      train_epoch_mse(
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
    ignore(curve.append(loss=report.loss()))
    model.set_training(false)
    let val = evaluate_regression(model, val_x, val_y, batch_size~, drop_last~)
    model.set_training(true)
    val_mses.push(val.mse())
    ignore(keeper.update(val.mse(), params))
    run = run + 1
    if stopper.update(val.mse()) {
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
  let train = evaluate_regression(
    model,
    train_x,
    train_y,
    batch_size~,
    drop_last~,
  )
  let val = evaluate_regression(model, val_x, val_y, batch_size~, drop_last~)
  {
    history: curve,
    val_mses,
    epochs_run: run,
    stopped,
    best_epoch: keeper.best_epoch(),
    best_val_mse: keeper.best_loss(),
    train_mse: train.mse(),
    val_mse: val.mse(),
    val_r2: val.r2(),
    val_r2_defined: val.r2_defined(),
    restored,
  }
}
