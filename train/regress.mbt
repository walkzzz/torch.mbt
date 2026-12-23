///|
/// Regression, as opposed to classification.
///
/// Everything the package did until now ended in `cross_entropy` over `[N]`
/// integer labels, which is why `EpochReport` carries an accuracy. A model that
/// predicts a number has neither a label to compare against nor an argmax to
/// take: the target is `[N, ...]` of the same shape as the output, the loss is
/// mean squared error over every element, and the honest summary of a fit is how
/// much of the target's variance survived -- not what fraction of rows "matched".
///
/// The three numbers here are deliberately different views. `mse` is what the
/// optimizer minimized, in squared units. `mae` is in the target's own units, so
/// it can be read out loud. `r2` is scale-free: 1 means the predictions reproduce
/// the targets exactly, 0 means no better than always predicting the mean, and
/// negative means worse than that -- which is a real outcome worth reporting
/// rather than clamping away.

///|
pub struct RegressionEval {
  mse : Double
  mae : Double
  r2 : Double
  r2_defined : Bool
  samples : Int32
  elements : Int32
  batches : Int32
}

///|
/// Mean squared error, the quantity regression training minimizes.
pub fn RegressionEval::mse(self : RegressionEval) -> Double {
  self.mse
}

///|
/// Root of the mean squared error, back in the target's units.
pub fn RegressionEval::rmse(self : RegressionEval) -> Double {
  self.mse.sqrt()
}

///|
/// Mean absolute error, also in the target's units but less swayed by one large
/// miss than the RMSE is.
pub fn RegressionEval::mae(self : RegressionEval) -> Double {
  self.mae
}

///|
/// One minus the ratio of residual to total variance. Negative values are
/// returned as they are: a model worse than the mean deserves to look worse.
pub fn RegressionEval::r2(self : RegressionEval) -> Double {
  self.r2
}

///|
/// Whether `r2` means anything. Constant targets have no variance to explain, so
/// the ratio is 0/0; the field is then 0.0 and this says so, instead of inventing
/// a perfect score or a NaN that would spread through later arithmetic.
pub fn RegressionEval::r2_defined(self : RegressionEval) -> Bool {
  self.r2_defined
}

///|
pub fn RegressionEval::samples(self : RegressionEval) -> Int32 {
  self.samples
}

///|
/// Target elements scored, which is `samples` times the number of outputs per
/// sample. A `[N, 3]` regression counts `3N`.
pub fn RegressionEval::elements(self : RegressionEval) -> Int32 {
  self.elements
}

///|
pub fn RegressionEval::batches(self : RegressionEval) -> Int32 {
  self.batches
}

///|
/// What one regression epoch measured. Same shape as `EpochReport` minus the
/// accuracy, plus the gradient norm the classifier side reports as well.
pub struct RegressionEpoch {
  loss : Double
  grad_norm : Double
  batches : Int32
  samples : Int32
  /// Batches dropped for a non-finite gradient; zero unless `on_nonfinite=SkipBatch`.
  skipped : Int32
  epoch : Int32
}

///|
pub fn RegressionEpoch::loss(self : RegressionEpoch) -> Double {
  self.loss
}

///|
pub fn RegressionEpoch::grad_norm(self : RegressionEpoch) -> Double {
  self.grad_norm
}

///|
pub fn RegressionEpoch::batches(self : RegressionEpoch) -> Int32 {
  self.batches
}

///|
pub fn RegressionEpoch::samples(self : RegressionEpoch) -> Int32 {
  self.samples
}

///|
pub fn RegressionEpoch::epoch(self : RegressionEpoch) -> Int32 {
  self.epoch
}

///|
/// Batches dropped for a non-finite gradient; zero unless `on_nonfinite=SkipBatch`.
pub fn RegressionEpoch::skipped(self : RegressionEpoch) -> Int32 {
  self.skipped
}

///|
/// Whether two shapes match exactly. Broadcasting would let a `[N, 1]` prediction
/// pass as a `[N, 3]` target and quietly score each output against the same
/// number, so the shapes are compared element by element instead of trusting
/// `sub` to notice.
fn same_shape(a : @tensor.Tensor, b : @tensor.Tensor) -> Bool {
  if a.rank() != b.rank() {
    return false
  }
  let mut i = 0
  while i < a.rank() {
    if a.shape[i] != b.shape[i] {
      return false
    }
    i = i + 1
  }
  true
}

///|
/// Measures a regression model without training it.
///
/// The target tensor is read twice on purpose: once up front for its mean and
/// total sum of squares, which `r2` needs and which does not depend on the model,
/// and once per batch for the residuals. That keeps the statistics exact over the
/// whole dataset while still running the model batch by batch, so a big dataset
/// does not have to fit in one forward pass.
///
/// Like `evaluate`, it does not change the model's mode and runs under
/// `core.no_grad`.
pub fn evaluate_regression(
  model : &@nn.Module,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  batch_size~ : Int32 = 256,
  drop_last~ : Bool = false,
) -> RegressionEval raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "evaluate_regression expects an [N, ...] input, got rank \{inputs.rank()}",
    )
  }
  if batch_size <= 0 {
    raise @core.InvalidArgument(
      "evaluate_regression batch_size must be positive, got \{batch_size}",
    )
  }
  let samples = inputs.shape[0]
  if targets.shape[0] != samples {
    raise @core.ShapeMismatch(
      "evaluate_regression needs one target row per input: \{targets.shape[0]} vs \{samples}",
    )
  }
  let batches = epoch_batches(samples, batch_size~, drop_last~)
  let body : () -> RegressionEval raise @core.TorchError = () => {
    let total = targets.numel().to_double()
    let mut target_sum = 0.0
    for v in targets.data {
      target_sum = target_sum + v
    }
    let target_mean = target_sum / total
    let mut ss_tot = 0.0
    for v in targets.data {
      let d = v - target_mean
      ss_tot = ss_tot + d * d
    }
    let mut ss_res = 0.0
    let mut sum_abs = 0.0
    let mut elements = 0
    for batch in batches {
      let xs = @ops.take_rows(inputs, batch)
      let ys = @ops.take_rows(targets, batch)
      let predicted = model.forward(xs)
      if !same_shape(predicted, ys) {
        raise @core.ShapeMismatch(
          "evaluate_regression: the model returned \{predicted.numel()} values for a \{ys.numel()}-value target",
        )
      }
      for i, value in predicted.data {
        let d = value - ys.data[i]
        ss_res = ss_res + d * d
        let size = if d < 0.0 { -d } else { d }
        sum_abs = sum_abs + size
      }
      elements = elements + predicted.numel()
    }
    if elements == 0 {
      raise @core.InvalidArgument("evaluate_regression visited no samples")
    }
    let n = elements.to_double()
    {
      mse: ss_res / n,
      mae: sum_abs / n,
      r2: if ss_tot > 0.0 {
        1.0 - ss_res / ss_tot
      } else {
        0.0
      },
      r2_defined: ss_tot > 0.0,
      samples,
      elements,
      batches: batches.length(),
    }
  }
  @core.no_grad(body)
}

///|
/// One epoch of regression training: shuffle, forward, mean squared error,
/// backward, clip if asked, step.
///
/// The loss reported is weighted by sample count, so a short final batch counts
/// for less than a full one -- the same convention `train_epoch` uses, which keeps
/// the number comparable across epochs with different batch layouts.
pub fn train_epoch_mse(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  batch_size~ : Int32 = 32,
  seed? : Int32,
  drop_last~ : Bool = false,
  epoch~ : Int32 = 0,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> RegressionEpoch raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "train_epoch_mse expects [samples, ...] inputs, got rank \{inputs.rank()}",
    )
  }
  let samples = inputs.shape[0]
  if targets.shape[0] != samples {
    raise @core.ShapeMismatch(
      "train_epoch_mse has \{samples} inputs and \{targets.shape[0]} target rows",
    )
  }
  let batches = if seed is Some(value) {
    epoch_batches(samples, batch_size~, seed=value, drop_last~)
  } else {
    epoch_batches(samples, batch_size~, drop_last~)
  }
  let params = model.parameters()
  let mut sum_loss = 0.0
  let mut sum_norm = 0.0
  let mut visited = 0
  let mut skipped = 0
  for batch in batches {
    let count = batch.length()
    if count == 0 {
      continue
    }
    let xs = @ops.take_rows(inputs, batch)
    let ys = @ops.take_rows(targets, batch)
    @tensor.zero_grads(params)
    let predicted = model.forward(xs)
    if !same_shape(predicted, ys) {
      raise @core.ShapeMismatch(
        "train_epoch_mse: the model returned \{predicted.numel()} values for a \{ys.numel()}-value target",
      )
    }
    let loss = @ops.mse_loss(predicted, ys)
    loss.backward()
    let norm = total_grad_norm(params)
    if clip_norm > 0.0 {
      ignore(@optim.clip_grad_norm(params, clip_norm))
    }
    // The norm is what the optimiser is about to apply. A non-finite one cannot be
    // stepped: `w - lr * inf` is `-inf`, and the run never comes back. What should
    // happen instead is the caller's call, not the driver's.
    if !norm_is_finite(norm) {
      match on_nonfinite {
        Step => ()
        SkipBatch => {
          skipped = skipped + 1
          continue
        }
        ZeroGrads => @tensor.zero_grads(params)
      }
    }
    optimizer.step()
    sum_loss = sum_loss + loss.data[0] * count.to_double()
    sum_norm = sum_norm + norm * count.to_double()
    visited = visited + count
  }
  let total = visited.to_double()
  {
    loss: if visited == 0 {
      0.0
    } else {
      sum_loss / total
    },
    grad_norm: if visited == 0 {
      0.0
    } else {
      sum_norm / total
    },
    batches: batches.length() - skipped,
    samples: visited,
    skipped,
    epoch,
  }
}

///|
/// Trains a regression model for `epochs` epochs and records the per-epoch mean
/// squared error in a `History`.
///
/// The history stores the epoch loss in its `loss` column and leaves `metric`
/// empty: accuracy has no meaning here, and filling the column with something
/// else would make the two kinds of run look alike in a CSV. Use
/// `evaluate_regression` afterwards when the score, not the curve, is the point.
///
/// An optional `schedule` is replayed exactly as `fit` does -- the epoch index is
/// the history length, so resuming an existing history continues the schedule
/// where it left off.
pub fn fit_regression(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  batch_size~ : Int32 = 32,
  seed? : Int32,
  drop_last~ : Bool = false,
  history? : History,
  schedule? : &@optim.LrSchedule,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> History raise @core.TorchError {
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit_regression epochs must be non-negative, got \{epochs}",
    )
  }
  let curve = match history {
    Some(existing) => existing
    None => History::new()
  }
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
      train_epoch_mse(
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
    ignore(curve.append(loss=report.loss))
  }
  curve
}
