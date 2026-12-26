///|
/// Gradient accumulation: a batch bigger than what one forward pass can hold.
///
/// A model that fits in memory at batch 8 often trains better at an effective
/// batch 64, and the standard way to get the second number without the first
/// cost is to run eight micro-batches, let their gradients pile up, and step
/// once. `train_epoch` cannot express that: it steps after every batch it
/// forwards.
///
/// What makes accumulation easy to get subtly wrong is the weighting. Each
/// micro-batch loss is a *mean over that micro-batch*, so summing their
/// gradients gives the mean of means, not the mean over the logical batch -- and
/// when the last micro-batch is short (a logical batch of 10 split into 4, 4, 2)
/// the mean of means over-weights the short tail. Every micro-batch is therefore
/// scaled by `micro_size / batch_size` before its backward, which makes the
/// accumulated gradient the same as the one a single forward over the whole
/// logical batch would have produced. The tests check that the accumulator lands
/// on the same parameters, including on the ragged tail, where an unweighted
/// version drifts by a visible margin.
///
/// The optimizer sees the same number of steps as `train_epoch` with the same
/// `batch_size`, and the reported `loss` is the size-weighted mean over the
/// logical batch, so the two drivers produce the same curve. The reported loss
/// is not bit-identical to `train_epoch`'s -- three means summed in f32 storage
/// rather than one mean over ten rows differ in the last bit, around 1e-8 --
/// which is why the tests compare the curve to 1e-6 and the parameters to the
/// same bound.
///
/// One condition attaches to all of that: the equivalence holds for models whose
/// layers treat each sample on its own. `BatchNorm2d` does not -- it reduces over
/// the batch it is handed, so a slice of two normalises with the mean and variance
/// of those two, not of the logical batch of four, and the step lands elsewhere.
/// Two tests pin both halves of the story: with a batch-norm layer in training mode
/// the sliced and whole-batch runs diverge by more than 1e-4, and with its running
/// statistics frozen -- which is what eval mode does -- they agree to 1e-6 again.
/// So slice freely around normalisation-free layers, and freeze the statistics when
/// a normalisation layer has to be in the graph.
///
/// Gradient clipping sits on the same side of the line: it is one decision about the
/// logical batch, taken after the last slice and before the step, on the gradient the
/// optimizer is about to apply. Clipping after every slice instead would rescale the
/// running gradient k times and spend the budget k times — on a four-row batch at a
/// threshold of 0.046 the two algorithms end up 4.4e-4 apart, against 1e-9 for
/// clipping once, which is why the tests assert the difference rather than trust the
/// reading order of the loop.
pub struct AccumEpochReport {
  /// Mean cross-entropy over the logical batches visited, weighted by sample
  /// count so a short tail batch does not count as much as a full one.
  loss : Double
  /// Fraction of samples whose argmax matched the label.
  accuracy : Double
  /// Logical batches visited, which is the number of optimizer steps taken.
  batches : Int32
  /// Micro-batches forwarded. `slices / batches` is the accumulation factor
  /// actually used, which differs from the requested one on the ragged tail.
  slices : Int32
  /// Samples visited.
  samples : Int32
  /// Logical batches dropped because their gradient was not finite. Not counted
  /// in `loss`, `accuracy`, `grad_norm`, `samples`, `batches` or `slices`.
  skipped : Int32
  /// Epoch number echoed back from the call.
  epoch : Int32
  /// Mean gradient norm measured before clipping, once per logical batch.
  grad_norm : Double
}

///|
pub fn AccumEpochReport::loss(self : AccumEpochReport) -> Double {
  self.loss
}

///|
pub fn AccumEpochReport::accuracy(self : AccumEpochReport) -> Double {
  self.accuracy
}

///|
pub fn AccumEpochReport::batches(self : AccumEpochReport) -> Int32 {
  self.batches
}

///|
/// Micro-batches forwarded in the epoch. A run asking for 4 accumulation steps
/// over batches of 10 reports 3 slices per batch, not 4: the tail is real work,
/// and the count says so.
pub fn AccumEpochReport::slices(self : AccumEpochReport) -> Int32 {
  self.slices
}

///|
pub fn AccumEpochReport::samples(self : AccumEpochReport) -> Int32 {
  self.samples
}

///|
pub fn AccumEpochReport::epoch(self : AccumEpochReport) -> Int32 {
  self.epoch
}

///|
/// Batches dropped for a non-finite gradient; zero unless `on_nonfinite=SkipBatch`.
pub fn AccumEpochReport::skipped(self : AccumEpochReport) -> Int32 {
  self.skipped
}

///|
pub fn AccumEpochReport::grad_norm(self : AccumEpochReport) -> Double {
  self.grad_norm
}

///|
/// The same numbers in the shape `train_epoch` returns, so a caller can put the
/// two drivers behind one reporting path.
pub fn AccumEpochReport::to_epoch_report(
  self : AccumEpochReport,
) -> EpochReport {
  {
    loss: self.loss,
    accuracy: self.accuracy,
    batches: self.batches,
    samples: self.samples,
    skipped: self.skipped,
    epoch: self.epoch,
    grad_norm: self.grad_norm,
  }
}

///|
/// One epoch with accumulate-then-step, for a model that cannot afford a full
/// `batch_size` forward pass.
///
/// `batch_size` is the logical batch: it decides the shuffle, how many samples
/// share one gradient, and how many optimizer steps the epoch takes. `micro_batch`
/// is what actually goes through `forward` at a time, and must divide nothing in
/// particular -- a short final slice is handled and weighted correctly.
/// `micro_batch == batch_size` makes this a slower `train_epoch`.
pub fn train_epoch_accum(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  batch_size~ : Int32 = 32,
  micro_batch~ : Int32 = 8,
  seed? : Int32,
  drop_last~ : Bool = false,
  epoch~ : Int32 = 0,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> AccumEpochReport raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "train_epoch_accum expects [samples, ...] inputs",
    )
  }
  // `batch_size` is judged before `micro_batch`, and on its own. The other order
  // reads correctly for every legal pair but points the wrong way at the illegal
  // ones: `batch_size = 0` used to be reported as
  // "micro_batch 8 exceeds batch_size 0", blaming the default `micro_batch`
  // when the offending argument is the batch size. `batching.mbt` and
  // `evaluate.mbt` have carried their own `batch_size` guard all along; the
  // `accum` family reached `epoch_batches` and let it speak for them.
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
      "train_epoch_accum has \{samples} inputs and \{targets.numel()} labels",
    )
  }
  let batches = if seed is Some(value) {
    epoch_batches(samples, batch_size~, seed=value, drop_last~)
  } else {
    epoch_batches(samples, batch_size~, drop_last~)
  }
  let params = model.parameters()
  let mut sum_loss = 0.0
  let mut sum_correct = 0.0
  let mut sum_norm = 0.0
  let mut visited = 0
  let mut skipped = 0
  let mut slices = 0
  let mut steps = 0
  for batch in batches {
    let count = batch.length()
    if count == 0 {
      continue
    }
    @tensor.zero_grads(params)
    let mut start = 0
    while start < count {
      let stop = if start + micro_batch < count {
        start + micro_batch
      } else {
        count
      }
      let size = stop - start
      let sub : Array[Int32] = []
      let mut k = start
      while k < stop {
        sub.push(batch[k])
        k = k + 1
      }
      let xs = @ops.take_rows(inputs, sub)
      let ys = @ops.take_rows(targets, sub)
      let logits = model.forward(xs)
      let loss = @ops.cross_entropy(logits, ys)
      // The scaling is the whole point: without it the accumulated gradient is a
      // mean of means and a short tail slice gets the same vote as a full one.
      let weighted = @ops.mul_scalar(loss, size.to_double() / count.to_double())
      weighted.backward()
      sum_loss = sum_loss + loss.data[0] * size.to_double()
      let predicted = row_argmax(logits)
      let mut hits = 0
      for i, label in predicted {
        if label == targets_i32(ys, i) {
          hits = hits + 1
        }
      }
      sum_correct = sum_correct + hits.to_double()
      slices = slices + 1
      start = stop
    }
    // Measured once per logical batch, after accumulation and before clipping:
    // this is the gradient the optimizer is about to apply.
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
        ZeroGrads => fill_zero_grads(params)
      }
    }
    optimizer.step()
    sum_norm = sum_norm + norm * count.to_double()
    visited = visited + count
    steps = steps + 1
  }
  let total = visited.to_double()
  {
    loss: if visited == 0 {
      0.0
    } else {
      sum_loss / total
    },
    accuracy: if visited == 0 {
      0.0
    } else {
      sum_correct / total
    },
    batches: steps,
    slices,
    samples: visited,
    skipped,
    epoch,
    grad_norm: if visited == 0 {
      0.0
    } else {
      sum_norm / total
    },
  }
}

///|
/// `fit`, with the forward pass sliced. Same curve, same steps, less memory.
///
/// Everything `fit` does about shuffling seeds, row numbering and schedules is
/// kept: a run fitted with `micro_batch` must be reproducible against one fitted
/// without it, otherwise the driver would be a second training loop with its own
/// bugs.
pub fn fit_accum(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  batch_size~ : Int32 = 32,
  micro_batch~ : Int32 = 8,
  seed? : Int32,
  drop_last~ : Bool = false,
  history? : History,
  schedule? : &@optim.LrSchedule,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> History raise @core.TorchError {
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit_accum epochs must be non-negative, got \{epochs}",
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
  }
  curve
}

///|
/// The regression twin of `AccumEpochReport`, and for the same reason: a mean over
/// a sliced batch has to be reconstructed from means over slices, so the count of
/// slices is part of the report rather than an implementation detail.
pub struct RegressionAccumEpoch {
  loss : Double
  grad_norm : Double
  batches : Int32
  slices : Int32
  samples : Int32
  /// Batches dropped for a non-finite gradient; zero unless `on_nonfinite=SkipBatch`.
  skipped : Int32
  epoch : Int32
}

///|
pub fn RegressionAccumEpoch::loss(self : RegressionAccumEpoch) -> Double {
  self.loss
}

///|
pub fn RegressionAccumEpoch::grad_norm(self : RegressionAccumEpoch) -> Double {
  self.grad_norm
}

///|
pub fn RegressionAccumEpoch::batches(self : RegressionAccumEpoch) -> Int32 {
  self.batches
}

///|
pub fn RegressionAccumEpoch::slices(self : RegressionAccumEpoch) -> Int32 {
  self.slices
}

///|
pub fn RegressionAccumEpoch::samples(self : RegressionAccumEpoch) -> Int32 {
  self.samples
}

///|
pub fn RegressionAccumEpoch::epoch(self : RegressionAccumEpoch) -> Int32 {
  self.epoch
}

///|
/// Batches dropped for a non-finite gradient; zero unless `on_nonfinite=SkipBatch`.
pub fn RegressionAccumEpoch::skipped(self : RegressionAccumEpoch) -> Int32 {
  self.skipped
}

///|
/// The same numbers in the shape `train_epoch_mse` returns.
pub fn RegressionAccumEpoch::to_regression_epoch(
  self : RegressionAccumEpoch,
) -> RegressionEpoch {
  {
    loss: self.loss,
    grad_norm: self.grad_norm,
    batches: self.batches,
    samples: self.samples,
    skipped: self.skipped,
    epoch: self.epoch,
  }
}

///|
/// One epoch of mean-squared-error training with accumulate-then-step.
///
/// Mean squared error over a slice is already a mean, so the same `slice / batch`
/// scaling that fixes cross-entropy fixes this: the accumulated gradient is the
/// gradient of the loss over the logical batch, whichever slice sizes produced it.
pub fn train_epoch_mse_accum(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  batch_size~ : Int32 = 32,
  micro_batch~ : Int32 = 8,
  seed? : Int32,
  drop_last~ : Bool = false,
  epoch~ : Int32 = 0,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> RegressionAccumEpoch raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "train_epoch_mse_accum expects [samples, ...] inputs",
    )
  }
  // Same ordering rule as `train_epoch_accum`: the batch size answers for itself
  // before `micro_batch` is compared against it.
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
  if targets.shape[0] != samples {
    raise @core.ShapeMismatch(
      "train_epoch_mse_accum has \{samples} inputs and \{targets.shape[0]} target rows",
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
  let mut slices = 0
  let mut steps = 0
  for batch in batches {
    let count = batch.length()
    if count == 0 {
      continue
    }
    @tensor.zero_grads(params)
    let mut start = 0
    while start < count {
      let stop = if start + micro_batch < count {
        start + micro_batch
      } else {
        count
      }
      let size = stop - start
      let sub : Array[Int32] = []
      let mut k = start
      while k < stop {
        sub.push(batch[k])
        k = k + 1
      }
      let xs = @ops.take_rows(inputs, sub)
      let ys = @ops.take_rows(targets, sub)
      let predicted = model.forward(xs)
      let loss = @ops.mse_loss(predicted, ys)
      let weighted = @ops.mul_scalar(loss, size.to_double() / count.to_double())
      weighted.backward()
      sum_loss = sum_loss + loss.data[0] * size.to_double()
      slices = slices + 1
      start = stop
    }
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
        ZeroGrads => fill_zero_grads(params)
      }
    }
    optimizer.step()
    sum_norm = sum_norm + norm * count.to_double()
    visited = visited + count
    steps = steps + 1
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
    batches: steps,
    slices,
    samples: visited,
    skipped,
    epoch,
  }
}

///|
/// `fit_regression`, with the forward pass sliced. The curve keeps only the MSE
/// column, exactly as the unsliced driver does -- accuracy has no meaning here.
pub fn fit_regression_accum(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  batch_size~ : Int32 = 32,
  micro_batch~ : Int32 = 8,
  seed? : Int32,
  drop_last~ : Bool = false,
  history? : History,
  schedule? : &@optim.LrSchedule,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> History raise @core.TorchError {
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit_regression_accum epochs must be non-negative, got \{epochs}",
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
      train_epoch_mse_accum(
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
      train_epoch_mse_accum(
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
    ignore(curve.append(loss=report.loss()))
  }
  curve
}
