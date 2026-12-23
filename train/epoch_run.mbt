///|
/// One supervised epoch, end to end: shuffle, slice into batches, forward,
/// backward, step, and report.
///
/// Every example in this repository writes the same twelve-line loop, and every
/// one of them has to remember the same three things: zero the gradients before
/// the backward, average the loss over the batch, and count `step` once per batch
/// rather than once per sample. Getting the first one wrong gives a run that
/// trains on accumulated gradients; getting the third wrong makes any schedule
/// driven by `step` run at the wrong speed. That is a loop worth having once.
///
/// The caller keeps the epoch counter: this steps the optimizer
/// `batches_per_epoch` times and reports what happened, but it does not decide
/// when training ends. `epoch~` is accepted only so the report can say what it
/// ran for.

///|
pub struct EpochReport {
  /// Mean cross-entropy over the batches actually visited, weighted by batch size
  /// so the last partial batch does not count as much as a full one.
  loss : Double
  /// Fraction of samples whose argmax matched the label.
  accuracy : Double
  /// Batches visited, which is the number of optimizer steps taken.
  batches : Int32
  /// Samples visited.
  samples : Int32
  /// Batches dropped because their gradient was not finite (`on_nonfinite`).
  /// They are not counted in `loss`, `accuracy`, `grad_norm`, `samples` or
  /// `batches`: those describe the steps that were taken.
  skipped : Int32
  /// Epoch number echoed back from the call.
  epoch : Int32
  /// Mean of the gradient norms measured before any clipping, so a caller can see
  /// how close a run came to needing it.
  grad_norm : Double
}

///|
pub fn EpochReport::loss(self : EpochReport) -> Double {
  self.loss
}

///|
pub fn EpochReport::accuracy(self : EpochReport) -> Double {
  self.accuracy
}

///|
pub fn EpochReport::batches(self : EpochReport) -> Int32 {
  self.batches
}

///|
pub fn EpochReport::samples(self : EpochReport) -> Int32 {
  self.samples
}

///|
pub fn EpochReport::epoch(self : EpochReport) -> Int32 {
  self.epoch
}

///|
/// Batches dropped for a non-finite gradient. Zero unless the caller asked for
/// `on_nonfinite=SkipBatch`.
pub fn EpochReport::skipped(self : EpochReport) -> Int32 {
  self.skipped
}

///|
/// The gradient norm averaged over the batches of the epoch, taken *before* any
/// clipping. A run whose norm climbs epoch after epoch is diverging well before the
/// loss shows it.
pub fn EpochReport::grad_norm(self : EpochReport) -> Double {
  self.grad_norm
}

///|
/// Trains for one epoch over `inputs`/`targets` and returns what it measured.
///
/// `inputs` is `[samples, ...]`: anything from `[N, features]` to `[N, C, H, W]`,
/// since only the leading axis is treated as the batch. `targets` is `[N]` of class
/// indices, and the model has to return `[N, classes]` logits -- a convolutional
/// stack says so by ending in `Flatten` before its classifier. `drop_last` forwards to `epoch_batches`, so a caller can keep every batch
/// the same size at the cost of the remainder.
pub fn train_epoch(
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
) -> EpochReport raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "train_epoch expects [samples, ...] inputs, got rank \{inputs.rank()}",
    )
  }
  let samples = inputs.shape[0]
  if targets.numel() != samples {
    raise @core.ShapeMismatch(
      "train_epoch has \{samples} inputs and \{targets.numel()} labels",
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
  for batch in batches {
    let count = batch.length()
    if count == 0 {
      continue
    }
    let xs = @ops.take_rows(inputs, batch)
    let ys = @ops.take_rows(targets, batch)
    @tensor.zero_grads(params)
    let logits = model.forward(xs)
    let loss = @ops.cross_entropy(logits, ys)
    loss.backward()
    // Measured before clipping: the caller wants to know how big the gradient was,
    // not how big it was allowed to be.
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
    sum_loss = sum_loss + loss.data[0] * count.to_double()
    let predicted = row_argmax(logits)
    let mut hits = 0
    for i, label in predicted {
      if label == targets_i32(ys, i) {
        hits = hits + 1
      }
    }
    sum_correct = sum_correct + hits.to_double()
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
    accuracy: if visited == 0 {
      0.0
    } else {
      sum_correct / total
    },
    batches: batches.length() - skipped,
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
/// The norm of the whole gradient vector, taken over every parameter that has one.
fn total_grad_norm(params : Array[@tensor.Tensor]) -> Double {
  let mut total = 0.0
  for p in params {
    match p.grad {
      Some(values) =>
        for v in values {
          total = total + v * v
        }
      None => ()
    }
  }
  total.sqrt()
}

///|
/// Reads one label out of a target buffer without asking whether it is a whole
/// number.
///
/// That is allowed here and only here: the three remaining callers (`fit`'s
/// accuracy, `evaluate` and the accumulation driver) all compute a loss over the
/// same batch first, and `cross_entropy` / `nll_loss` refuse a fractional label
/// before this is reached. The standalone readers -- `accuracy`,
/// `top_k_accuracy`, `confusion_matrix` -- go through `whole_class` instead,
/// because they have no loss in front of them.
fn targets_i32(targets : @tensor.Tensor, index : Int32) -> Int32 {
  targets.data[index].to_int()
}
