///|
/// The result of measuring a model on a dataset, without training it.
///
/// `loss` is the mean cross-entropy over every sample visited, `accuracy` the
/// fraction of rows whose argmax matched the label.
pub struct EvalReport {
  loss : Double
  accuracy : Double
  samples : Int32
  batches : Int32
}

///|
pub fn EvalReport::loss(self : EvalReport) -> Double {
  self.loss
}

///|
pub fn EvalReport::accuracy(self : EvalReport) -> Double {
  self.accuracy
}

///|
pub fn EvalReport::samples(self : EvalReport) -> Int32 {
  self.samples
}

///|
pub fn EvalReport::batches(self : EvalReport) -> Int32 {
  self.batches
}

///|
/// Measures `model` on `inputs`/`targets` without touching its parameters.
///
/// Three things separate a measurement from an epoch: the batches are not
/// shuffled, so two calls on the same data agree; gradients are not recorded, so
/// nothing accumulates; and no optimizer step happens. The loop runs inside
/// `core.no_grad`, which is the same switch `torch.no_grad` provides.
///
/// Mode is the caller's business: this function does not change it, so pass a
/// model that is already in the mode you want to measure. `set_training(false)`
/// gives inference-mode numbers (BatchNorm on running statistics, Dropout off);
/// leaving it in training mode measures the stochastic model instead. Restoring
/// nothing is deliberate -- a measurement silently changing the model's mode is
/// the kind of side effect that makes a validation number hard to trust.
pub fn evaluate(
  model : &@nn.Module,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  batch_size~ : Int32 = 256,
  drop_last~ : Bool = false,
) -> EvalReport raise @core.TorchError {
  if inputs.rank() != 2 {
    raise @core.InvalidArgument(
      "evaluate expects a [N, features] input, got rank \{inputs.rank()}",
    )
  }
  let samples = inputs.shape[0]
  if targets.numel() != samples {
    raise @core.ShapeMismatch(
      "evaluate needs one target per row: \{targets.numel()} vs \{samples}",
    )
  }
  if batch_size <= 0 {
    raise @core.InvalidArgument(
      "evaluate batch_size must be positive, got \{batch_size}",
    )
  }
  let batches = epoch_batches(samples, batch_size~, drop_last~)
  let body : () -> EvalReport raise @core.TorchError = () => {
    let mut total_loss = 0.0
    let mut correct = 0
    let mut visited = 0
    for batch in batches {
      let xs = @ops.take_rows(inputs, batch)
      let ys = @ops.take_rows(targets, batch)
      let logits = model.forward(xs)
      let loss = @ops.cross_entropy(logits, ys)
      let count = batch.length()
      total_loss = total_loss + loss.data[0] * count.to_double()
      let predicted = row_argmax(logits)
      for i, index in predicted {
        if targets_i32(targets, batch[i]) == index {
          correct = correct + 1
        }
      }
      visited = visited + count
    }
    if visited == 0 {
      raise @core.InvalidArgument("evaluate visited no samples")
    }
    {
      loss: total_loss / visited.to_double(),
      accuracy: correct.to_double() / visited.to_double(),
      samples: visited,
      batches: batches.length(),
    }
  }
  @core.no_grad(body)
}
