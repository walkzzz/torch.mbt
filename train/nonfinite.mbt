///|
/// What a training driver does with a batch whose gradient is not finite.
///
/// A backward pass can overflow: f32 storage saturates at `3.4e38`, so a
/// `(pred - target)^2` in the loss, or a `grad_out * x` in a matmul, can leave
/// `inf` or `NaN` in `grad`. Before 0.1.223 every driver discarded the number
/// `clip_grad_norm` returned (`ignore(clip_grad_norm(params, clip_norm))`) and
/// stepped anyway, so such a batch wrote `NaN` (through 0.1.221) or `inf` (from
/// 0.1.222) into every weight it touched -- and kept going.
///
/// The number is a decision, not a formality: the optimiser cannot recover from
/// a poisoned gradient, so the caller has to say what should happen instead. This
/// is that `instead`, and it is a parameter rather than a policy hidden inside the
/// driver, because the right answer depends on the run: a research loop may want
/// to stop and look at the batch, a long job may want to drop it and keep going.
pub enum NonfiniteGrad {
  /// Step anyway, exactly as 0.1.222 and every version before it did. The default,
  /// because a driver must not silently change what a training run computes; a
  /// caller who wants protection has to ask for it here.
  Step
  /// Drop the batch: no step, and nothing it produced enters the report -- the
  /// loss, accuracy, gradient norm and sample count only cover the batches that
  /// were actually applied. `skipped` counts what was dropped. The next batch
  /// starts from `zero_grads` as always, so the poison does not carry over.
  SkipBatch
  /// Zero the gradient, then step. The batch still counts (its loss was real), and
  /// the step is the one a zero gradient produces: with plain `SGD` the weights do
  /// not move, but a momentum or `Adam` state still decays and still moves them,
  /// and weight decay still pulls the weight toward zero. This is what PyTorch does
  /// when it zeroes `grad` and calls `step` -- except that PyTorch zeroes the
  /// tensor, while `zero_grads` here *drops* it; see `fill_zero_grads`.
  ZeroGrads
}

///|
/// Zero the gradient elements of every parameter that has one, keeping `grad`
/// present.
///
/// The obvious call here is `@tensor.zero_grads(params)`, and it is wrong: that is
/// the per-batch reset, it sets `grad = None`, and every optimiser skips a `None`
/// parameter whole (`match p.grad { None => () ... }`). Until 0.1.224 the
/// `ZeroGrads` branch did exactly that, so the documented "a momentum or `Adam`
/// state still advances by its decay" was false: the momentum buffer froze, weight
/// decay was not applied, the Adam moments did not move -- and `steps` (hence
/// Adam's bias-correction index `t`) advanced anyway, so the *next* real step was
/// corrected by a step that never happened.
fn fill_zero_grads(params : Array[@tensor.Tensor]) -> Unit {
  for p in params {
    p.zero_grad_values()
  }
}

///|
/// Whether a gradient norm can be used as-is. `NaN` is never finite; neither is
/// `inf` -- and the difference matters to `clip_grad_norm`, which refuses to
/// rescale an infinite norm because no finite factor can pull it under the budget.
fn norm_is_finite(norm : Double) -> Bool {
  !norm.is_nan() && !norm.is_inf()
}

///|
/// The flag name a policy answers to, for a CLI, a config file or a log line.
pub fn NonfiniteGrad::name(self : NonfiniteGrad) -> String {
  match self {
    Step => "step"
    SkipBatch => "skip-batch"
    ZeroGrads => "zero-grads"
  }
}

///|
/// Parses a flag name. `None` for anything else rather than falling back to the
/// default: a typo in `--on-nonfinite=skip` should stop the caller, not quietly
/// poison a run the operator believed was protected.
pub fn NonfiniteGrad::from_name(name : String) -> NonfiniteGrad? {
  match name {
    "step" => Some(Step)
    "skip-batch" => Some(SkipBatch)
    "zero-grads" => Some(ZeroGrads)
    _ => None
  }
}
