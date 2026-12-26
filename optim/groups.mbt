///|
/// Per-parameter learning-rate multipliers.
///
/// A fine-tune wants the pretrained trunk to move slower than the new head, but
/// every optimizer here owns a single `lr`, and rebuilding them as parameter
/// groups would duplicate each optimizer's state and its validation. Instead each
/// optimizer carries one multiplier per parameter and applies `lr * scale` where
/// the learning rate is used, so a schedule that rewrites `lr` keeps working and
/// the ratio between groups survives it.
///
/// The list must have exactly one entry per parameter; an empty list means "all
/// one" and leaves the arithmetic bit-for-bit unchanged.

///|
/// The one learning-rate judgement, for every place a rate enters an optimizer.
///
/// It used to be `!(lr > 0.0)` written out seven times (three constructors,
/// three `set_learning_rate`), which refuses zero, negatives and `NaN` but lets
/// `+inf` through: `inf > 0.0` is true. One step at `lr = inf` on a gradient of
/// 1.0 writes `-inf` into the parameter, and every later step is `NaN` — the
/// same shape as `eps = +inf` in `BatchNorm2d` / `LayerNorm` / `GroupNorm`,
/// where infinities are already refused.
///
/// `set_learning_rate` is judged as strictly as construction because a schedule
/// is the most likely source of a computed rate, and a schedule bug that lands
/// on `inf` should stop at the setter rather than inside the first update.
///
/// The load path uses `state_lr` instead, which allows `0.0` (a cosine schedule
/// with `min_lr = 0` ends there) and refuses the same infinities.
pub fn judge_learning_rate(
  lr : Double,
  what : String,
) -> Unit raise @core.TorchError {
  if !(lr > 0.0) {
    raise @core.InvalidArgument("\{what} learning rate must be positive")
  }
  if !(lr < 1.0 / 0.0) {
    raise @core.InvalidArgument("\{what} learning rate must be finite")
  }
}

///|
pub fn lr_scale_or_ones(
  params : Array[@tensor.Tensor],
  lr_scale : Array[Double],
) -> Array[Double] raise @core.TorchError {
  if lr_scale.length() == 0 {
    return Array::make(params.length(), 1.0)
  }
  if lr_scale.length() != params.length() {
    raise @core.InvalidArgument(
      "lr_scale has \{lr_scale.length()} entries for \{params.length()} parameters",
    )
  }
  for s in lr_scale {
    if !(s > 0.0) {
      raise @core.InvalidArgument("lr_scale entries must be positive, got \{s}")
    }
  }
  lr_scale.copy()
}

///|
/// One multiplier per parameter, all equal — the common case of "every parameter
/// moves at the same rate" without spelling out the array.
pub fn uniform_lr_scale(
  params : Array[@tensor.Tensor],
  scale : Double,
) -> Array[Double] raise @core.TorchError {
  if !(scale > 0.0) {
    raise @core.InvalidArgument(
      "lr_scale entries must be positive, got \{scale}",
    )
  }
  Array::make(params.length(), scale)
}

///|
/// Builds the scale list from group boundaries: `groups` is a list of
/// `(count, scale)` pairs whose counts are summed, so a run can say "the first
/// twelve tensors are the trunk at 0.1, the next two are the head at 1.0" without
/// counting the tensors by hand.
pub fn grouped_lr_scale(
  params : Array[@tensor.Tensor],
  groups : Array[(Int32, Double)],
) -> Array[Double] raise @core.TorchError {
  let out : Array[Double] = []
  for group in groups {
    let count = group.0
    let scale = group.1
    if count <= 0 {
      raise @core.InvalidArgument(
        "lr_scale group sizes must be positive, got \{count}",
      )
    }
    if !(scale > 0.0) {
      raise @core.InvalidArgument(
        "lr_scale entries must be positive, got \{scale}",
      )
    }
    for _ in 0..<count {
      out.push(scale)
    }
  }
  if out.length() != params.length() {
    raise @core.InvalidArgument(
      "lr_scale groups cover \{out.length()} parameters, expected \{params.length()}",
    )
  }
  out
}
