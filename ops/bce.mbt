///|
/// Binary cross entropy on probabilities, reduced over all elements.
///
/// The probability form is the one users reach for after a `Sigmoid` layer, and
/// it is also the one that goes wrong quietly: neither endpoint of `p` is
/// representable in floating point, so `p` is clamped to `[eps, 1 - eps]` before
/// the logarithms are taken and the same clamped value is used for the gradient.
/// Using a different `p` in the two places is how a loss and its gradient drift
/// apart at exactly the predictions that matter most.
pub fn bce_loss(
  pred : @tensor.Tensor,
  target : @tensor.Tensor,
  reduction~ : String = "mean",
) -> @tensor.Tensor raise @core.TorchError {
  check_reduction(reduction)
  if pred.numel() != target.numel() {
    raise @core.ShapeMismatch(
      "bce_loss expects one target per prediction, got \{pred.numel()} and \{target.numel()}",
    )
  }
  let n = pred.numel()
  if n == 0 {
    raise @core.InvalidArgument("bce_loss needs at least one element")
  }
  let eps = 0.0000001
  let clamped = Array::make(n, 0.0)
  let raw = Array::make(n, 0.0)
  for i in 0..<n {
    let t = target.data[i]
    // Written positively: `t < 0.0 || t > 1.0` is false on both sides for
    // `NaN`, and a `NaN` label turns the whole batch's loss into `NaN` while
    // only that one gradient entry shows it.
    if !(t >= 0.0 && t <= 1.0) {
      raise @core.InvalidArgument(
        "bce_loss targets must be in [0, 1], got \{t}",
      )
    }
    let mut p = pred.data[i]
    if p < eps {
      p = eps
    }
    if p > 1.0 - eps {
      p = 1.0 - eps
    }
    clamped[i] = p
    raw[i] = -(t * @math.ln(p) + (1.0 - t) * @math.ln(1.0 - p))
  }
  let (out_data, out_shape) = reduce_loss(raw, pred.shape, reduction, n)
  let target_data = target.data.copy()
  @tensor.tracked_output(out_data, out_shape, pred.dtype, pred.device, [pred], fn(
    g,
  ) {
    let gp = Array::make(n, 0.0)
    for i in 0..<n {
      let p = clamped[i]
      let t = target_data[i]
      let scale = match reduction {
        "none" => g[i]
        "sum" => g[0]
        _ => g[0] / n.to_double()
      }
      gp[i] = (p - t) / (p * (1.0 - p)) * scale
    }
    @tensor.acc_grad(pred, gp)
  })
}

///|
/// Binary cross entropy on logits.
///
/// The logits form avoids the clamp entirely: `max(x, 0) - x t + log1p(exp(-|x|))`
/// is the same quantity rewritten so that neither term overflows, which is why
/// this is the form to prefer in a training loop. The gradient reduces to
/// `sigmoid(x) - t`, the clean expression that makes the clamp above unnecessary.
pub fn bce_with_logits_loss(
  logits : @tensor.Tensor,
  target : @tensor.Tensor,
  reduction~ : String = "mean",
) -> @tensor.Tensor raise @core.TorchError {
  check_reduction(reduction)
  if logits.numel() != target.numel() {
    raise @core.ShapeMismatch(
      "bce_with_logits_loss expects one target per logit, got \{logits.numel()} and \{target.numel()}",
    )
  }
  let n = logits.numel()
  if n == 0 {
    raise @core.InvalidArgument(
      "bce_with_logits_loss needs at least one element",
    )
  }
  let raw = Array::make(n, 0.0)
  for i in 0..<n {
    let x = logits.data[i]
    let t = target.data[i]
    // Same positive form as the probability one above: a `NaN` target has to
    // fail the range test on purpose, not slip past both comparisons.
    if !(t >= 0.0 && t <= 1.0) {
      raise @core.InvalidArgument(
        "bce_with_logits_loss targets must be in [0, 1], got \{t}",
      )
    }
    let positive = if x > 0.0 { x } else { 0.0 }
    let softplus = positive + @math.ln(1.0 + @math.exp(-x.abs()))
    raw[i] = softplus - x * t
  }
  let (out_data, out_shape) = reduce_loss(raw, logits.shape, reduction, n)
  let target_data = target.data.copy()
  @tensor.tracked_output(
    out_data,
    out_shape,
    logits.dtype,
    logits.device,
    [logits],
    fn(g) {
      let gl = Array::make(n, 0.0)
      for i in 0..<n {
        let x = logits.data[i]
        let sigmoid = 1.0 / (1.0 + @math.exp(-x))
        let scale = match reduction {
          "none" => g[i]
          "sum" => g[0]
          _ => g[0] / n.to_double()
        }
        gl[i] = (sigmoid - target_data[i]) * scale
      }
      @tensor.acc_grad(logits, gl)
    },
  )
}
