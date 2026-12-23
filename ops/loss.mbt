///|
/// Mean squared error, reduced over all elements.
pub fn mse_loss(
  pred : @tensor.Tensor,
  target : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let diff = sub(pred, target)
  mean(mul(diff, diff))
}

///|
/// Reads one class index out of a target buffer.
///
/// The conversion is `to_int`, which truncates toward zero and maps `NaN` to
/// `0`, so both checks have to run on the value *before* it: `-0.5` truncated to
/// `0` passes a range test spelled `cls < 0` and quietly trains on class 0, and
/// `1.5` becomes class 1 with no sign that the label was not a whole number.
/// `ops/embed.mbt` and `ops/gather.mbt` refuse the same input by the same rule.
///
/// The "not an integer" sentence names the loss; the "outside" sentence does not,
/// because that one is pinned by tests from before the split and there is no
/// reason to churn it.
fn class_index(
  raw : Double,
  classes : Int32,
  what : String,
) -> Int32 raise @core.TorchError {
  if raw != raw.floor() {
    raise @core.InvalidArgument("\{what} target class \{raw} is not an integer")
  }
  if raw < 0.0 || raw >= classes.to_double() {
    raise @core.IndexOutOfBounds("target class \{raw} outside [0, \{classes})")
  }
  raw.to_int()
}

///|
/// Cross entropy between `[N, C]` logits and `[N]` integer class targets.
pub fn cross_entropy(
  logits : @tensor.Tensor,
  target : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if logits.rank() != 2 {
    raise @core.InvalidArgument("cross_entropy expects [N, C] logits")
  }
  let n = logits.shape[0]
  let c = logits.shape[1]
  // A scalar output has no mean of zero terms: `loss / n` would be `0.0 / 0.0`
  // and hand back a NaN that spreads through every parameter on the next
  // backward pass without raising anything. `bce_loss` and the reductions
  // already refuse the empty set, so these two losses follow the same rule.
  if n == 0 {
    raise @core.InvalidArgument("cross_entropy needs at least one sample")
  }
  if c == 0 {
    raise @core.InvalidArgument("cross_entropy needs at least one class")
  }
  if target.numel() != n {
    raise @core.ShapeMismatch("cross_entropy expects one target per sample")
  }
  let mut loss = 0.0
  let mut ti = 0
  let probs = Array::make(n * c, 0.0)
  // Every target is read and validated once, up front: the backward closure needs
  // the same class numbers, and validating twice would let a caller who rewrites
  // the target buffer between forward and backward disagree with itself.
  let idx = Array::make(n, 0)
  while ti < n {
    idx[ti] = class_index(target.data[ti], c, "cross_entropy")
    ti = ti + 1
  }
  ti = 0
  while ti < n {
    let cls = idx[ti]
    let base = ti * c
    let mut max_v = logits.data[base]
    let mut j = 1
    while j < c {
      if logits.data[base + j] > max_v {
        max_v = logits.data[base + j]
      }
      j = j + 1
    }
    let mut sum_exp = 0.0
    let mut k = 0
    while k < c {
      let e = exp_kernel(logits.data[base + k] - max_v)
      probs[base + k] = e
      sum_exp = sum_exp + e
      k = k + 1
    }
    let mut k2 = 0
    while k2 < c {
      probs[base + k2] = probs[base + k2] / sum_exp
      k2 = k2 + 1
    }
    loss = loss + (max_v + @numerics.fast_ln(sum_exp) - logits.data[base + cls])
    ti = ti + 1
  }
  loss = loss / n.to_double()
  @tensor.tracked_output([loss], [], logits.dtype, logits.device, [logits], fn(
    g,
  ) {
    let gl = Array::make(n * c, 0.0)
    let scale = g[0] / n.to_double()
    let mut i = 0
    while i < n {
      let cls = idx[i]
      let base = i * c
      let mut j = 0
      while j < c {
        let onehot = if j == cls { 1.0 } else { 0.0 }
        gl[base + j] = (probs[base + j] - onehot) * scale
        j = j + 1
      }
      i = i + 1
    }
    @tensor.acc_grad(logits, gl)
  })
}

///|
/// Negative log likelihood on `[N, C]` log-probabilities.
pub fn nll_loss(
  log_probs : @tensor.Tensor,
  target : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if log_probs.rank() != 2 {
    raise @core.InvalidArgument("nll_loss expects [N, C] log-probabilities")
  }
  let n = log_probs.shape[0]
  let c = log_probs.shape[1]
  // Same contract as `cross_entropy`, plus the length check it already had:
  // `target.data[i]` is read for every sample below, so a short target used to
  // walk off the end of its buffer instead of raising.
  if n == 0 {
    raise @core.InvalidArgument("nll_loss needs at least one sample")
  }
  if c == 0 {
    raise @core.InvalidArgument("nll_loss needs at least one class")
  }
  if target.numel() != n {
    raise @core.ShapeMismatch("nll_loss expects one target per sample")
  }
  let mut loss = 0.0
  let idx = Array::make(n, 0)
  for i in 0..<n {
    idx[i] = class_index(target.data[i], c, "nll_loss")
    loss = loss - log_probs.data[i * c + idx[i]]
  }
  loss = loss / n.to_double()
  @tensor.tracked_output(
    [loss],
    [],
    log_probs.dtype,
    log_probs.device,
    [log_probs],
    fn(g) {
      let gl = Array::make(n * c, 0.0)
      let scale = -g[0] / n.to_double()
      for i in 0..<n {
        gl[i * c + idx[i]] = scale
      }
      @tensor.acc_grad(log_probs, gl)
    },
  )
}
