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
  while ti < n {
    let cls = target.data[ti].to_int()
    if cls < 0 || cls >= c {
      raise @core.IndexOutOfBounds("target class \{cls} outside [0, \{c})")
    }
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
      let cls = target.data[i].to_int()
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
  for i in 0..<n {
    let cls = target.data[i].to_int()
    if cls < 0 || cls >= c {
      raise @core.IndexOutOfBounds("target class \{cls} outside [0, \{c})")
    }
    loss = loss - log_probs.data[i * c + cls]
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
        let cls = target.data[i].to_int()
        gl[i * c + cls] = scale
      }
      @tensor.acc_grad(log_probs, gl)
    },
  )
}
