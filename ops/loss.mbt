///|
/// Which collapse a loss applies to its per-element values.
///
/// `"mean"` is the default and was the only option before 0.1.400, so a caller
/// that never passes the argument keeps the old numbers byte for byte.
/// `"sum"` is the same accumulator without the division, and `"none"` hands back
/// the unreduced values so a caller can weight samples itself -- the three cases
/// are the same buffer, not three code paths.
fn check_reduction(name : String) -> Unit raise @core.TorchError {
  if name != "mean" && name != "sum" && name != "none" {
    raise @core.InvalidArgument(
      "loss reduction must be one of mean/sum/none, got '\{name}'",
    )
  }
}

///|
fn sum_of(values : Array[Double]) -> Double {
  let mut total = 0.0
  for v in values {
    total = total + v
  }
  total
}

///|
/// Collapse `raw` according to `reduction`.
///
/// `count` is the number of contributions the mean divides by: for the
/// classification losses that is the number of samples that are not
/// `ignore_index`, for the elementwise ones it is `numel`. Returns the buffer and
/// the shape the output tensor should carry, so `"none"` keeps the input layout
/// and the other two produce the scalar shape `[]` the older API already had.
fn reduce_loss(
  raw : Array[Double],
  shape : Array[Int32],
  reduction : String,
  count : Int32,
) -> (Array[Double], Array[Int32]) {
  match reduction {
    "none" => (raw, shape)
    "sum" => ([sum_of(raw)], [])
    _ => ([sum_of(raw) / count.to_double()], [])
  }
}

///|
/// Mean squared error, reduced over all elements (or per element with
/// `reduction="none"`).
pub fn mse_loss(
  pred : @tensor.Tensor,
  target : @tensor.Tensor,
  reduction~ : String = "mean",
) -> @tensor.Tensor raise @core.TorchError {
  check_reduction(reduction)
  let needs_grad = @core.is_grad_enabled() &&
    (pred.requires_grad || target.requires_grad)
  let n = pred.numel()
  // S294 / 0.1.449: single-pass no-grad fast path. The gate keeps broadcasting
  // shapes, dtype/device mismatches, non-float inputs, the empty tensor and any
  // graph-building call on the composition below, so their checks and messages
  // are unchanged.
  if !needs_grad &&
    n > 0 &&
    pred.shape == target.shape &&
    pred.dtype == target.dtype &&
    pred.device == target.device &&
    pred.dtype.is_float() {
    return mse_loss_fused(pred, target, reduction)
  }
  let diff = sub(pred, target)
  let squared = mul(diff, diff)
  // Composed from the existing ops rather than a hand-written kernel: `mse` has
  // no value of its own to defend, and the three reductions map onto `mean`,
  // `sum` and the untouched product.
  match reduction {
    "none" => squared
    "sum" => sum(squared)
    _ => mean(squared)
  }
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
///
/// `ignore_index` drops samples whose target equals it: they contribute neither
/// to the mean nor to the gradient (their rows of `gl` stay zero). The default
/// `-100` is outside `[0, C)`, so it can only ever match the pad label every
/// padding scheme uses, and a caller that never passes the argument keeps the
/// old behaviour byte for byte.
///
/// This is what `train.fit`/`minimind`-style loops need: without it, padded
/// positions must be masked by hand, and a loop that forgets to does not fail --
/// it trains on pad tokens and the loss still falls.
pub fn cross_entropy(
  logits : @tensor.Tensor,
  target : @tensor.Tensor,
  ignore_index~ : Int32 = -100,
  reduction~ : String = "mean",
) -> @tensor.Tensor raise @core.TorchError {
  check_reduction(reduction)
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
  let raw = Array::make(n, 0.0)
  let mut ti = 0
  let probs = Array::make(n * c, 0.0)
  // Every target is read and validated once, up front: the backward closure needs
  // the same class numbers, and validating twice would let a caller who rewrites
  // the target buffer between forward and backward disagree with itself.
  let idx = Array::make(n, 0)
  let ignore = ignore_index.to_double()
  let mut valid = 0
  while ti < n {
    if target.data[ti] == ignore {
      // -1 marks "dropped"; a real class can never be negative.
      idx[ti] = -1
    } else {
      idx[ti] = class_index(target.data[ti], c, "cross_entropy")
      valid = valid + 1
    }
    ti = ti + 1
  }
  if valid == 0 {
    raise @core.InvalidArgument(
      "cross_entropy: every target is ignore_index; nothing to train on",
    )
  }
  ti = 0
  while ti < n {
    let cls = idx[ti]
    if cls >= 0 {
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
      raw[ti] = max_v + @numerics.fast_ln(sum_exp) - logits.data[base + cls]
    }
    ti = ti + 1
  }
  let valid_d = valid.to_double()
  let (out_data, out_shape) = reduce_loss(raw, [n], reduction, valid)
  @tensor.tracked_output(
    out_data,
    out_shape,
    logits.dtype,
    logits.device,
    [logits],
    fn(g) {
      let gl = Array::make(n * c, 0.0)
      let mut i = 0
      while i < n {
        let cls = idx[i]
        // Dropped rows keep the zero buffer they were allocated with, so they
        // push nothing into the logits gradient. Under `"none"` each row is scaled
        // by its own upstream value, which is what makes per-sample weighting
        // possible; the other two read the single scalar.
        if cls >= 0 {
          let scale = match reduction {
            "none" => g[i]
            "sum" => g[0]
            _ => g[0] / valid_d
          }
          let base = i * c
          let mut j = 0
          while j < c {
            let onehot = if j == cls { 1.0 } else { 0.0 }
            gl[base + j] = (probs[base + j] - onehot) * scale
            j = j + 1
          }
        }
        i = i + 1
      }
      @tensor.acc_grad(logits, gl)
    },
  )
}

///|
/// Negative log likelihood on `[N, C]` log-probabilities.
///
/// `ignore_index` has the same meaning as in `cross_entropy`: those samples are
/// dropped from the mean and their rows of the gradient stay zero. The default
/// `-100` is outside `[0, C)`, so it can only match a pad label.
pub fn nll_loss(
  log_probs : @tensor.Tensor,
  target : @tensor.Tensor,
  ignore_index~ : Int32 = -100,
  reduction~ : String = "mean",
) -> @tensor.Tensor raise @core.TorchError {
  check_reduction(reduction)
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
  let raw = Array::make(n, 0.0)
  let idx = Array::make(n, 0)
  let ignore = ignore_index.to_double()
  let mut valid = 0
  for i in 0..<n {
    if target.data[i] == ignore {
      idx[i] = -1
    } else {
      idx[i] = class_index(target.data[i], c, "nll_loss")
      raw[i] = -log_probs.data[i * c + idx[i]]
      valid = valid + 1
    }
  }
  if valid == 0 {
    raise @core.InvalidArgument(
      "nll_loss: every target is ignore_index; nothing to train on",
    )
  }
  let valid_d = valid.to_double()
  let (out_data, out_shape) = reduce_loss(raw, [n], reduction, valid)
  @tensor.tracked_output(
    out_data,
    out_shape,
    log_probs.dtype,
    log_probs.device,
    [log_probs],
    fn(g) {
      let gl = Array::make(n * c, 0.0)
      for i in 0..<n {
        if idx[i] >= 0 {
          let scale = match reduction {
            "none" => -g[i]
            "sum" => -g[0]
            _ => -g[0] / valid_d
          }
          gl[i * c + idx[i]] = scale
        }
      }
      @tensor.acc_grad(log_probs, gl)
    },
  )
}
