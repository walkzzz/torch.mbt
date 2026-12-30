///|
/// Batch normalization for 4-D inputs with running statistics.
pub struct BatchNorm2d {
  gamma : @tensor.Tensor
  beta : @tensor.Tensor
  running_mean : @tensor.Tensor
  running_var : @tensor.Tensor
  eps : Double
  momentum : Double
  mut training : Bool
}

///|
/// Builds a 2-D batch-norm layer.
///
/// Both hyperparameters have a range, and it is checked here rather than at the
/// first `apply`: a bad one is not a per-batch problem, it is wrong for the
/// whole life of the layer, and every fold after it reads the bad value.
///
/// `momentum` is the coefficient of `(1 - m) * old + m * new`, so `m` outside
/// `[0, 1]` turns a running average into a running extrapolation:
/// `m = 2.0` is `-old + 2 * new` and alternates sign while it grows (`[1, 3]`
/// folds to 4.0, then `[5, 5]` to 6.0, then `[1, 1]` to -4.0), `m = -0.5` points
/// the estimate away from the data (`[1, 3]` folds to -1.0), and `m = NaN`
/// writes `NaN` in a single step -- the same one-way pollution S81 closed on the
/// data side, arriving one argument earlier.
///
/// `eps` is added to the variance under a square root. A negative `eps` makes
/// that root imaginary; `ops.sqrt` reports that honestly as `NaN`, so `eval`
/// would divide zero by zero and the layer would come out `NaN` everywhere.
/// `eps = 0.0` stays legal -- it is an underflow guard, not a requirement, three
/// earlier rounds pin exact arithmetic with it, and the reference implementation
/// accepts it too.
///
/// `!(x >= lo)` is used rather than `x < lo` so that `NaN` is refused without a
/// separate branch: every comparison against `NaN` is false, so the negation is
/// true for it.
pub fn BatchNorm2d::new(
  num_features : Int32,
  eps~ : Double = 1.0e-5,
  momentum~ : Double = 0.1,
) -> BatchNorm2d raise @core.TorchError {
  // `num_features = 0` built a layer whose every buffer is an empty tensor:
  // `numel` 0 is legal, nothing divides by zero on the way in, and the layer
  // only fails — or worse, normalises nothing — when it is first applied.
  if num_features < 1 {
    raise @core.InvalidArgument(
      "BatchNorm2d needs a positive num_features, got \{num_features}",
    )
  }
  if !(momentum >= 0.0 && momentum <= 1.0) {
    raise @core.InvalidArgument(
      "BatchNorm2d momentum must be in [0, 1], got \{momentum}",
    )
  }
  // 「有限非负」而不是「非负」：`!(eps >= 0.0)` 挡得住 NaN 与负值，却放行 `+inf`，
  // 而 `sqrt(variance + inf) = inf` 会把整层输出除成 0——running buffers 仍是正确的
  // 统计值，所以那是最安静的一种坏法（0.1.235）。`eps = 0.0` 仍合法。
  if !(eps >= 0.0 && eps < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "BatchNorm2d eps must be finite and non-negative, got \{eps}",
    )
  }
  {
    gamma: @tensor.ones([num_features], requires_grad=true),
    beta: @tensor.zeros([num_features], requires_grad=true),
    running_mean: @tensor.zeros([num_features]),
    running_var: @tensor.ones([num_features]),
    eps,
    momentum,
    training: true,
  }
}

///|
pub fn BatchNorm2d::train(self : BatchNorm2d, flag : Bool) -> Unit {
  self.training = flag
}

///|
pub fn BatchNorm2d::apply(
  self : BatchNorm2d,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  // Both branches below index `shape[1]` .. `shape[3]`: the training branch
  // through `update_running`, the eval branch through the `[1, c, 1, 1]`
  // broadcast (a rank-2 input silently came back with more elements than it
  // went in with).  `ops.batch_norm` has its own rank check for its own door;
  // this one names the layer.
  if x.rank() != 4 {
    raise @core.InvalidArgument("BatchNorm2d expects a 4-D tensor")
  }
  if self.training {
    let y = @ops.batch_norm(x, self.gamma, self.beta, eps=self.eps)
    self.update_running(x)
    y
  } else {
    let c = x.shape[1]
    let needs_grad = @core.is_grad_enabled() &&
      (
        x.requires_grad ||
        self.gamma.requires_grad ||
        self.beta.requires_grad ||
        self.running_mean.requires_grad ||
        self.running_var.requires_grad
      )
    let shapes_ok = self.gamma.numel() == c &&
      self.beta.numel() == c &&
      self.running_mean.numel() == c &&
      self.running_var.numel() == c
    let meta_ok = self.gamma.dtype == x.dtype &&
      self.beta.dtype == x.dtype &&
      self.running_mean.dtype == x.dtype &&
      self.running_var.dtype == x.dtype &&
      self.gamma.device == x.device &&
      self.beta.device == x.device &&
      self.running_mean.device == x.device &&
      self.running_var.device == x.device
    if !needs_grad &&
      x.dtype.is_float() &&
      x.numel() > 0 &&
      shapes_ok &&
      meta_ok {
      return batch_norm_eval_fused(
        x,
        self.gamma,
        self.beta,
        self.running_mean,
        self.running_var,
        self.eps,
      )
    }
    let rm = self.running_mean.reshape([1, c, 1, 1])
    let rv = self.running_var.reshape([1, c, 1, 1])
    let gamma = self.gamma.reshape([1, c, 1, 1])
    let beta = self.beta.reshape([1, c, 1, 1])
    let centered = @ops.sub(x, rm)
    let denom = @ops.sqrt(@ops.add_scalar(rv, self.eps))
    let normed = @ops.div(centered, denom)
    @ops.add(@ops.mul(normed, gamma), beta)
  }
}

///|
/// Folds this batch into the running statistics.
///
/// Two sweeps over `x.data` in storage order (`N` outer, `C` inner, `HW`
/// innermost) accumulate the per-channel sum, then the per-channel squared
/// deviation from that mean. Sweeping in storage order matters: the earlier
/// channel-by-channel version jumped `C * HW` elements per step, which on a
/// `4x8x16x16` batch is a cache miss per element for no reason. Two passes
/// rather than one `E[x^2] - E[x]^2` keeps the variance non-negative for
/// near-constant channels.
///
/// The summary it writes is the **unbiased** variance, `accs / (count - 1)`,
/// while `ops.batch_norm` normalizes with the **biased** one, `accs / count`.
/// The two are not interchangeable and both are deliberate: normalization
/// divides by the batch it is looking at, whereas the running estimate is meant
/// to estimate the population variance, which is what the reference
/// implementation stores (`torch.nn.BatchNorm2d`: "the running estimates are
/// computed using the unbiased variance estimate"). Using one number for both
/// inflated every `eval` activation by `sqrt(count / (count - 1))` -- 41% at
/// `count = 2`, 3.3% at `count = 16`.
///
/// `count == 1` has no unbiased estimate (`0 / 0`), so that batch folds its mean
/// and leaves `running_var` alone. Writing the biased `0` there would claim a
/// spread from a single sample, and it drags `running_var` toward the value that
/// blows eval activations up. The reference implementation refuses the batch
/// outright; keeping the forward pass running is the softer of the two, and it
/// no longer invents a number.
pub fn BatchNorm2d::update_running(
  self : BatchNorm2d,
  x : @tensor.Tensor,
) -> Unit raise @core.TorchError {
  // This is a public door of its own: called directly with a shorter shape it
  // used to trap the executable reading `shape[3]`.  `apply` checks the rank
  // before it gets here, but that check cannot cover a direct call.
  if x.rank() != 4 {
    raise @core.InvalidArgument(
      "BatchNorm2d running statistics need a 4-D tensor",
    )
  }
  let c = x.shape[1]
  let n = x.shape[0]
  let hw = x.shape[2] * x.shape[3]
  let count = n * hw
  // A batch with no samples says nothing about either statistic: `0.0 / 0.0` is
  // `NaN`, so the mean blend would write `(1 - momentum) * m + momentum * NaN`,
  // i.e. `NaN`, and `cast_value(NaN)` keeps it `NaN` in every dtype. That is a
  // one-way injection -- the layer would carry a mean that is not a number for
  // the rest of the process, next to an untouched `running_var` that still looks
  // plausible, and `eval` would normalize every activation to `NaN`. S77 made the
  // same argument one sample up (`count == 1` folds the mean and leaves the
  // variance alone, because one sample pins the mean but not the spread); zero
  // samples pin neither, so the fold has to be skipped entirely. `hw == 0` is the
  // same emptiness reached through the other factor.
  if count == 0 {
    return
  }
  let sums : Array[Double] = Array::make(c, 0.0)
  for ni in 0..<n {
    for ci in 0..<c {
      let base = (ni * c + ci) * hw
      let mut s = 0.0
      for i in 0..<hw {
        s = s + x.data[base + i]
      }
      sums[ci] = sums[ci] + s
    }
  }
  let means : Array[Double] = Array::make(c, 0.0)
  for ci in 0..<c {
    means[ci] = sums[ci] / count.to_double()
  }
  let accs : Array[Double] = Array::make(c, 0.0)
  for ni in 0..<n {
    for ci in 0..<c {
      let base = (ni * c + ci) * hw
      let mu = means[ci]
      let mut acc = 0.0
      for i in 0..<hw {
        let d = x.data[base + i] - mu
        acc = acc + d * d
      }
      accs[ci] = accs[ci] + acc
    }
  }
  for ci in 0..<c {
    let mu = means[ci]
    self.running_mean.data[ci] = self.running_mean.dtype.cast_value(
      (1.0 - self.momentum) * self.running_mean.data[ci] + self.momentum * mu,
    )
    // The unbiased reading, `count - 1` in the denominator; `count == 1` has
    // none, so that batch leaves the variance where it was.
    if count > 1 {
      let variance = accs[ci] / (count - 1).to_double()
      self.running_var.data[ci] = self.running_var.dtype.cast_value(
        (1.0 - self.momentum) * self.running_var.data[ci] +
        self.momentum * variance,
      )
    }
  }
}

///|
pub impl Module for BatchNorm2d with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for BatchNorm2d with fn parameters(self) {
  [self.gamma, self.beta]
}

///|
pub impl Module for BatchNorm2d with fn set_training(self, flag) {
  self.training = flag
}

///|
pub impl Module for BatchNorm2d with fn name(self) {
  ignore(self)
  "BatchNorm2d"
}

///|
/// Layer normalization over the last dimension.
pub struct LayerNorm {
  gamma : @tensor.Tensor
  beta : @tensor.Tensor
  eps : Double
}

///|
pub fn LayerNorm::new(
  normalized_shape : Int32,
  eps~ : Double = 1.0e-5,
) -> LayerNorm raise @core.TorchError {
  if normalized_shape < 1 {
    raise @core.InvalidArgument(
      "LayerNorm needs a positive normalized_shape, got \{normalized_shape}",
    )
  }
  // 正向写法 `!(eps >= 0.0 && eps < inf)`：`eps <= 0`（越界才报错）对 NaN 两侧比较都为假，
  // 会让 `NaN` 一路走到 `sqrt(variance + eps)`，把整层输出写成 NaN；单独的
  // `!(eps >= 0.0)` 又放行 `+inf`，则整层被除成 0。两档一起挡，`eps = 0.0` 仍合法。
  if !(eps >= 0.0 && eps < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "LayerNorm epsilon must be finite and non-negative, got \{eps}",
    )
  }
  {
    gamma: @tensor.ones([normalized_shape], requires_grad=true),
    beta: @tensor.zeros([normalized_shape], requires_grad=true),
    eps,
  }
}

///|
pub fn LayerNorm::apply(
  self : LayerNorm,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  @ops.layer_norm(x, self.gamma, self.beta, eps=self.eps)
}

///|
pub impl Module for LayerNorm with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for LayerNorm with fn parameters(self) {
  [self.gamma, self.beta]
}

///|
pub impl Module for LayerNorm with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for LayerNorm with fn name(self) {
  ignore(self)
  "LayerNorm"
}

///|
pub impl Module for BatchNorm2d with fn parameter_names(self) {
  ignore(self)
  ["weight", "bias"]
}

///|
pub impl Module for LayerNorm with fn parameter_names(self) {
  ignore(self)
  ["weight", "bias"]
}
