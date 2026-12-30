///|
/// Batch normalization for `[N, C]` and `[N, C, L]` inputs.
///
/// The arithmetic is not re-derived here: a rank-2 or rank-3 input is viewed as
/// `[N, C, 1, L]` (with `L = 1` for the rank-2 case) and handed to
/// `BatchNorm2d`, which already normalises each channel over everything except
/// `C` -- `N * 1 * L` values for this layout. That keeps one implementation of
/// the statistics, one running statistic pair, and one differentiable path; the
/// only thing this layer adds is the shape round trip a sequence model expects.
pub struct BatchNorm1d {
  inner : BatchNorm2d
  num_features : Int32
}

///|
pub fn BatchNorm1d::new(
  num_features : Int32,
  eps~ : Double = 1.0e-5,
  momentum~ : Double = 0.1,
) -> BatchNorm1d raise @core.TorchError {
  // Judged here as well as in `BatchNorm2d`, because the delegate's message names
  // the delegate: a caller who wrote `BatchNorm1d::new(0)` and never mentioned a
  // `BatchNorm2d` was told "BatchNorm2d needs a positive num_features". The
  // judgement is one line of duplication; the alternative is a message that sends
  // the reader looking for a layer that is not in their code.
  if num_features < 1 {
    raise @core.InvalidArgument(
      "BatchNorm1d needs a positive num_features, got \{num_features}",
    )
  }
  { inner: BatchNorm2d::new(num_features, eps~, momentum~), num_features, }
}

///|
/// The scale and shift this layer applies, shape `[C]` each.
pub fn BatchNorm1d::affine(self : BatchNorm1d) -> Array[@tensor.Tensor] {
  [self.inner.gamma, self.inner.beta]
}

///|
/// Running mean and variance, shape `[C]` each. They are updated in training
/// mode only and consumed in eval mode only.
pub fn BatchNorm1d::running_stats(self : BatchNorm1d) -> Array[@tensor.Tensor] {
  [self.inner.running_mean, self.inner.running_var]
}

///|
pub fn BatchNorm1d::num_features(self : BatchNorm1d) -> Int32 {
  self.num_features
}

///|
/// Switch between batch statistics (training) and running statistics (eval).
pub fn BatchNorm1d::train(self : BatchNorm1d, flag : Bool) -> Unit {
  self.inner.train(flag)
}

///|
pub fn BatchNorm1d::is_training(self : BatchNorm1d) -> Bool {
  self.inner.training
}

///|
pub fn BatchNorm1d::apply(
  self : BatchNorm1d,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = x.rank()
  if rank != 2 && rank != 3 {
    raise @core.ShapeMismatch(
      "BatchNorm1d expects [N, C] or [N, C, L], got \{@core.shape_to_str(x.shape)}",
    )
  }
  let c = x.shape[1]
  if c != self.num_features {
    raise @core.ShapeMismatch(
      "BatchNorm1d expects C=\{self.num_features}, got \{@core.shape_to_str(x.shape)}",
    )
  }
  // Rank 2 is the same layout with a length of one, so both go through the
  // same 4-D kernel instead of two code paths that could drift apart.
  let length = if rank == 3 { x.shape[2] } else { 1 }
  let y = self.inner.apply(x.reshape([x.shape[0], c, 1, length]))
  y.reshape(x.shape)
}

///|
pub impl Module for BatchNorm1d with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for BatchNorm1d with fn parameters(self) {
  self.affine()
}

///|
pub impl Module for BatchNorm1d with fn set_training(self, flag) {
  self.train(flag)
}

///|
pub impl Module for BatchNorm1d with fn name(self) {
  ignore(self)
  "BatchNorm1d"
}

///|
pub impl Module for BatchNorm1d with fn parameter_names(self) {
  ignore(self)
  ["weight", "bias"]
}
