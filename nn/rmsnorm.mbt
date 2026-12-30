///|
/// RMSNorm (Zhang & Sennrich 2019): `x / rms(x) * weight`, no mean subtraction
/// and no bias.
///
/// Decoder stacks from Llama / Qwen onwards use this instead of `LayerNorm`, and
/// the audit (`mtorch-缺口总清单-0.1.397.md`, G10) records that a caller porting
/// such a model has to hand-write it. The differences from `LayerNorm` are not
/// cosmetic:
///
///   - no mean subtraction, so a constant row does **not** normalise to zero;
///   - the denominator is `sqrt(mean(x²) + eps)` — one term, not a variance;
///   - one parameter (`weight`), no shift.
///
/// Written as `ops` calls rather than a fused kernel so the backward pass runs
/// through the existing graph; `sum_dim` / `mul` / `div` all have gradients.
pub struct RMSNorm {
  dim : Int32
  eps : Double
  weight : @tensor.Tensor
}

///|
/// `eps` is added inside the square root, so `0` is legal (exact arithmetic) and
/// an all-zero row is then `0 / 0 = NaN` — the same trade-off `LayerNorm`
/// documents. A negative `eps` makes the root imaginary, `+inf` divides the layer
/// to zero, and `NaN` poisons every row in one step; all three are refused here
/// rather than at the first `apply`, for the same reason `BatchNorm2d::new`
/// refuses them: a bad `eps` is wrong for the whole life of the layer.
pub fn RMSNorm::new(
  dim : Int32,
  eps~ : Double = 1.0e-6,
) -> RMSNorm raise @core.TorchError {
  if dim < 1 {
    raise @core.InvalidArgument("RMSNorm needs a positive dim, got \{dim}")
  }
  if !(eps >= 0.0 && eps < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "RMSNorm eps must be finite and non-negative, got \{eps}",
    )
  }
  { dim, eps, weight: @tensor.ones([dim], requires_grad=true), }
}

///|
/// Normalises along the last axis; `x` may have any rank ≥ 1.
pub fn RMSNorm::apply(
  self : RMSNorm,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = x.rank()
  if rank == 0 {
    raise @core.InvalidArgument("RMSNorm needs at least one axis")
  }
  let last = x.shape[rank - 1]
  if last != self.dim {
    raise @core.InvalidArgument(
      "RMSNorm expects a last axis of \{self.dim}, got \{@core.shape_to_str(x.shape)}",
    )
  }
  // The fused path only takes a float input whose `weight` shares its dtype and
  // device and is shaped exactly `[d]` (what `new` builds), and calls that do
  // not need a graph. Every other case — gradient tracking, non-float inputs,
  // dtype/device mismatches, any other weight shape — stays on the composition
  // so its error order, wording and broadcast semantics are unchanged.
  let needs_grad = @core.is_grad_enabled() &&
    (x.requires_grad || self.weight.requires_grad)
  if !needs_grad &&
    x.dtype.is_float() &&
    self.weight.dtype == x.dtype &&
    self.weight.device == x.device &&
    self.weight.shape == [self.dim] {
    return rmsnorm_fused(
      x,
      self.weight,
      self.eps,
      x.numel() / self.dim,
      self.dim,
    )
  }
  // mean(x²) keeps the axis so the division broadcasts, instead of relying on
  // the reader to see that `[3]` against `[2,3]` is the right pairing.
  let squares = @ops.mul(x, x)
  let ms = @ops.mean_dim(squares, rank - 1, keepdim=true)
  let denom = @ops.sqrt(@ops.add_scalar(ms, self.eps))
  @ops.mul(@ops.div(x, denom), self.weight)
}

///|
pub impl Module for RMSNorm with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for RMSNorm with fn parameters(self) {
  [self.weight]
}

///|
pub impl Module for RMSNorm with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for RMSNorm with fn name(self) {
  "RMSNorm(dim=\{self.dim}, eps=\{self.eps})"
}

///|
pub impl Module for RMSNorm with fn parameter_names(self) {
  ignore(self)
  ["weight"]
}
