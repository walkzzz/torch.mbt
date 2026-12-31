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
  // The fused no-grad path and its guards now live in `ops.rms_norm` (one kernel,
  // one rounding sequence, one owner). `RMSNorm::apply` keeps only the two checks
  // that are about *this* layer's shape contract, so the error a caller sees for a
  // mismatched axis still names `RMSNorm` rather than the op.
  @ops.rms_norm(x, self.weight, eps=self.eps)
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
