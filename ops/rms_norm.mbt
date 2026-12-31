///|
/// Root-mean-square normalization over the last dimension:
/// `y = x / sqrt(mean(x^2, last) + eps) * weight`.
///
/// **Why this op exists.** Every RMSNorm model (Llama, MiniMind, most MoE
/// decoders) has to write this by hand from `mul` → `mean_dim` → `add_scalar` →
/// `sqrt` → `div` → `mul`.  The composition is correct but allocates six
/// same-shaped intermediates per call and, in a decoder loop where the norm runs
/// 8–32 times per token, that overhead is not noise: measured downstream
/// (MiniMind-3, 63.9 M params, native release, 8 layers, f32) the composition
/// cost 2.6 ms/token of a ~70 ms/token step, and replacing it with the fused
/// path below took the whole bucket to 0.1 ms/token.
///
/// **Two paths, identical bits.** With gradient tracking on, the op composes the
/// six primitives so autograd builds the graph; with no operand requiring grad
/// it walks the flat buffer once.  The fused path is required to be
/// *bit-identical*, not merely close: it repeats every rounding point of the
/// composition in the same order (`x*x`, the sum `sum_dim` rounds as a whole
/// tensor, `/d`, `+eps`, `sqrt`, `x/denom`, `*weight`) and accumulates in the
/// same ascending order.  `rms_norm_wbtest.mbt` compares with `atol = 0`; the
/// first draft rounded the sum only once and was off by one f32 ulp on the
/// shapes where the sum lands near a rounding boundary.
pub fn rms_norm(
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  eps~ : Double = 1.0e-6,
) -> @tensor.Tensor raise @core.TorchError {
  // Same bound as `ops.layer_norm`: `eps` sits under the square root, so a
  // negative or `NaN` value turns every mean square below `|eps|` into `NaN`,
  // and `+inf` divides the whole tensor by infinity.
  if !(eps >= 0.0 && eps < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "rms_norm eps must be finite and non-negative, got \{eps}",
    )
  }
  if input.rank() < 1 {
    raise @core.InvalidArgument("rms_norm expects at least a rank-1 tensor")
  }
  // The same three guards `RMSNorm::apply` puts in front of its fused path, moved
  // into the op so the two paths cannot disagree about what is legal. Without
  // them the fused path silently accepts what the composition refuses:
  //   - a bool input, where the composition raises "mul on a bool tensor is not
  //     defined" and the fused scan would hand back `0/1`-ish values;
  //   - a weight of another dtype, where the composition raises `DTypeMismatch`
  //     and the fused scan casts the product back into the input dtype;
  //   - a weight of the right length but the wrong shape, where `[d, 1]`
  //     broadcasts over the *rows* in the composition but is read flat here.
  if !input.dtype.is_float() {
    raise @core.InvalidArgument(
      "rms_norm needs a float tensor, got \{input.dtype.to_str()}; convert it with to_dtype(f32) first",
    )
  }
  if weight.dtype != input.dtype {
    raise @core.DTypeMismatch(
      "rms_norm weight must share the input dtype: \{input.dtype.to_str()} vs \{weight.dtype.to_str()}",
    )
  }
  let d = input.shape[input.rank() - 1]
  // `[d]` and `[1, d]` broadcast to the same thing over rows, so both are legal and
  // the flat scan reads them identically. `[d, 1]` does not: the composition
  // broadcasts it over the **rows**, which is a different layer, so numel alone
  // cannot be the judge.
  if weight.shape != [d] && weight.shape != [1, d] {
    raise @core.ShapeMismatch(
      "rms_norm weight must be one row of \{d} (shape [\{d}] or [1, \{d}]): got shape \{@core.shape_to_str(weight.shape)}",
    )
  }
  // A `requires_grad` tensor inside a `no_grad` scope builds no graph, so the
  // composition there would only buy the slower path and the same numbers.
  let tracked = @core.is_grad_enabled() &&
    (input.requires_grad || weight.requires_grad)
  if tracked || !input.is_contiguous() {
    return rms_norm_composed(input, weight, eps~)
  }
  rms_norm_fused(input, weight, eps)
}

///|
/// The op chain, and the only entry point when a gradient is wanted: the six
/// primitives already carry their own VJP, so the backward pass needs no hand
/// written kernel.  A non-contiguous input is materialized first, because
/// `reshape` is what turns the leading dims into rows.
fn rms_norm_composed(
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  eps~ : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let original = input.shape
  let d = original[original.length() - 1]
  // Only materialize when the buffer really is strided: an unconditional
  // `contiguous()` copy would drop the graph edge back to `input` and the
  // gradient would silently stop at the copy.
  let base = if input.is_contiguous() { input } else { input.contiguous() }
  let flat = base.reshape([-1, d])
  let mean_square = mean_dim(mul(flat, flat), 1, keepdim=true)
  let denom = sqrt(add_scalar(mean_square, eps))
  mul(div(flat, denom), weight).reshape(original)
}

///|
/// One pass over the buffer: read `x`, write one output tensor.  Every cast
/// below mirrors one rounding point of `rms_norm_composed`; see the doc comment
/// on `rms_norm` for why they cannot be dropped.
fn rms_norm_fused(
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  eps : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = input.rank()
  let d = input.shape[rank - 1].to_int()
  if d <= 0 || input.numel() == 0 {
    // Degenerate shapes go back through the composition so the error stays
    // `mean_dim`'s ("mean of an empty dimension is undefined") instead of a
    // silent division by zero here.
    return rms_norm_composed(input, weight, eps~)
  }
  let xd = input.data
  let wd = weight.data
  let n = input.numel()
  let dt = input.dtype
  let dn = d.to_double()
  let data = Array::make(n, 0.0)
  let mut base = 0
  while base < n {
    let mut s = 0.0
    let mut i = 0
    while i < d {
      let v = xd[base + i]
      s = s + dt.cast_value(v * v)
      i = i + 1
    }
    // `sum_dim` rounds the whole f64 accumulation once before `div_scalar`
    // divides it; skipping this cast is worth one ulp on f32.
    let summed = dt.cast_value(s)
    let mean_square = dt.cast_value(summed / dn)
    let denom = dt.cast_value(dt.cast_value(mean_square + eps).sqrt())
    let mut j = 0
    while j < d {
      let q = dt.cast_value(xd[base + j] / denom)
      data[base + j] = dt.cast_value(q * wd[j])
      j = j + 1
    }
    base = base + d
  }
  @tensor.Tensor::from_data_unchecked(
    data,
    input.shape,
    dtype=input.dtype,
    device=input.device,
  )
}
