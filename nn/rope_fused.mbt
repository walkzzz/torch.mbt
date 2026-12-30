///|
/// Inference-only fused `apply_rope` fast path. The composed path builds two
/// `[T, dim]` F32 tables with libm `cos`/`sin`, then allocates a whole-tensor
/// `mul`, a `narrow`/`narrow`/`mul_scalar`/`concat` rotate-half sequence, a
/// second `mul` and an `add` — every one of them a full-size intermediate. This
/// entry keeps the same table values (same `theta`, same angle expression,
/// same F32 rounding) and writes the result straight into one buffer, rounding
/// each operator exactly where the composition does:
///
///   `out = cast(cast(x * cos) + cast(rotate_half_cast(x) * sin))`
///
/// where the rotate-half half is `cast(-x[j + dim/2])` and the other half is
/// `x[j - dim/2]`. The validation order matches `rope_table` (`offset` then
/// `rope_theta`) so refusal wording is unchanged. Callers reserve this entry
/// for F32 inputs with no gradient demand; anything else stays on the composed
/// path where its dtype refusal (`DTypeMismatch` against the F32 tables) and
/// autograd graph are built exactly as before.
fn apply_rope_fused(
  x : @tensor.Tensor,
  base : Double,
  offset : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  if offset < 0 {
    raise @core.InvalidArgument(
      "RoPE offset must be non-negative, got \{offset}",
    )
  }
  let rank = x.rank()
  let dim = x.shape[rank - 1]
  let len = x.shape[rank - 2]
  let theta = rope_theta(dim, base~)
  let half = dim / 2
  let dtype = x.dtype
  // Same table the composed path builds, kept as flat F32-rounded doubles so
  // each read is the exact value `cos_b.data` / `sin_b.data` would hand over.
  let cos_t = Array::make(len * dim, 0.0)
  let sin_t = Array::make(len * dim, 0.0)
  let mut t = 0
  while t < len {
    let pos = (offset + t).to_double()
    let mut j = 0
    while j < dim {
      let angle = pos * theta[j % half]
      cos_t[t * dim + j] = dtype.cast_value(@math.cos(angle))
      sin_t[t * dim + j] = dtype.cast_value(@math.sin(angle))
      j = j + 1
    }
    t = t + 1
  }
  let n = x.numel()
  let data = Array::make(n, 0.0)
  let xd = x.data
  let mut k = 0
  while k < n {
    let row = k / dim
    let j = k % dim
    let tj = row % len * dim + j
    let cos_v = cos_t.unsafe_get(tj)
    let sin_v = sin_t.unsafe_get(tj)
    let first = dtype.cast_value(xd.unsafe_get(k) * cos_v)
    let rh = if j < half {
      dtype.cast_value(-xd.unsafe_get(row * dim + j + half))
    } else {
      xd.unsafe_get(row * dim + j - half)
    }
    let second = dtype.cast_value(rh * sin_v)
    data.unsafe_set(k, dtype.cast_value(first + second))
    k = k + 1
  }
  @tensor.Tensor::from_buffer(data, x.shape, dtype~, device=x.device)
}
