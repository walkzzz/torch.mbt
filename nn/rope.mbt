///|
/// Rotary position embedding (RoPE, Su et al. 2021) applied on the last axis.
///
/// The rotation is a **pairwise** one: dimension `2i` mixes with `2i+1`, each
/// pair rotating by `theta_i * position` with `theta_i = base^(-2i/d)`. That is
/// why `dim` must be even — an odd head dim has no pair for its last slot, and
/// the reference implementations refuse it rather than leaving one coordinate
/// unrotated and silently breaking the relative-position property.
///
/// The property callers rely on is: `dot(rope(q, m), rope(k, n))` depends only on
/// `m - n`. The unit tests pin it directly, because a rotation built from the
/// wrong pairing (`0` with `d/2`, which is the "half split" reading of
/// `rotate_half` in some blog posts) still preserves each vector's norm and looks
/// right in isolation — it only breaks the pairwise difference rule.
///
/// `offset` lets a decoder continue a sequence: the table is generated for
/// `offset ..< offset + T` instead of starting at zero, which is what a KV cache
/// needs when the new token arrives at position `T`.

///|
/// `theta_i = base^(-2i / dim)` as a `[dim / 2]` table, in `Float` order.
pub fn rope_theta(
  dim : Int32,
  base~ : Double = 10000.0,
) -> Array[Double] raise @core.TorchError {
  if dim < 2 || dim % 2 != 0 {
    raise @core.InvalidArgument(
      "RoPE needs an even dim of at least 2, got \{dim}",
    )
  }
  let half = dim / 2
  let out : Array[Double] = Array::make(half, 0.0)
  // `@math.pow` on Doubles keeps full precision for the table: `theta` is applied
  // as a constant, so an f32 table would quantise the frequency itself.
  let mut i = 0
  while i < half {
    let exponent = 2.0 * i.to_double() / dim.to_double()
    out[i] = 1.0 / @math.pow(base, exponent)
    i = i + 1
  }
  out
}

///|
/// `cos(pos * theta)` and `sin(pos * theta)` for `pos` in `offset ..< offset + len`,
/// each `[len, dim]` with the pair duplicated (`[c, c, c', c', ...]`) so it can be
/// multiplied against a `[..., dim]` tensor without a gather.
pub fn rope_table(
  len : Int32,
  dim : Int32,
  base~ : Double = 10000.0,
  offset~ : Int32 = 0,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  if len < 0 {
    raise @core.InvalidArgument("RoPE length must be non-negative, got \{len}")
  }
  if offset < 0 {
    raise @core.InvalidArgument(
      "RoPE offset must be non-negative, got \{offset}",
    )
  }
  let theta = rope_theta(dim, base~)
  let half = dim / 2
  let n = len * dim
  let cos_data : Array[Double] = Array::make(n, 0.0)
  let sin_data : Array[Double] = Array::make(n, 0.0)
  let mut t = 0
  while t < len {
    let pos = (offset + t).to_double()
    let mut j = 0
    while j < dim {
      // The two halves share angles: slot `j` and slot `j + dim/2` rotate by the
      // same `theta[j]`. That is the convention `rotate_half` implements (split
      // the head in halves, negative-rotate the second), and it is the one the
      // published Llama / Qwen checkpoints were trained with. Pairing adjacent
      // slots instead (`theta[j / 2]`, used by GPT-J-style checkpoints) also
      // preserves the norm, so a mismatch here is invisible without the
      // relative-position test.
      let angle = pos * theta[j % half]
      // `@math.sin` / `@math.cos` take radians. `nn` deliberately does not depend
      // on `numerics` (that package holds hot scalar kernels, not layer code), so
      // the table pays libm here -- it is built once per sequence, not per token.
      let c = @math.cos(angle)
      let s = @math.sin(angle)
      cos_data[t * dim + j] = c
      sin_data[t * dim + j] = s
      j = j + 1
    }
    t = t + 1
  }
  (
    @tensor.Tensor::from_data(cos_data, [len, dim]),
    @tensor.Tensor::from_data(sin_data, [len, dim]),
  )
}

///|
/// Rotation by 90° inside each adjacent pair, keeping the layout: `[x1, -x0, x3, -x2, ...]`.
fn rotate_half(
  x : @tensor.Tensor,
  dim : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  // `dim` is the *axis*, so the half-width must come from the shape. Halving the
  // axis index instead (the first version did) produces `[.., 2]` for a width-4
  // axis, and the shape error surfaces one call later in `mul` -- caught by the
  // norm test, which is exactly why the norm test exists.
  let half = x.shape[dim] / 2
  let first = @ops.narrow(x, dim, 0, half)
  let second = @ops.narrow(x, dim, half, half)
  // `concat(-second, first)` puts `-x[2i+1]` under `x[2i]` and `x[2i]` under
  // `x[2i+1]`, which is the rotation matrix `[[c, -s], [s, c]]` written out.
  @ops.concat(@ops.mul_scalar(second, -1.0), first, dim~)
}

///|
/// Applies RoPE to `x` of shape `[..., T, dim]`, positions `offset ..< offset + T`.
///
/// Any leading axes are fine: the tables are built as `[T, dim]` and broadcast.
pub fn apply_rope(
  x : @tensor.Tensor,
  base~ : Double = 10000.0,
  offset~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = x.rank()
  if rank < 2 {
    raise @core.InvalidArgument(
      "RoPE expects at least a [T, dim] tensor, got \{@core.shape_to_str(x.shape)}",
    )
  }
  let dim = x.shape[rank - 1]
  let len = x.shape[rank - 2]
  // The table is F32, so only F32 inputs have a composed path to match; with
  // no graph to build a single pass over the buffer replaces the table tensors,
  // the rotate-half copy and the three full-size broadcast passes.
  let needs_grad = @core.is_grad_enabled() && x.requires_grad
  if !needs_grad && x.dtype == @core.F32 {
    return apply_rope_fused(x, base, offset)
  }
  let (cos, sin) = rope_table(len, dim, base~, offset~)
  // `[T, dim]` -> `[1, ..., T, dim]` so the product broadcasts over batch/heads.
  let cos_shape : Array[Int32] = Array::make(rank, 1)
  cos_shape[rank - 2] = len
  cos_shape[rank - 1] = dim
  let cos_b = cos.reshape(cos_shape)
  let sin_b = sin.reshape(cos_shape)
  @ops.add(@ops.mul(x, cos_b), @ops.mul(rotate_half(x, rank - 1), sin_b))
}
