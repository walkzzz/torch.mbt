///|
/// Inference-only fused `group_norm` fast path. Processes one normalized group
/// row at a time straight into the final buffer. Every rounding point and the
/// ascending accumulation order match the composition `reshape -> mean_dim ->
/// sub -> mul -> mean_dim -> add_scalar -> sqrt -> div -> reshape` followed by
/// optional per-channel `mul(gamma)` / `add(beta)`, bit for bit.
///
/// Callers reserve this entry for `cg * rest > 0`, float inputs, optional affine
/// tensors that share the input dtype/device (their shapes may be anything with
/// `numel == C`, since the composed path reshapes them to `[1, C, 1, ...]`), and
/// calls that do not need a graph.
fn group_norm_fused(
  input : @tensor.Tensor,
  gamma : @tensor.Tensor?,
  beta : @tensor.Tensor?,
  eps : Double,
  rows : Int32,
  num_groups : Int32,
  cg : Int32,
  rest : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let dtype = input.dtype
  let width = cg * rest
  let count = width.to_double()
  let data = Array::make(input.numel(), 0.0)
  let xd = input.data
  let has_gamma = match gamma {
    Some(_) => true
    None => false
  }
  let has_beta = match beta {
    Some(_) => true
    None => false
  }
  let gd : Array[Double] = match gamma {
    Some(g) => g.data
    None => []
  }
  let bd : Array[Double] = match beta {
    Some(b) => b.data
    None => []
  }
  let mut row = 0
  while row < rows {
    let base = row * width
    let mut sum = 0.0
    let mut j = 0
    while j < width {
      sum = sum + xd.unsafe_get(base + j)
      j = j + 1
    }
    let sum_rounded = dtype.cast_value(sum)
    let mu = dtype.cast_value(sum_rounded / count)
    let mut square_sum = 0.0
    j = 0
    while j < width {
      let centered = dtype.cast_value(xd.unsafe_get(base + j) - mu)
      data.unsafe_set(base + j, centered)
      let square = dtype.cast_value(centered * centered)
      square_sum = square_sum + square
      j = j + 1
    }
    let square_sum_rounded = dtype.cast_value(square_sum)
    let variance = dtype.cast_value(square_sum_rounded / count)
    let shifted = dtype.cast_value(variance + eps)
    let sqrt_value = if shifted < 0.0 { 0.0 / 0.0 } else { shifted.sqrt() }
    let denom = dtype.cast_value(sqrt_value)
    let group_base = row % num_groups * cg
    let mut lc = 0
    while lc < cg {
      let ch = group_base + lc
      let gamma_value = if has_gamma { gd.unsafe_get(ch) } else { 1.0 }
      let beta_value = if has_beta { bd.unsafe_get(ch) } else { 0.0 }
      let mut rr = 0
      while rr < rest {
        let idx = base + lc * rest + rr
        let normed = dtype.cast_value(data.unsafe_get(idx) / denom)
        let scaled = if has_gamma {
          dtype.cast_value(normed * gamma_value)
        } else {
          normed
        }
        data.unsafe_set(
          idx,
          if has_beta {
            dtype.cast_value(scaled + beta_value)
          } else {
            scaled
          },
        )
        rr = rr + 1
      }
      lc = lc + 1
    }
    row = row + 1
  }
  @tensor.Tensor::from_buffer(data, input.shape, dtype~, device=input.device)
}
