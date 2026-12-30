///|
/// Inference-only fused `layer_norm` fast path. Scans one `[rows, d]` row at a
/// time straight into the final buffer, avoiding the intermediate tensors the
/// composed path allocates. Every rounding point and accumulation order matches
/// the composition `mean_dim -> sub -> mul -> mean_dim -> add_scalar -> sqrt ->
/// div -> mul -> add` bit for bit: sums start at `0.0` and run in ascending
/// column order, each operator's `tracked_output` cast is reproduced once, and
/// `sqrt` keeps the composed path's negative-input NaN rule.
///
/// Callers reserve this entry for `d > 0`, float inputs whose `gamma`/`beta`
/// share the input dtype and device, both shaped `[d]` or `[1, d]`, and calls
/// that do not need a graph. Anything else stays on the composed path so its
/// validation order and refusal wording are untouched.
fn layer_norm_fused(
  input : @tensor.Tensor,
  gamma : @tensor.Tensor,
  beta : @tensor.Tensor,
  eps : Double,
  rows : Int32,
  d : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let dtype = input.dtype
  let data = Array::make(input.numel(), 0.0)
  let xd = input.data
  let gd = gamma.data
  let bd = beta.data
  let count = d.to_double()
  let mut row = 0
  while row < rows {
    let base = row * d
    let mut sum = 0.0
    let mut j = 0
    while j < d {
      sum = sum + xd.unsafe_get(base + j)
      j = j + 1
    }
    let sum_rounded = dtype.cast_value(sum)
    let mu = dtype.cast_value(sum_rounded / count)
    let mut square_sum = 0.0
    j = 0
    while j < d {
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
    j = 0
    while j < d {
      let centered = data.unsafe_get(base + j)
      let normed = dtype.cast_value(centered / denom)
      let scaled = dtype.cast_value(normed * gd.unsafe_get(j))
      data.unsafe_set(base + j, dtype.cast_value(scaled + bd.unsafe_get(j)))
      j = j + 1
    }
    row = row + 1
  }
  @tensor.Tensor::from_buffer(data, input.shape, dtype~, device=input.device)
}
