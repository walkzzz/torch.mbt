///|
/// Inference-only fused `RMSNorm` fast path. Scans one `[rows, d]` row at a
/// time straight into the final buffer, avoiding the intermediate tensors the
/// composed path allocates (`mul -> mean_dim -> add_scalar -> sqrt -> div ->
/// mul`). Every rounding point and accumulation order matches that composition
/// bit for bit: each `x * x` is cast to the storage dtype before the running
/// sum (which starts at `0.0` and runs in ascending column order), the sum is
/// cast once before dividing by `d`, `eps` is added to the cast mean and
/// rounded again, `sqrt` keeps the composed path's negative-input NaN rule, and
/// the final divide and weight multiply are each rounded once.
///
/// Callers reserve this entry for a float input whose `weight` shares its
/// dtype and device and is shaped exactly `[d]`, and for calls that do not need
/// a graph. Anything else stays on the composed path so its validation order,
/// broadcast semantics and refusal wording are untouched.
fn rmsnorm_fused(
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  eps : Double,
  rows : Int32,
  d : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let dtype = input.dtype
  let data = Array::make(input.numel(), 0.0)
  let xd = input.data
  let wd = weight.data
  let count = d.to_double()
  let mut row = 0
  while row < rows {
    let base = row * d
    let mut sum = 0.0
    let mut j = 0
    while j < d {
      let xv = xd.unsafe_get(base + j)
      let square = dtype.cast_value(xv * xv)
      sum = sum + square
      j = j + 1
    }
    let sum_rounded = dtype.cast_value(sum)
    let mean = dtype.cast_value(sum_rounded / count)
    let shifted = dtype.cast_value(mean + eps)
    let sqrt_value = if shifted < 0.0 { 0.0 / 0.0 } else { shifted.sqrt() }
    let denom = dtype.cast_value(sqrt_value)
    j = 0
    while j < d {
      let normed = dtype.cast_value(xd.unsafe_get(base + j) / denom)
      data.unsafe_set(base + j, dtype.cast_value(normed * wd.unsafe_get(j)))
      j = j + 1
    }
    row = row + 1
  }
  @tensor.Tensor::from_buffer(data, input.shape, dtype~, device=input.device)
}
