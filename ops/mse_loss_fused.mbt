///|
/// Inference-only fused `mse_loss` fast path. The composed path is
/// `sub -> mul -> sum/mean`: two full-size intermediates, then a scalar walk
/// over the squared buffer. This entry recomputes each `cast(pred - target)`
/// and `cast(diff * diff)` once in ascending flat order while accumulating the
/// total for the reduced forms, matching every rounding point of the
/// composition bit for bit (`sum` casts the double total once; `mean` divides
/// it by the element count before the same single cast; `none` keeps the
/// squared buffer with the input's shape).
///
/// Callers reserve this entry for same-shape, same-dtype, same-device float
/// inputs with no gradient demand and a non-empty buffer. Anything else —
/// broadcasting shapes, dtype/device mismatches, non-float inputs, the empty
/// tensor (whose `mean` refusal belongs to the composed path) and calls that
/// build a graph — stays on the composition untouched.
fn mse_loss_fused(
  pred : @tensor.Tensor,
  target : @tensor.Tensor,
  reduction : String,
) -> @tensor.Tensor raise @core.TorchError {
  let dtype = pred.dtype
  let n = pred.numel()
  let pd = pred.data
  let td = target.data
  if reduction == "none" {
    let data = Array::make(n, 0.0)
    let mut i = 0
    while i < n {
      let diff = dtype.cast_value(pd.unsafe_get(i) - td.unsafe_get(i))
      data.unsafe_set(i, dtype.cast_value(diff * diff))
      i = i + 1
    }
    return @tensor.Tensor::from_buffer(
      data,
      pred.shape,
      dtype~,
      device=pred.device,
    )
  }
  let mut acc = 0.0
  let mut i = 0
  while i < n {
    let diff = dtype.cast_value(pd.unsafe_get(i) - td.unsafe_get(i))
    let square = dtype.cast_value(diff * diff)
    acc = acc + square
    i = i + 1
  }
  let total = if reduction == "sum" { acc } else { acc / n.to_double() }
  @tensor.Tensor::from_buffer(
    [dtype.cast_value(total)],
    [],
    dtype~,
    device=pred.device,
  )
}
