///|
/// Element-wise select: `out[i] = condition[i] != 0 ? a[i] : b[i]`.
///
/// This is the masking primitive that pairs with `equal_mask` and the comparison
/// results the reductions produce — the standard way to apply a causal or
/// padding mask to attention scores without leaving the autograd graph.
///
/// All three operands broadcast against each other. The gradient follows the
/// condition: it flows into `a` wherever the select took `a`, into `b` wherever
/// it took `b`, and the condition itself is not differentiable.
pub fn select(
  condition : @tensor.Tensor,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  // `a` and `b` must share dtype and device (the output has one of each), but the
  // condition is only ever read as "zero or not" -- a BOOL or I32 mask is the
  // normal case, and requiring it to match `a`'s dtype is what made
  // `select(scores > 0, x, y)` raise `operands have different dtypes: f32 vs
  // bool`. Only its device has to agree.
  check_compatible(a, b)
  check_mask_device(a, condition)
  let out_shape = @core.broadcast_shape(
    @core.broadcast_shape(condition.shape, a.shape),
    b.shape,
  )
  let n = numel_of(out_shape)
  let ci = broadcast_index_map(out_shape, condition.shape)
  let ai = broadcast_index_map(out_shape, a.shape)
  let bi = broadcast_index_map(out_shape, b.shape)
  let data = Array::make(n, 0.0)
  // The mask is materialised once so the backward pass does not have to
  // re-derive the broadcast mapping per element.
  let take_a = Array::make(n, false)
  for k in 0..<n {
    let pick = condition.data[ci[k]] != 0.0
    take_a[k] = pick
    data[k] = if pick { a.data[ai[k]] } else { b.data[bi[k]] }
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(a.numel(), 0.0)
    let gb = Array::make(b.numel(), 0.0)
    for k in 0..<n {
      if take_a[k] {
        ga[ai[k]] = ga[ai[k]] + g[k]
      } else {
        gb[bi[k]] = gb[bi[k]] + g[k]
      }
    }
    @tensor.acc_grad(a, ga)
    @tensor.acc_grad(b, gb)
  })
}

///|
/// Sets the entries where `mask` is non-zero to `value`, leaving the rest alone.
///
/// `mask` broadcasts against `t`; the entry keeps the gradient of `t` wherever
/// it was not replaced, so masking out a padded position detaches it from the
/// loss without detaching the rest of the tensor.
pub fn masked_fill(
  t : @tensor.Tensor,
  mask : @tensor.Tensor,
  value~ : Double = 0.0,
) -> @tensor.Tensor raise @core.TorchError {
  check_mask_device(t, mask)
  let out_shape = @core.broadcast_shape(t.shape, mask.shape)
  let n = numel_of(out_shape)
  let ti = broadcast_index_map(out_shape, t.shape)
  let mi = broadcast_index_map(out_shape, mask.shape)
  let data = Array::make(n, 0.0)
  let keep = Array::make(n, false)
  for k in 0..<n {
    let fill = mask.data[mi[k]] != 0.0
    keep[k] = !fill
    data[k] = if fill { value } else { t.data[ti[k]] }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for k in 0..<n {
      if keep[k] {
        gt[ti[k]] = gt[ti[k]] + g[k]
      }
    }
    @tensor.acc_grad(t, gt)
  })
}
