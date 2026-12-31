///|
/// `where_(condition, a, b)`: PyTorch's spelling of `select`.
///
/// The audit that produced this file (`mtorch-缺口总清单-0.1.397.md`, G11) found
/// that porting a torch script meant rewriting every `torch.where(...)` by hand,
/// and that the hand-rewrite is where the graph gets dropped. This is the same
/// function under the name the scripts already use.
///
/// The trailing underscore is not decoration: `where` is a reserved word in
/// MoonBit, so `pub fn where` does not parse. `where_` is the escape the rest of
/// the ecosystem uses, and it keeps `git grep where_` unambiguous when reading a
/// translated script next to its original.
pub fn where_(
  condition : @tensor.Tensor,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  select(condition, a, b)
}

///|
/// A mask may be `BOOL` or the data's own dtype -- nothing else.
///
/// S62 pinned the opposite: every mask had to share `a`'s dtype, so a `BOOL`
/// tensor was refused with `operands have different dtypes: bool vs f32`. That
/// test even named the failure mode of relaxing it ("widening
/// `check_compatible` for a mask exception would let `BOOL` through"). Two
/// things changed the verdict (S247):
///
///   - `@ops.attention` has accepted a `BOOL` mask since 0.1.396, because that is
///     what a comparison produces and what decoder masks are built from. Two
///     masking entry points that disagree on the same argument is worse than
///     either rule alone.
///   - the workaround (multiplying a bool by a large negative number) reintroduces
///     exactly the arithmetic a mask exists to avoid, and it has a finite budget:
///     `-1e30` stops masking correctly once the scores pass `1e30`.
///
/// What is *not* relaxed: `F32` data against an `I32` mask still raises. Reading
/// arbitrary integers as booleans is where a "mask" quietly becomes a mis-scaled
/// multiply, and that was the real risk S62 was guarding against.
fn check_mask_device(
  t : @tensor.Tensor,
  mask : @tensor.Tensor,
) -> Unit raise @core.TorchError {
  if t.device != mask.device {
    raise @core.InvalidArgument(
      "mask lives on a different device: \{t.device.to_str()} vs \{mask.device.to_str()}",
    )
  }
  if mask.dtype != @core.BOOL && mask.dtype != t.dtype {
    raise @core.DTypeMismatch(
      "operands have different dtypes: \{t.dtype.to_str()} vs \{mask.dtype.to_str()}",
    )
  }
}

///|
/// `zeros_like(t)`: same shape, dtype and device, filled with `0.0`, no history.
pub fn zeros_like(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  full_like(t, fill_value=0.0)
}

///|
/// `ones_like(t)`: same shape, dtype and device, filled with `1.0`, no history.
pub fn ones_like(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  full_like(t, fill_value=1.0)
}

///|
/// `full_like(t, fill_value=v)`.
///
/// The result carries `t`'s dtype and device but **not** its gradient history:
/// it is a constant, and making it a differentiable multiple of `t` would put a
/// zero-valued branch into the graph for no reason. `requires_grad` is false for
/// the same reason; wrap it in `Tensor::from_owned` if a leaf is wanted.
pub fn full_like(
  t : @tensor.Tensor,
  fill_value~ : Double = 0.0,
) -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_owned(
    Array::make(t.numel(), fill_value),
    t.shape.copy(),
    dtype=t.dtype,
    device=t.device,
  )
}

///|
/// `masked_select(t, mask)`: the entries of `t` where `mask` is non-zero, in
/// row-major order, as a 1-D tensor.
///
/// `mask` broadcasts against `t` and may carry any dtype (see
/// `check_mask_device`). The gradient flows back to exactly the selected
/// positions -- the standard way to gather "the loss terms that count" without
/// leaving the tape.
pub fn masked_select(
  t : @tensor.Tensor,
  mask : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  check_mask_device(t, mask)
  let out_shape = @core.broadcast_shape(t.shape, mask.shape)
  let n = numel_of(out_shape)
  // 0.1.456: full-shape operands skip the identity index map (`k` directly).
  let ti = optional_broadcast_index_map(out_shape, t.shape)
  let mi = optional_broadcast_index_map(out_shape, mask.shape)
  // The positions are collected first so the backward pass does not have to
  // re-walk the mask and re-derive the broadcast mapping.
  let picked = Array(capacity=n)
  for k in 0..<n {
    let im = match mi {
      Some(m) => m[k]
      None => k
    }
    if mask.data[im] != 0.0 {
      let it = match ti {
        Some(m) => m[k]
        None => k
      }
      picked.push(it)
    }
  }
  let m = picked.length()
  let data = Array::make(m, 0.0)
  for j in 0..<m {
    data[j] = t.data[picked[j]]
  }
  @tensor.tracked_output(data, [m], t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for j in 0..<m {
      gt[picked[j]] = gt[picked[j]] + g[j]
    }
    @tensor.acc_grad(t, gt)
  })
}
