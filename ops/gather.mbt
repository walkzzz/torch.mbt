///|
/// Takes values along one axis by index (`torch.gather`).
///
/// `indices` has the rank of `t`, and the result has the shape of `indices`: for
/// every output position the coordinate on axis `dim` is replaced by the value
/// read from `indices` at that position, while the other coordinates are taken
/// verbatim. That is why `indices` must be no wider than `t` on every axis except
/// `dim`, and why repeated indices are perfectly legal — a table lookup does
/// exactly that, and the gradient accumulates the repeats.
///
/// The backward pass scatter-adds the upstream gradient back to the positions the
/// forward pass read, so a row addressed three times receives three times the
/// gradient. Positions no index mentions get exactly 0, which is the property a
/// training loop depends on.
pub fn gather(
  t : @tensor.Tensor,
  dim : Int32,
  indices : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("gather needs at least one axis")
  }
  if indices.rank() != rank {
    raise @core.InvalidArgument(
      "gather index rank \{indices.rank()} must equal data rank \{rank}",
    )
  }
  let d = resolve_dim(dim, rank)
  for k in 0..<rank {
    if k != d && indices.shape[k] > t.shape[k] {
      raise @core.ShapeMismatch(
        "gather index axis \{k} is \{indices.shape[k]}, wider than the data's \{t.shape[k]}",
      )
    }
  }
  let out_shape = indices.shape.copy()
  let n = numel_of(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let limit = t.shape[d]
  let selector = indices.data
  // Resolve every source offset once: the backward pass needs exactly the same
  // offsets, and recomputing them twice is how the two directions drift apart.
  let offsets = Array::make(n, 0)
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let mut src = 0
    let mut picked = 0
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if k == d {
        let raw = selector[flat]
        if raw != raw.floor() {
          raise @core.InvalidArgument("gather index \{raw} is not an integer")
        }
        // Judge the range in the `Double` domain, before the cast. `to_int` is
        // not a checked conversion: it saturates (2^32 arrives as 2147483647),
        // so a range test written after it is testing the saturator, not the
        // user's index, and the message quotes a number the caller never wrote.
        // `inf` reaches this line (its floor is itself) and is caught right here.
        if raw < 0.0 || raw >= limit.to_double() {
          raise @core.IndexOutOfBounds(
            "gather index \{raw} outside [0, \{limit}) on axis \{d}",
          )
        }
        picked = raw.to_int()
      } else {
        src = src + coord * in_strides[k]
      }
    }
    // No second range test here: `picked` came from a `Double` already proven to
    // lie in `[0, limit)` above, and `limit` is an axis length, so the cast is
    // exact. Two copies of one rule is how the two copies drift.
    offsets[flat] = src + picked * in_strides[d]
    data[flat] = t.data[offsets[flat]]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[offsets[flat]] = gt[offsets[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}
