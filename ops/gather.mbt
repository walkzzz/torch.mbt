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
  let in_strides = t.strides
  let limit = t.shape[d]
  let selector = indices.data
  // 0.1.457: resolve every source offset once (the backward pass needs exactly
  // the same offsets, and recomputing them twice is how the two directions
  // drift apart). Along the last axis the output is read in slabs of
  // `out_shape[d]` consecutive flat indices: inside a slab only the `dim`
  // coordinate changes, and that coordinate is `selector[flat] * in_strides[d]`;
  // the slab's non-`dim` offset (`base`) is advanced by an odometer over the
  // leading axes once per slab. That removes the per-element divisions from the
  // hot `gather(..., dim=-1)` case (vocabulary / feature lookup, KV decode)
  // while keeping the single pass that fills `offsets` and `data` together — the
  // 0.1.457 benchmark showed both a separate coordinate pass and an out-of-line
  // 0.1.464: the non-last-axis route also moved off the per-element divisions
  // (see the comment on that branch); it walks a full-rank odometer in
  // ascending flat order so refusal order is unchanged.
  let offsets = Array::make(n, 0)
  let data = Array::make(n, 0.0)
  let dim_stride = in_strides[d]
  if d == rank - 1 {
    let inner = out_shape[d]
    let slabs = if inner == 0 { 0 } else { n / inner }
    let walk_rank = rank - 1
    let walk_strides = Array::make(walk_rank, 0)
    for k in 0..<walk_rank {
      walk_strides[k] = in_strides[k]
    }
    let walk_coords = Array::make(walk_rank, 0)
    let mut base = 0
    let mut slab = 0
    while slab < slabs {
      let flat_base = slab * inner
      let mut j = 0
      while j < inner {
        let flat = flat_base + j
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
        let picked = raw.to_int()
        // No second range test here: `picked` came from a `Double` already proven
        // to lie in `[0, limit)` above, and `limit` is an axis length, so the
        // cast is exact. Two copies of one rule is how the two copies drift.
        let src = base + picked * dim_stride
        offsets[flat] = src
        data[flat] = t.data[src]
        j = j + 1
      }
      slab = slab + 1
      if slab < slabs {
        let mut k = walk_rank - 1
        while k >= 0 {
          let next = walk_coords[k] + 1
          if next == out_shape[k] {
            walk_coords[k] = 0
            base = base - (out_shape[k] - 1) * walk_strides[k]
            k = k - 1
          } else {
            walk_coords[k] = next
            base = base + walk_strides[k]
            break
          }
        }
      }
    }
  } else {
    // 0.1.464: the non-last-axis route keeps scanning flat indices in
    // ascending order (so the first offending element a refusal quotes is the
    // same one as before), but walks a coordinate odometer over all `rank`
    // axes instead of dividing `flat / out_strides[k] % out_shape[k]` per axis
    // per element. `base` is the contribution of every axis except `dim`; when
    // the odometer wraps an axis `k != dim` its contribution is reset from
    // `(out_shape[k] - 1) * in_strides[k]` to 0, and stepping `k == dim` leaves
    // `base` alone because that axis' offset comes from `selector[flat]`.
    let walk_coords = Array::make(rank, 0)
    let mut base = 0
    let mut flat = 0
    while flat < n {
      let raw = selector[flat]
      if raw != raw.floor() {
        raise @core.InvalidArgument("gather index \{raw} is not an integer")
      }
      // Same `Double`-domain range rule as the last-axis route above.
      if raw < 0.0 || raw >= limit.to_double() {
        raise @core.IndexOutOfBounds(
          "gather index \{raw} outside [0, \{limit}) on axis \{d}",
        )
      }
      let src = base + raw.to_int() * dim_stride
      offsets[flat] = src
      data[flat] = t.data[src]
      flat = flat + 1
      if flat < n {
        let mut k = rank - 1
        while k >= 0 {
          let next = walk_coords[k] + 1
          if next == out_shape[k] {
            walk_coords[k] = 0
            if k != d {
              base = base - (out_shape[k] - 1) * in_strides[k]
            }
            k = k - 1
          } else {
            walk_coords[k] = next
            if k != d {
              base = base + in_strides[k]
            }
            break
          }
        }
      }
    }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[offsets[flat]] = gt[offsets[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}
