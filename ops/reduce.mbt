///|
/// Sum of all elements, as a rank-0 tensor.
pub fn sum(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  let out = @tensor.tracked_output([t.sum_all()], [], t.dtype, t.device, [t], fn(
    g,
  ) {
    @tensor.acc_grad(t, Array::make(t.numel(), g[0]))
  })
  out
}

///|
/// Mean of all elements, as a rank-0 tensor.
pub fn mean(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  let n = t.numel()
  if n == 0 {
    raise @core.InvalidArgument(
      "mean of an empty tensor is undefined, got shape \{@core.shape_to_str(t.shape)}",
    )
  }
  @tensor.tracked_output(
    [t.sum_all() / n.to_double()],
    [],
    t.dtype,
    t.device,
    [t],
    fn(g) { @tensor.acc_grad(t, Array::make(n, g[0] / n.to_double())) },
  )
}

///|
fn reduced_shape(
  shape : Array[Int32],
  dim : Int32,
  keepdim : Bool,
) -> Array[Int32] {
  let out = []
  for i, d in shape {
    if i == dim {
      if keepdim {
        out.push(1)
      }
    } else {
      out.push(d)
    }
  }
  out
}

///|
/// Sum along one dimension.
pub fn sum_dim(
  t : @tensor.Tensor,
  dim : Int32,
  keepdim~ : Bool = false,
) -> @tensor.Tensor raise @core.TorchError {
  let d = resolve_dim(dim, t.rank())
  let rank = t.shape.length()
  let out_shape = reduced_shape(t.shape, d, keepdim)
  let out_strides = @core.contiguous_strides(out_shape)
  let n = t.numel()
  let data = Array::make(numel_of(out_shape), 0.0)
  let out_map = Array::make(n, 0)
  // 0.1.468: walk the input as a coordinate odometer and carry the output
  // offset `o` incrementally, instead of calling `coords_of` (which allocates
  // one coordinate array per element and does `rank` divisions per axis).
  // `delta[k]` is how much `o` changes when input axis `k` steps by one: the
  // reduce axis `d` never changes the output coordinate (0), every other axis
  // maps to its own output axis (`k`, or `k - 1` past `d` when `keepdim` is
  // false). The output position of each element is the same number as the
  // old `sum coords[k] * out_strides[...]`, and the addition order per output
  // slot is still ascending `flat`, so the result is bit-for-bit identical.
  let delta = Array::make(rank, 0)
  for k in 0..<rank {
    if k != d {
      let ok = if keepdim { k } else if k < d { k } else { k - 1 }
      delta[k] = out_strides[ok]
    }
  }
  let coords = Array::make(rank, 0)
  let mut o = 0
  let mut flat = 0
  while flat < n {
    out_map[flat] = o
    data[o] = data[o] + t.data[flat]
    flat = flat + 1
    if flat < n {
      let mut k = rank - 1
      while k >= 0 {
        let next = coords[k] + 1
        if next == t.shape[k] {
          coords[k] = 0
          o = o - (t.shape[k] - 1) * delta[k]
          k = k - 1
        } else {
          coords[k] = next
          o = o + delta[k]
          break
        }
      }
    }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(n, 0.0)
    for i in 0..<n {
      gt[i] = g[out_map[i]]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
/// Mean along one dimension.
pub fn mean_dim(
  t : @tensor.Tensor,
  dim : Int32,
  keepdim~ : Bool = false,
) -> @tensor.Tensor raise @core.TorchError {
  let d = resolve_dim(dim, t.rank())
  if t.shape[d] == 0 {
    raise @core.InvalidArgument(
      "mean_dim of an empty dimension is undefined, got shape \{@core.shape_to_str(t.shape)} at dim \{d}",
    )
  }
  let count = t.shape[d].to_double()
  let summed = sum_dim(t, d, keepdim~)
  div_scalar(summed, count)
}

///|
/// Global maximum as a rank-0 tensor (no gradient).
pub fn max(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  if t.numel() == 0 {
    raise @core.InvalidArgument(
      "max of an empty tensor is undefined, got shape \{@core.shape_to_str(t.shape)}",
    )
  }
  @tensor.Tensor::from_data([t.max_value()], [], dtype=t.dtype, device=t.device)
}

///|
/// Global minimum as a rank-0 tensor (no gradient).
pub fn min(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  if t.numel() == 0 {
    raise @core.InvalidArgument(
      "min of an empty tensor is undefined, got shape \{@core.shape_to_str(t.shape)}",
    )
  }
  @tensor.Tensor::from_data([t.min_value()], [], dtype=t.dtype, device=t.device)
}

///|
/// Index of the global maximum, as a rank-0 `i32` tensor.
///
/// The index is an integer, so it is not stored in the input's dtype: `bool`
/// folds every nonzero value to 1 (`argmax([0, 0, 1])` used to answer 1, a
/// position that does not hold the maximum) and `f16` holds consecutive integers
/// exactly only up to 2048 (a 4100-element tensor whose maximum sits at 4099 used
/// to answer 4100, one past the end). `topk` returns its indices as `i32` for the
/// same reason.
///
/// The first NaN wins, matching `Tensor::max_value`: comparisons cannot rank a
/// NaN, so leaving it to `>` would make the reported index depend on where the
/// NaN sits (`argmax([NaN, 5])` and `argmax([5, NaN])` would disagree about what
/// "the maximum" is).
pub fn argmax(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  if t.numel() == 0 {
    raise @core.InvalidArgument(
      "argmax of an empty tensor is undefined, got shape \{@core.shape_to_str(t.shape)}",
    )
  }
  let mut best = 0
  let mut best_v = t.data[0]
  for i in 0..<t.data.length() {
    let v = t.data[i]
    if v != v {
      best = i
      break
    }
    if v > best_v {
      best_v = v
      best = i
    }
  }
  @tensor.Tensor::from_data(
    [best.to_double()],
    [],
    dtype=@core.I32,
    device=t.device,
  )
}
