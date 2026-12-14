///|
/// Constant padding on the trailing axes (`torch.nn.functional.pad` with a
/// single fill value).
///
/// `pads` follows the PyTorch ordering: pairs are given from the last axis
/// backwards, so `[left, right, top, bottom]` pads the last axis on the left
/// and right and the second-to-last axis on the top and bottom. At most
/// `rank` axes may be named, and every amount must be non-negative.
///
/// The backward pass is a pure crop: padded positions do not depend on the
/// input, so their incoming gradient is discarded.
pub fn pad(
  t : @tensor.Tensor,
  pads : Array[Int32],
  value~ : Double = 0.0,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if pads.length() % 2 != 0 {
    raise @core.InvalidArgument("pad expects an even number of pad amounts")
  }
  if pads.length() / 2 > rank {
    raise @core.InvalidArgument(
      "pad names \{pads.length() / 2} axes but the input has rank \{rank}",
    )
  }
  for p in pads {
    if p < 0 {
      raise @core.InvalidArgument("pad amounts must be non-negative")
    }
  }
  let out_shape = t.shape.copy()
  let mut axis = rank - 1
  let mut i = 0
  while i < pads.length() {
    out_shape[axis] = out_shape[axis] + pads[i] + pads[i + 1]
    axis = axis - 1
    i = i + 2
  }
  let in_strides = t.strides
  let out_strides = @core.contiguous_strides(out_shape)
  let n = numel_of(out_shape)
  let xdata = t.data
  let data = Array::make(n, 0.0)
  // Per-axis left pad, aligned to the input axes; a negative sentinel means
  // "this axis is not padded".
  let left = Array::make(rank, 0)
  let padded = Array::make(rank, false)
  let mut axis2 = rank - 1
  let mut j = 0
  while j < pads.length() {
    left[axis2] = pads[j]
    padded[axis2] = true
    axis2 = axis2 - 1
    j = j + 2
  }
  for flat in 0..<n {
    let mut src = 0
    let mut inside = true
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if padded[k] {
        let c = coord - left[k]
        if c < 0 || c >= t.shape[k] {
          inside = false
        } else {
          src = src + c * in_strides[k]
        }
      } else {
        src = src + coord * in_strides[k]
      }
    }
    data[flat] = if inside { xdata[src] } else { value }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      let mut src = 0
      let mut inside = true
      for k in 0..<rank {
        let coord = flat / out_strides[k] % out_shape[k]
        if padded[k] {
          let c = coord - left[k]
          if c < 0 || c >= t.shape[k] {
            inside = false
          } else {
            src = src + c * in_strides[k]
          }
        } else {
          src = src + coord * in_strides[k]
        }
      }
      if inside {
        gt[src] = gt[src] + g[flat]
      }
    }
    @tensor.acc_grad(t, gt)
  })
}
