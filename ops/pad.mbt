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
    // S156: 这一行原来是 `out_shape[axis] + pads[i] + pads[i + 1]`，全在 `Int32` 里。
    // `pad(zeros([1]), [2147483647, 0])` 的和是 `2^31`，回绕成 `-2^31`，`numel_of` 跟着
    // 得负数，`Array::make` 的负长度把整个进程打死（`PanicError`，不是 `TorchError`）：
    // 参数里写了个大数就能让宿主进程退出，这条路径比「结果错」更糟。
    //
    // 加法先抬到 `Int64`，逐轴判一次上限。多轴乘积越限仍由 `tracked_output` 那道
    // `@core.numel` 拒绝——这里只需要挡住「单个轴自己就装不下」。
    let grown = out_shape[axis].to_int64() +
      pads[i].to_int64() +
      pads[i + 1].to_int64()
    if grown > @core.numel_cap() {
      raise @core.InvalidArgument(
        "pad result needs \{grown} elements on axis \{axis}, above the \{@core.numel_cap()} limit",
      )
    }
    out_shape[axis] = grown.to_int()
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
