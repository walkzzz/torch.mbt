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
  let in_shape = t.shape
  let in_strides = t.strides
  let n = numel_of(out_shape)
  let xdata = t.data
  let data = Array::make(n, 0.0)
  // Per-axis left pad, aligned to the input axes; an unpadded axis keeps 0.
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
  // 0.1.459: the old copy loop recomputed `flat / out_strides[k] % out_shape[k]`
  // for every axis of every output element, in the forward copy and again in the
  // backward scatter. The output is now walked as rows along the trailing axis:
  // the outer axes advance as an odometer that maintains the row's source base
  // (`src_base`) and how many padded outer axes are out of range (`bad`)
  // incrementally, and each surviving row is three plain runs -- fill prefix,
  // copy the span that lands inside the input (stepping by `in_strides[last]`),
  // fill suffix. No division per element and none per axis; the one `n /
  // inner_out` only turns the total into a row count.
  if rank == 0 {
    data[0] = xdata[0]
  } else {
    let last = rank - 1
    let last_stride = in_strides[last]
    let inner_out = out_shape[last]
    let inner_in = in_shape[last]
    let left_in = if padded[last] { left[last] } else { 0 }
    let rows = if inner_out == 0 { 0 } else { n / inner_out }
    let outer = last
    let coords = Array::make(outer, 0)
    // Coordinate 0 on a padded outer axis is inside only when the axis has no
    // left pad and a non-empty input; its contribution to `src_base` is 0.
    let mut src_base = 0
    let mut bad = 0
    for k in 0..<outer {
      if padded[k] {
        if left[k] != 0 || in_shape[k] == 0 {
          bad = bad + 1
        }
      }
    }
    for r in 0..<rows {
      let row_out = r * inner_out
      if bad == 0 {
        for c in 0..<left_in {
          data[row_out + c] = value
        }
        let mut s = src_base
        let mut o = row_out + left_in
        for _ in 0..<inner_in {
          data[o] = xdata[s]
          o = o + 1
          s = s + last_stride
        }
        for c in (left_in + inner_in)..<inner_out {
          data[row_out + c] = value
        }
      } else {
        for c in 0..<inner_out {
          data[row_out + c] = value
        }
      }
      if r + 1 < rows {
        let mut k = outer - 1
        while k >= 0 {
          let old = coords[k]
          let wrapped = old + 1 >= out_shape[k]
          let next = if wrapped { 0 } else { old + 1 }
          if padded[k] {
            let lo = left[k]
            let hi = lo + in_shape[k]
            let was_in = old >= lo && old < hi
            let is_in = next >= lo && next < hi
            if was_in {
              src_base = src_base - (old - lo) * in_strides[k]
            }
            if is_in {
              src_base = src_base + (next - lo) * in_strides[k]
            }
            if was_in && !is_in {
              bad = bad + 1
            } else if !was_in && is_in {
              bad = bad - 1
            }
          } else {
            src_base = src_base + (next - old) * in_strides[k]
          }
          coords[k] = next
          if !wrapped {
            break
          }
          k = k - 1
        }
      }
    }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    if rank == 0 {
      gt[0] = gt[0] + g[0]
    } else {
      let last = rank - 1
      let last_stride = in_strides[last]
      let inner_out = out_shape[last]
      let inner_in = in_shape[last]
      let left_in = if padded[last] { left[last] } else { 0 }
      let rows = if inner_out == 0 { 0 } else { n / inner_out }
      let outer = last
      let coords = Array::make(outer, 0)
      let mut src_base = 0
      let mut bad = 0
      for k in 0..<outer {
        if padded[k] {
          if left[k] != 0 || in_shape[k] == 0 {
            bad = bad + 1
          }
        }
      }
      for r in 0..<rows {
        let row_out = r * inner_out
        if bad == 0 {
          let mut s = src_base
          let mut o = row_out + left_in
          for _ in 0..<inner_in {
            gt[s] = gt[s] + g[o]
            o = o + 1
            s = s + last_stride
          }
        }
        if r + 1 < rows {
          let mut k = outer - 1
          while k >= 0 {
            let old = coords[k]
            let wrapped = old + 1 >= out_shape[k]
            let next = if wrapped { 0 } else { old + 1 }
            if padded[k] {
              let lo = left[k]
              let hi = lo + in_shape[k]
              let was_in = old >= lo && old < hi
              let is_in = next >= lo && next < hi
              if was_in {
                src_base = src_base - (old - lo) * in_strides[k]
              }
              if is_in {
                src_base = src_base + (next - lo) * in_strides[k]
              }
              if was_in && !is_in {
                bad = bad + 1
              } else if !was_in && is_in {
                bad = bad - 1
              }
            } else {
              src_base = src_base + (next - old) * in_strides[k]
            }
            coords[k] = next
            if !wrapped {
              break
            }
            k = k - 1
          }
        }
      }
    }
    @tensor.acc_grad(t, gt)
  })
}
