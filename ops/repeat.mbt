///|
/// `repeat(t, repeats)` and `expand(t, shape)`.
///
/// G11 (`mtorch-缺口总清单-0.1.397.md`) listed both as missing, and both are how
/// a decoder grows a mask or a position table to the batch: `pad_mask.repeat(2, 1)`
/// had to be written as a hand-rolled index loop, and the hand-rolled loop is
/// where the gradient ends up on the wrong copy.
///
/// The two are the same broadcast table read two ways:
///
///   - `repeat` **tiles**: a source element is read `repeats[k]` times along each
///     axis, so every copy receives a share of the gradient;
///   - `expand` **stretches**: an axis of size 1 is widened; the gradient of the
///     whole widened axis sums back into that one element.
///
/// A `repeat` that used `expand`'s sum-reduce would drop `repeats[k] - 1` shares
/// per copy; that is why they are separate functions rather than one with a flag.

///|
pub fn repeat(
  t : @tensor.Tensor,
  repeats : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  for r in repeats {
    if r < 0 {
      raise @core.InvalidArgument("repeat count \{r} is negative")
    }
  }
  let out_rank = repeats.length()
  if out_rank < rank {
    raise @core.InvalidArgument(
      "repeat needs at least \{rank} counts, got \{out_rank}",
    )
  }
  // Aligned from the right, like PyTorch: a short count list would mean
  // "drop axes", which is `reshape`, not `repeat`.
  let shift = out_rank - rank
  let out_shape = Array::make(out_rank, 0)
  for k in 0..<out_rank {
    let src = if k < shift { 1 } else { t.shape[k - shift] }
    out_shape[k] = src * repeats[k]
  }
  let n = numel_of(out_shape)
  let data = Array::make(n, 0.0)
  // The source offset map is built once and reused by the backward pass: walking
  // the coordinates twice would be the chance for the two ends to disagree.
  let src = Array::make(n, 0)
  // S296 / 0.1.451: walk an odometer over the output coordinates instead of
  // dividing and taking a modulus per element and per axis (`flat /
  // out_strides[k] % out_shape[k]`, then `coord % size`). The source offset is
  // maintained incrementally: stepping a source axis advances it by that axis's
  // stride, and when its source coordinate wraps from `size - 1` back to `0` the
  // offset steps back by `(size - 1) * stride`. Every slot still reads the same
  // `t.data[s]`, and `src` holds the same offsets in the same ascending output
  // order, so the backward accumulation order is unchanged bit for bit.
  if n > 0 {
    let coords = Array::make(out_rank, 0)
    let src_coords = Array::make(out_rank, 0)
    let mut s = 0
    let mut flat = 0
    while flat < n {
      src[flat] = s
      data[flat] = t.data[s]
      flat = flat + 1
      if flat < n {
        let mut k = out_rank - 1
        let mut carried = true
        while k >= 0 && carried {
          let next = coords[k] + 1
          if k >= shift {
            let d = k - shift
            let size = t.shape[d]
            let stride = t.strides[d]
            let next_src = src_coords[k] + 1
            if next_src == size {
              src_coords[k] = 0
              s = s - (size - 1) * stride
            } else {
              src_coords[k] = next_src
              s = s + stride
            }
          }
          if next == out_shape[k] {
            coords[k] = 0
          } else {
            coords[k] = next
            carried = false
          }
          k = k - 1
        }
      }
    }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      let s = src[flat]
      // Accumulate, not assign: a tiled element is read once per copy and every
      // copy's share has to land on it.
      gt[s] = gt[s] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
/// `expand(t, shape)`: widen size-1 axes (and prepend axes) without tiling.
///
/// Every target axis must either equal the source axis or be widened from 1;
/// anything else is refused, because expanding `[2]` to `[3]` would need a
/// sampling rule that no caller expects. The gradient of a widened axis sums
/// back into its single element.
pub fn expand(
  t : @tensor.Tensor,
  shape : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let out_rank = shape.length()
  if out_rank < rank {
    raise @core.InvalidArgument(
      "expand cannot drop axes: source has \{rank}, target has \{out_rank}",
    )
  }
  let shift = out_rank - rank
  for k in 0..<out_rank {
    let want = shape[k]
    let have = if k < shift { 1 } else { t.shape[k - shift] }
    if want < 0 {
      // -1 in PyTorch means "keep this axis". Accept it so a translated script
      // does not have to rewrite the shape list, and resolve it here.
      continue
    }
    if have != want && have != 1 {
      raise @core.InvalidArgument(
        "expand cannot widen axis \{k} from \{have} to \{want}: only size 1 can grow",
      )
    }
  }
  let out_shape = Array::make(out_rank, 0)
  for k in 0..<out_rank {
    let have = if k < shift { 1 } else { t.shape[k - shift] }
    out_shape[k] = if shape[k] < 0 { have } else { shape[k] }
  }
  let n = numel_of(out_shape)
  let map = Array::make(n, 0)
  let data = Array::make(n, 0.0)
  // 0.1.454: build the source map with an incremental odometer instead of
  // `broadcast_index_map`'s per-element/per-axis `flat / stride % dim` and
  // `coord % size` divisions (and its extra `out_shape` stride arrays). Every
  // output axis either mirrors its source axis (`have != 1`, step by
  // `t.strides[d]`) or was widened from size 1 (`have == 1` or prepended, adds
  // nothing), so the source offset is a pure carry walk. `map` contents, output
  // values and the ascending backward accumulation are identical to before.
  if n > 0 {
    let coords = Array::make(out_rank, 0)
    let mut s = 0
    let mut flat = 0
    while flat < n {
      map[flat] = s
      data[flat] = t.data[s]
      let mut k = out_rank - 1
      while k >= 0 {
        let dim = out_shape[k]
        let next = coords[k] + 1
        if next == dim {
          coords[k] = 0
          if k >= shift && t.shape[k - shift] != 1 {
            s -= (dim - 1) * t.strides[k - shift]
          }
          k = k - 1
        } else {
          coords[k] = next
          if k >= shift && t.shape[k - shift] != 1 {
            s += t.strides[k - shift]
          }
          break
        }
      }
      flat = flat + 1
    }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[map[flat]] = gt[map[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}
