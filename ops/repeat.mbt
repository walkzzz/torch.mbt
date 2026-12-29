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
  let out_strides = @core.contiguous_strides(out_shape)
  let data = Array::make(n, 0.0)
  // The source offset map is built once and reused by the backward pass: walking
  // the coordinates twice would be the chance for the two ends to disagree.
  let src = Array::make(n, 0)
  for flat in 0..<n {
    let mut s = 0
    for k in 0..<out_rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if k >= shift {
        let d = k - shift
        let size = t.shape[d]
        // `% size` is the tiling: a size-0 axis never reaches here because
        // `numel(out_shape)` is then 0 and the loop does not enter.
        s = s + coord % size * t.strides[d]
      }
    }
    src[flat] = s
    data[flat] = t.data[s]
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
  let map = broadcast_index_map(out_shape, t.shape)
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    data[flat] = t.data[map[flat]]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[map[flat]] = gt[map[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}
