///|
/// Selects rows of the leading axis by index list (`x[indices]` in NumPy).
///
/// `gather` cannot express this: it replaces one coordinate *per output position*,
/// so taking rows with it needs an index tensor as wide as the data itself,
/// filled with the row number repeated across every column. That is the same
/// lookup written once per element, and for a mini-batch of images it is a lot of
/// index tensor to build in order to move a few hundred rows. This function takes
/// the row list directly and copies whole rows.
///
/// The result keeps the trailing shape, so `[N, C, H, W]` with `M` indices gives
/// `[M, C, H, W]`: a mini-batch. Repeated indices are legal and the backward pass
/// scatter-adds, so a row drawn twice receives twice the gradient -- the property
/// a shuffling training loop relies on, since without it the copies would each
/// get half.
pub fn take_rows(
  t : @tensor.Tensor,
  indices : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("take_rows needs at least one axis")
  }
  let rows = t.shape[0]
  let out_shape : Array[Int32] = [indices.length()]
  for k in 1..<rank {
    out_shape.push(t.shape[k])
  }
  let row_size = if rows == 0 { 0 } else { t.numel() / rows }
  let tail_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let n = indices.length() * row_size
  let data = Array::make(n, 0.0)
  // Same reasoning as `gather`: resolve the offsets once and let the backward
  // pass reuse them, so the two directions cannot disagree about what was read.
  let offsets = Array::make(n, 0)
  for r in 0..<indices.length() {
    let row = indices[r]
    if row < 0 || row >= rows {
      raise @core.IndexOutOfBounds(
        "take_rows index \{row} outside [0, \{rows})",
      )
    }
    for j in 0..<row_size {
      let mut src = row * in_strides[0]
      let mut rest = j
      for k in 1..<rank {
        let stride = tail_strides[k]
        let coord = rest / stride
        rest = rest % stride
        src = src + coord * in_strides[k]
      }
      offsets[r * row_size + j] = src
      data[r * row_size + j] = t.data[src]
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
