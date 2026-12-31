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
  let in_strides = t.strides
  let n = indices.length() * row_size
  let data = Array::make(n, 0.0)
  // 0.1.457: the within-row offset depends only on the column `j` and repeats
  // for every picked row, so one odometer table over the trailing axes
  // (`strided_offsets` on `t.shape[1..]`, `row_size` entries — not `n`) replaces
  // the per-element `rest / stride` and `rest % stride` divisions of every tail
  // axis. Adding `row * in_strides[0]` is then the whole per-element address
  // computation. Same reasoning as `gather`: resolve the offsets once and let
  // the backward pass reuse them, so the two directions cannot disagree about
  // what was read.
  let tail : Array[Int32] = if row_size > 0 {
    let tail_shape = Array::make(rank - 1, 0)
    let tail_strides = Array::make(rank - 1, 0)
    for k in 1..<rank {
      tail_shape[k - 1] = t.shape[k]
      tail_strides[k - 1] = in_strides[k]
    }
    strided_offsets(tail_shape, tail_strides)
  } else {
    []
  }
  let offsets = Array::make(n, 0)
  for r in 0..<indices.length() {
    let row = indices[r]
    if row < 0 || row >= rows {
      raise @core.IndexOutOfBounds(
        "take_rows index \{row} outside [0, \{rows})",
      )
    }
    let base = r * row_size
    let row_base = row * in_strides[0]
    for j in 0..<row_size {
      let src = row_base + tail[j]
      offsets[base + j] = src
      data[base + j] = t.data[src]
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
