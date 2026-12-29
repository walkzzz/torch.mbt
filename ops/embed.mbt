///|
/// Row gather: `out[i * D + d] = weight[indices[i] * D + d]`.
///
/// `padding_idx` names a row that is a placeholder rather than a word: lookups of
/// it still copy the row (usually zeros), but the backward pass contributes
/// nothing to it, so a pad position cannot pull its row away from whatever the
/// caller installed. PyTorch's `nn.Embedding(padding_idx=...)` promises the same
/// and this is the one place that promise can be kept -- the scatter-add owns
/// every write into the weight gradient.
///
/// The output shape is `indices.shape ++ [D]`, so a rank-2 index tensor maps to
/// a rank-3 result — the layout `nn.Embedding` expects. Gradients scatter-add
/// back into `weight`, so repeated indices accumulate, which is the rule both
/// PyTorch and the earlier `nn.Embedding` implementation follow.
pub fn embedding_gather(
  weight : @tensor.Tensor,
  indices : @tensor.Tensor,
  padding_idx~ : Int32 = -1,
) -> @tensor.Tensor raise @core.TorchError {
  if weight.rank() != 2 {
    raise @core.InvalidArgument(
      "embedding weight must be rank 2 [num_embeddings, dim], got rank \{weight.rank()}",
    )
  }
  let rows = weight.shape[0]
  // -1 is "no padding row", the same sentinel `ignore_index` uses for losses. Any
  // other negative, or a row past the table, is a caller mistake that would
  // otherwise compare against indices no lookup can ever produce -- a silent
  // no-op guard that looks installed.
  if padding_idx < -1 || padding_idx >= rows {
    raise @core.IndexOutOfBounds(
      "embedding padding_idx \{padding_idx} outside [-1, \{rows}); -1 means no padding row",
    )
  }
  let dim = weight.shape[1]
  let out_shape : Array[Int32] = []
  for d in indices.shape {
    out_shape.push(d)
  }
  out_shape.push(dim)
  let n = indices.numel()
  let data = Array::make(n * dim, 0.0)
  let idx = Array::make(n, 0)
  for i in 0..<n {
    let raw = indices.data[i]
    // Same contract as `gather`: an index tensor holds integers. `to_int` alone
    // truncates 3.5 to 3 and maps NaN to 0, which reads a real row on an id that
    // names no row at all.
    if raw != raw.floor() {
      raise @core.InvalidArgument("embedding index \{raw} is not an integer")
    }
    // Range is judged in the `Double` domain, before the cast, for the reason
    // spelled out in `ops/gather.mbt`: `to_int` saturates rather than trapping,
    // so a test written after it would be testing the saturator and would quote
    // a number the caller never wrote. `inf` is caught here too.
    if raw < 0.0 || raw >= rows.to_double() {
      raise @core.IndexOutOfBounds(
        "embedding index \{raw} outside [0, \{rows})",
      )
    }
    let row = raw.to_int()
    idx[i] = row
    for d in 0..<dim {
      data[i * dim + d] = weight.data[row * dim + d]
    }
  }
  @tensor.tracked_output(
    data,
    out_shape,
    weight.dtype,
    weight.device,
    [weight],
    fn(g) {
      let gw = Array::make(weight.numel(), 0.0)
      for i in 0..<n {
        if idx[i] == padding_idx {
          continue
        }
        for d in 0..<dim {
          gw[idx[i] * dim + d] = gw[idx[i] * dim + d] + g[i * dim + d]
        }
      }
      @tensor.acc_grad(weight, gw)
    },
  )
}
