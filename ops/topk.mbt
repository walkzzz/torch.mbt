///|
/// Result of `ops.topk`: the selected values plus their positions along the
/// reduced axis.
pub struct TopKResult {
  values : @tensor.Tensor
  indices : Array[Int32]
}

///|
/// `k` largest (or smallest) entries of every line along the last axis.
///
/// Lines are the contiguous groups of `shape[rank - 1]` elements; every other
/// axis is treated as an independent row. Ties keep the lower index first, so
/// the order is deterministic. Only the last axis is supported for now, which
/// is what decoding and beam-search style callers need.
///
/// The returned values keep the autograd history: their gradient flows back to
/// exactly the selected input positions (a position picked twice accumulates
/// twice). The indices are plain integers and are not differentiable.
pub fn topk(
  t : @tensor.Tensor,
  k : Int32,
  largest~ : Bool = true,
) -> TopKResult raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("topk needs at least one axis")
  }
  let last = t.shape[rank - 1]
  if k < 1 || k > last {
    raise @core.InvalidArgument("topk k=\{k} out of range for size \{last}")
  }
  let outer = if last == 0 { 0 } else { t.numel() / last }
  let out_shape = t.shape.copy()
  out_shape[rank - 1] = k
  let n = outer * k
  let values = Array::make(n, 0.0)
  let indices = Array::make(n, 0)
  let in_strides = t.strides
  let last_stride = in_strides[rank - 1]
  let xdata = t.data
  // Scratch buffers for one line at a time.
  let line = Array::make(last, 0.0)
  let order = Array::make(last, 0)
  for o in 0..<outer {
    // Base offset of this line: decompose `o` over the leading axes.
    let mut base = 0
    let mut rest = o
    let mut d = rank - 1
    while d > 0 {
      d = d - 1
      let size = t.shape[d]
      let coord = if size == 0 { 0 } else { rest % size }
      rest = rest / (if size == 0 { 1 } else { size })
      base = base + coord * in_strides[d]
    }
    for j in 0..<last {
      line[j] = xdata[base + j * last_stride]
      order[j] = j
    }
    // Insertion sort: stable, and the line is short in every realistic call.
    for i in 1..<last {
      let v = line[i]
      let idx = order[i]
      let mut p = i
      while p > 0 {
        let keep = if largest { line[p - 1] > v } else { line[p - 1] < v }
        if keep || line[p - 1] == v {
          break
        }
        line[p] = line[p - 1]
        order[p] = order[p - 1]
        p = p - 1
      }
      line[p] = v
      order[p] = idx
    }
    for t_i in 0..<k {
      values[o * k + t_i] = line[t_i]
      indices[o * k + t_i] = order[t_i]
    }
  }
  let out = @tensor.tracked_output(values, out_shape, t.dtype, t.device, [t], fn(
    g,
  ) {
    let gt = Array::make(t.numel(), 0.0)
    for o in 0..<outer {
      let mut base = 0
      let mut rest = o
      let mut d = rank - 1
      while d > 0 {
        d = d - 1
        let size = t.shape[d]
        let coord = if size == 0 { 0 } else { rest % size }
        rest = rest / (if size == 0 { 1 } else { size })
        base = base + coord * in_strides[d]
      }
      for t_i in 0..<k {
        let target = base + indices[o * k + t_i] * last_stride
        gt[target] = gt[target] + g[o * k + t_i]
      }
    }
    @tensor.acc_grad(t, gt)
  })
  { values: out, indices, }
}
