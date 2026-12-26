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
/// `NaN` counts as the **largest** value: it comes first when `largest` is true
/// and last when it is false, and several `NaN`s keep their index order among
/// themselves. That is the same verdict `max` / `argmax` give (both of which
/// propagate it), and it is why a comparison alone is not enough: `NaN > v` and
/// `NaN < v` are both false and `NaN == v` is false too, so a sort written with
/// bare comparisons pushes it into the middle and keeps shifting it as later
/// values pass by. Measured 2026-12-26 on the previous version: `[1, NaN, 2]`
/// and `[NaN, 1, 2]` both came back as indices `[2, 1, 0]` — values
/// `[2, NaN, 1]`, which is neither sorted nor index order, while
/// `docs/limits.md` said "按索引顺序退化".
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
    // `NaN` is spelled out at every comparison because it answers "false" to
    // all of them: without these three branches it is neither greater nor
    // equal, so it drifts left past every finite value and then gets pushed
    // back right by the next one — a position nobody can predict or use.
    for i in 1..<last {
      let v = line[i]
      let idx = order[i]
      let mut p = i
      while p > 0 {
        let prev = line[p - 1]
        let both_nan = v != v && prev != prev
        let keep = if both_nan {
          // Equal in the only sense that matters here: keep the lower index.
          true
        } else if largest {
          if v != v {
            false
          } else if prev != prev {
            true
          } else {
            prev > v
          }
        } else if v != v {
          true
        } else if prev != prev {
          false
        } else {
          prev < v
        }
        if keep || prev == v {
          break
        }
        line[p] = prev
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
