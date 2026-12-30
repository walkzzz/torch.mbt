///|
/// Result of `ops.sort`: values plus the positions they came from.
pub struct SortResult {
  values : @tensor.Tensor
  indices : Array[Int32]
}

///|
/// Stable sort along `dim`, ties keeping the lower index -- `values` is
/// differentiable, `indices` is not.
///
/// Eager and graph do not cost the same, and the shapes of the two calls differ
/// (N-G10, 0.1.429). In eager one call walks the data once and hands back both
/// halves in a `SortResult`. In a traced graph there is no tuple to return, so
/// the same request is built as two nodes -- `values` and `indices` -- and asking
/// for both sorts twice. A graph that only needs the values should therefore not
/// call `sort` and throw the indices away, and a caller comparing eager against
/// graph should compare one node at a time rather than assuming the pair is one
/// node wide.
///
/// The audit (`mtorch-缺口总清单-0.1.397.md`, G11) listed two separate gaps that
/// this one function closes: there was no `sort` at all, and `topk` had no `dim`,
/// so "take the top-k of each column" had to be written as a transpose + topk +
/// transpose, which is both slower and a place to get the axis wrong. `sort`
/// takes `dim` (negative allowed) and `topk` stays last-axis only, documented.
///
/// `NaN` sorts as the largest value: first when `descending` is true, last when
/// it is false, and several `NaN`s keep their relative order. That is the same
/// verdict `topk` / `max` / `argmax` give; a sort written with bare comparisons
/// would instead let `NaN` answer "false" to everything and drift into a
/// position nobody can predict (`topk.mbt` records that measurement).
pub fn sort(
  t : @tensor.Tensor,
  dim~ : Int32 = -1,
  descending~ : Bool = false,
) -> SortResult raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("sort needs at least one axis")
  }
  let axis = resolve_dim(dim, rank)
  let size = t.shape[axis]
  let strides = t.strides
  let axis_stride = strides[axis]
  // `outer` counts the combinations of the axes before `axis`, `inner` the ones
  // after: every (outer, inner) pair is one line, and the lines are independent.
  let mut outer = 1
  for d in 0..<axis {
    outer = outer * t.shape[d]
  }
  let mut inner = 1
  for d in (axis + 1)..<rank {
    inner = inner * t.shape[d]
  }
  // Two offsets, not one: `base_o` walks the *input* strides (where the values
  // are read from) and `out_o` walks the output's own strides. Measured
  // 2026-12-29: every tensor this library can currently build is contiguous --
  // `Tensor::transpose` re-lays the buffer instead of returning a view -- so the
  // two offsets are equal today and the split is defensive. It is kept because
  // merging them is a silent mis-order the moment a stride-view op lands, and
  // the targeted mutation for it cannot be killed while the state is
  // unconstructible (see the S248 evidence file).
  let out_strides = @core.contiguous_strides(t.shape)
  let out_axis_stride = out_strides[axis]
  let data = Array::make(t.numel(), 0.0)
  let indices = Array::make(t.numel(), 0)
  let line = Array::make(size, 0.0)
  let order = Array::make(size, 0)
  let mut o = 0
  while o < outer {
    // Base offset of this line: decompose `o` over the leading axes.
    let mut base_o = 0
    let mut out_o = 0
    let mut rest = o
    let mut d = axis
    while d > 0 {
      d = d - 1
      let s = t.shape[d]
      let coord = if s == 0 { 0 } else { rest % s }
      rest = rest / (if s == 0 { 1 } else { s })
      base_o = base_o + coord * strides[d]
      out_o = out_o + coord * out_strides[d]
    }
    let mut i = 0
    while i < inner {
      let base = base_o + i
      let out = out_o + i
      for j in 0..<size {
        line[j] = t.data[base + j * axis_stride]
        order[j] = j
      }
      // Insertion sort, same shape as `topk.mbt`'s: stable by construction, and
      // every realistic call sorts a short line.
      for k in 1..<size {
        let v = line[k]
        let idx = order[k]
        let mut p = k
        while p > 0 {
          let prev = line[p - 1]
          let both_nan = v != v && prev != prev
          let keep = if both_nan {
            true
          } else if descending {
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
      for j in 0..<size {
        data[out + j * out_axis_stride] = line[j]
        indices[out + j * out_axis_stride] = order[j]
      }
      i = i + 1
    }
    o = o + 1
  }
  let values = @tensor.tracked_output(
    data,
    t.shape.copy(),
    t.dtype,
    t.device,
    [t],
    fn(g) {
      // Scatter by the *recorded* positions, not by re-sorting: re-sorting in
      // backward would sort a buffer that the caller may have changed since the
      // forward pass, and the two ends would disagree silently.
      let gt = Array::make(t.numel(), 0.0)
      let mut o2 = 0
      while o2 < outer {
        let mut base_o2 = 0
        let mut out_o2 = 0
        let mut rest2 = o2
        let mut d2 = axis
        while d2 > 0 {
          d2 = d2 - 1
          let s2 = t.shape[d2]
          let coord2 = if s2 == 0 { 0 } else { rest2 % s2 }
          rest2 = rest2 / (if s2 == 0 { 1 } else { s2 })
          base_o2 = base_o2 + coord2 * strides[d2]
          out_o2 = out_o2 + coord2 * out_strides[d2]
        }
        let mut i2 = 0
        while i2 < inner {
          let base2 = base_o2 + i2
          let out2 = out_o2 + i2
          for j2 in 0..<size {
            let slot = out2 + j2 * out_axis_stride
            let target = base2 + indices[slot] * axis_stride
            gt[target] = gt[target] + g[slot]
          }
          i2 = i2 + 1
        }
        o2 = o2 + 1
      }
      @tensor.acc_grad(t, gt)
    },
  )
  { values, indices, }
}

///|
/// `argsort(t, dim=..., descending=...)`: just the positions `sort` recorded.
///
/// Returned as `I32` rather than as floats carrying integers: an index tensor is
/// used to index, and every indexing entry point in this package wants whatever
/// `class_index`-style range checks it can get.
pub fn argsort(
  t : @tensor.Tensor,
  dim~ : Int32 = -1,
  descending~ : Bool = false,
) -> @tensor.Tensor raise @core.TorchError {
  let sorted = sort(t, dim~, descending~)
  let data = Array::make(sorted.indices.length(), 0.0)
  for i in 0..<data.length() {
    data[i] = sorted.indices[i].to_double()
  }
  @tensor.Tensor::from_owned(
    data,
    t.shape.copy(),
    dtype=@core.I32,
    device=t.device,
  )
}
