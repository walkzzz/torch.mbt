///|
/// Result of `ops.topk`: the selected values plus their positions along the
/// reduced axis.
pub struct TopKResult {
  values : @tensor.Tensor
  indices : Array[Int32]
}

///|
/// `k` largest (or smallest) entries of every line along `dim`.
///
/// Built on `sort` + `narrow` rather than on a second copy of the line index
/// arithmetic: `sort` already owns the stable order, the `NaN` verdict and the
/// "gradient lands on the recorded position" rule, and an earlier version of this
/// function had a parallel implementation of all three. The audit
/// (`mtorch-缺口总清单-0.1.397.md`, G11) also recorded that `topk` had no `dim`,
/// so "top-k of each column" had to be spelled transpose + topk + transpose --
/// which is both slower and a place to pick the wrong axis.
///
/// `NaN` counts as the **largest** value: first when `largest` is true and last
/// when it is false, with several `NaN`s keeping their index order among
/// themselves. Ties keep the lower index first. Both follow from `sort`.
///
/// The returned values keep the autograd history: their gradient flows back to
/// exactly the selected input positions. The indices are plain integers and are
/// not differentiable.
pub fn topk(
  t : @tensor.Tensor,
  k : Int32,
  dim~ : Int32 = -1,
  largest~ : Bool = true,
) -> TopKResult raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("topk needs at least one axis")
  }
  let axis = resolve_dim(dim, rank)
  let size = t.shape[axis]
  if k < 1 || k > size {
    raise @core.InvalidArgument("topk k=\{k} out of range for size \{size}")
  }
  let sorted = sort(t, dim=axis, descending=largest)
  let values = narrow(sorted.values, axis, 0, k)
  // The indices come out contiguous: `sort` writes them in the output's own
  // stride order, and the window is a prefix along `axis`.
  let out_shape = t.shape.copy()
  out_shape[axis] = k
  let n = numel_of(out_shape)
  let src_strides = @core.contiguous_strides(t.shape)
  let indices = Array::make(n, 0)
  // 0.1.460: the output window `[..., 0..k, ...]` is a prefix along `axis`, so
  // its element at output coordinate `c` reads input coordinate `c` with
  // `out_shape[axis] = k`. Walking the output as a coordinate odometer adds
  // `src_strides[d]` on each inner step and rolls back
  // `(dim - 1) * src_strides[d]` on wrap -- replacing the per-element
  // `flat / out_strides[d] % out_shape[d]` loop that ran per axis.
  if n > 0 {
    let coords = Array::make(rank, 0)
    let mut src_flat = 0
    let mut flat = 0
    while flat < n {
      indices[flat] = sorted.indices[src_flat]
      flat = flat + 1
      if flat < n {
        let mut d = rank - 1
        while d >= 0 {
          let dim = out_shape[d]
          let next = coords[d] + 1
          if next == dim {
            coords[d] = 0
            src_flat = src_flat - (dim - 1) * src_strides[d]
            d = d - 1
          } else {
            coords[d] = next
            src_flat = src_flat + src_strides[d]
            break
          }
        }
      }
    }
  }
  { values, indices, }
}
