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
  let out_strides = @core.contiguous_strides(out_shape)
  let src_strides = @core.contiguous_strides(t.shape)
  let indices = Array::make(n, 0)
  for flat in 0..<n {
    let mut src_flat = 0
    for d in 0..<rank {
      let coord = flat / out_strides[d] % out_shape[d]
      src_flat = src_flat + coord * src_strides[d]
    }
    indices[flat] = sorted.indices[src_flat]
  }
  { values, indices, }
}
