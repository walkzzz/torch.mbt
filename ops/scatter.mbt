///|
/// Adds `src` into `t` at the positions named by `index`, along the last axis
/// (`torch.Tensor.scatter_add_`, last-axis form).
///
/// `t` and `src` share their shape, `index` has one entry per element of `src`
/// (row-major), and every entry must land inside the last axis of `t`. Several
/// sources may name the same target, in which case their contributions add up —
/// that is the whole point of the "add" variant.
///
/// Gradients: the output is `t + scattered`, so the gradient of `t` is the
/// incoming gradient unchanged, and each `src` element receives the gradient at
/// the position it was written to.
pub fn scatter_add(
  t : @tensor.Tensor,
  index : Array[Int32],
  src : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("scatter_add needs at least one axis")
  }
  if t.shape != src.shape {
    raise @core.ShapeMismatch(
      "scatter_add needs matching shapes, got \{@core.shape_to_str(t.shape)} and \{@core.shape_to_str(src.shape)}",
    )
  }
  if t.dtype != src.dtype {
    raise @core.DTypeMismatch("scatter_add requires equal dtypes")
  }
  let n = t.numel()
  if index.length() != n {
    raise @core.ShapeMismatch(
      "scatter_add needs \{n} indices, got \{index.length()}",
    )
  }
  let last = t.shape[rank - 1]
  for i, idx in index {
    if idx < 0 || idx >= last {
      raise @core.IndexOutOfBounds(
        "scatter_add index \{idx} at \{i} outside [0, \{last})",
      )
    }
  }
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = t.data[i]
  }
  for i in 0..<n {
    let row = i / last
    data[row * last + index[i]] = data[row * last + index[i]] + src.data[i]
  }
  @tensor.tracked_output(data, t.shape, t.dtype, t.device, [t, src], fn(g) {
    @tensor.acc_grad(t, g)
    let gs = Array::make(n, 0.0)
    for i in 0..<n {
      let row = i / last
      gs[i] = g[row * last + index[i]]
    }
    @tensor.acc_grad(src, gs)
  })
}
