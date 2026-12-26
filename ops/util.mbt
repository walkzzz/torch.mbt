///|
/// 「这个形状一共多少元素」——**这一份现在只是入口，判据只有 `@core.numel` 一处**。
///
/// 0.1.316 之前是 `n = n * d` 的 Int32 累乘；0.1.320 之前这里和 `tensor/view.mbt` 各写一遍
/// 「0 轴短路 + Int64 逐步累乘 + 超 cap 抛」。三份代码写着同一件事，改上限口径就得改三处。
///
/// 0.1.321 收敛时撞见真正的差异：`@core.numel` 会拒**负轴**（`negative dimension in shape`），
/// 而这两份手写的 numel 不会——`numel_of([-1, 4])` 一路算到 -4 并原样返回，
/// 接着 `Array::make(-4)` 以 `PanicError` 打死进程。原来「三份判据」不是三个写法，
/// 是**三份不同的规矩**。
pub fn numel_of(shape : Array[Int32]) -> Int32 raise @core.TorchError {
  @core.numel(shape)
}

///|
/// Map every flat index of `out_shape` to the flat index of a (possibly
/// broadcast) operand with shape `target`.
pub fn broadcast_index_map(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let n = numel_of(out_shape)
  let map = Array::make(n, 0)
  let out_strides = @core.contiguous_strides(out_shape)
  let target_strides = @core.contiguous_strides(target)
  let offset = out_shape.length() - target.length()
  let mut flat = 0
  while flat < n {
    let mut ti = 0
    let mut d = 0
    while d < target.length() {
      let od = d + offset
      // Same reasoning as `@core.reduce_grad_to_shape`: `out_strides` is derived
      // from `out_shape` here, so a zero stride implies `numel(out_shape) == 0`, and
      // the `while flat < n` above then never enters. A widened axis is
      // `target[d] == 1`, handled on the next line.
      let coord = flat / out_strides[od] % out_shape[od]
      let c = if target[d] == 1 { 0 } else { coord }
      ti = ti + c * target_strides[d]
      d = d + 1
    }
    map[flat] = ti
    flat = flat + 1
  }
  map
}

///|
/// Coordinates of a flat index within `shape` (row-major).
pub fn coords_of(
  flat : Int32,
  shape : Array[Int32],
  strides : Array[Int32],
) -> Array[Int32] {
  let coords = Array::make(shape.length(), 0)
  let mut d = 0
  while d < shape.length() {
    coords[d] = flat / strides[d] % shape[d]
    d = d + 1
  }
  coords
}

///|
/// Resolve a possibly negative dimension index.
pub fn resolve_dim(dim : Int32, rank : Int32) -> Int32 raise @core.TorchError {
  let d = if dim < 0 { dim + rank } else { dim }
  if d < 0 || d >= rank {
    raise @core.InvalidArgument(
      "dimension \{dim} out of range for rank \{rank}",
    )
  }
  d
}

///|
/// Require matching dtype and device for a binary operator.
fn check_compatible(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> Unit raise @core.TorchError {
  if a.dtype != b.dtype {
    raise @core.DTypeMismatch(
      "operands have different dtypes: \{a.dtype.to_str()} vs \{b.dtype.to_str()}",
    )
  }
  if a.device != b.device {
    raise @core.InvalidArgument(
      "operands live on different devices: \{a.device.to_str()} vs \{b.device.to_str()}",
    )
  }
}
