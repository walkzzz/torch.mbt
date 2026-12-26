///|
/// 「这个形状一共多少元素」——库里的第三份实现，判据必须与 `@core.numel` 逐字一致。
///
/// 0.1.316 之前这里是 `n = n * d` 的 Int32 累乘：`[65536, 65536]` 的乘积是 2^32，
/// 回绕成 0，`Array::make(0)` 拿到的是一块空缓冲，而调用方按形状展开坐标时照样越界。
/// 现在按 Int64 累乘、超过 `@core.numel_cap()` 当场抛——错在哪一行就在哪一行报，
/// 不必等 `tracked_output` 在下游替它拒。
pub fn numel_of(shape : Array[Int32]) -> Int32 raise @core.TorchError {
  let cap = @core.numel_cap()
  // 有 0 轴的形状一共 0 个元素，不管别的轴写多大——这一条必须先判，
  // 否则 `[2^30, 2, 0]` 会在中间步就超限，把一个「空张量」判成越界。
  if shape.any(fn(d) { d == 0 }) {
    return 0
  }
  let mut n : Int64 = 1L
  for d in shape {
    n = n * d.to_int64()
    if n > cap {
      // 手拼维度列表：`\{shape}` 会把 Array 自己的方括号再套一层，变成 `[[65536, 65536]]`。
      let dims = shape.map(fn(x) { "\{x}" }).join(", ")
      raise @core.InvalidArgument(
        "shape [\{dims}] needs \{n} elements, above the \{cap} limit",
      )
    }
  }
  n.to_int()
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
      let coord = if out_strides[od] == 0 {
        0
      } else {
        flat / out_strides[od] % out_shape[od]
      }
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
