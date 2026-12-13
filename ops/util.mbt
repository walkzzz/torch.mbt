///|
pub fn numel_of(shape : Array[Int32]) -> Int32 {
  let mut n = 1
  for d in shape {
    n = n * d
  }
  n
}

///|
/// Map every flat index of `out_shape` to the flat index of a (possibly
/// broadcast) operand with shape `target`.
pub fn broadcast_index_map(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Array[Int32] {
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
