///|
/// Product of all dimensions. Raises on negative dimensions.
pub fn numel(shape : Array[Int32]) -> Int32 raise TorchError {
  let mut n = 1
  for dim in shape {
    if dim < 0 {
      raise InvalidArgument("negative dimension in shape")
    }
    n = n * dim
  }
  n
}

///|
/// Row-major strides for a contiguous tensor.
pub fn contiguous_strides(shape : Array[Int32]) -> Array[Int32] {
  let rank = shape.length()
  let strides = Array::make(rank, 1)
  let mut acc = 1
  let mut i = rank - 1
  while i >= 0 {
    strides[i] = acc
    acc = acc * shape[i]
    i = i - 1
  }
  strides
}

///|
/// Numpy style broadcast of two shapes.
pub fn broadcast_shape(
  a : Array[Int32],
  b : Array[Int32],
) -> Array[Int32] raise TorchError {
  let rank = if a.length() > b.length() { a.length() } else { b.length() }
  let out = Array::make(rank, 1)
  let mut i = 1
  while i <= rank {
    let da = if i <= a.length() { a[a.length() - i] } else { 1 }
    let db = if i <= b.length() { b[b.length() - i] } else { 1 }
    if da != db && da != 1 && db != 1 {
      raise ShapeMismatch(
        "cannot broadcast shapes \{shape_to_str(a)} and \{shape_to_str(b)}",
      )
    }
    // `1` defers to the other side, and `0` *is* a side: `0` against `1` is
    // `0`, not `1`. Taking the larger number here read an empty dimension as a
    // one-wide one, which declared a non-empty output for an empty input and
    // left every index into the empty operand out of bounds.
    out[rank - i] = if da == 1 { db } else { da }
    i = i + 1
  }
  out
}

///|
pub fn shape_to_str(shape : Array[Int32]) -> String {
  let buf = StringBuilder()
  buf.write_string("[")
  for i, dim in shape {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(dim.to_string())
  }
  buf.write_string("]")
  buf.to_string()
}

///|
/// Decompose a flat index into per-dimension indices using row-major strides.
pub fn unravel_index(index : Int32, shape : Array[Int32]) -> Array[Int32] {
  let idx = Array::make(shape.length(), 0)
  let mut rest = index
  let mut i = 0
  while i < shape.length() {
    idx[i] = rest / numel_unchecked_from(shape, i + 1)
    rest = rest % numel_unchecked_from(shape, i + 1)
    i = i + 1
  }
  idx
}

///|
fn numel_unchecked_from(shape : Array[Int32], start : Int32) -> Int32 {
  let mut n = 1
  let mut i = start
  while i < shape.length() {
    n = n * shape[i]
    i = i + 1
  }
  n
}

///|
/// Sum a flat gradient buffer down to `target` shape, undoing a broadcast.
pub fn reduce_grad_to_shape(
  grad : Array[Double],
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Array[Double] {
  if out_shape == target {
    return grad.copy()
  }
  let target_numel = numel_unchecked_from(target, 0)
  let acc = Array::make(target_numel, 0.0)
  let out_numel = numel_unchecked_from(out_shape, 0)
  let out_strides = contiguous_strides(out_shape)
  let target_strides = contiguous_strides(target)
  let offset = out_shape.length() - target.length()
  let mut flat = 0
  while flat < out_numel {
    let mut t_index = 0
    let mut d = 0
    while d < target.length() {
      let out_dim = d + offset
      let coord = if out_strides[out_dim] == 0 {
        0
      } else {
        flat / out_strides[out_dim] % out_shape[out_dim]
      }
      let c = if target[d] == 1 { 0 } else { coord }
      t_index = t_index + c * target_strides[d]
      d = d + 1
    }
    acc[t_index] = acc[t_index] + grad[flat]
    flat = flat + 1
  }
  acc
}
