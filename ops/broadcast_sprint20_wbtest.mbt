///|
/// S20: the two index primitives every elementwise operator stands on.
///
/// `broadcast_index_map` decides which element of the shorter operand a given
/// output element reads; `coords_of` walks the other way. Both are pure index
/// arithmetic, so a mistake does not raise -- it silently reads a neighbouring
/// element, which is the class of bug that survives a smoke test. These
/// assertions pin the map for each broadcast species (trailing, leading,
/// scalar) and check that `coords_of` inverts the contiguous offset.

///|
/// `broadcast_index_map` 与 `numel_of` 0.1.316 起会拒越限形状（与 `@core.numel` 同一判据）。
/// 这两条用例只喂合法形状，所以这里把错误折成空数组——真出了错，断言里的期望值会对不上，
/// 报错信息仍然指得出是哪一行，而不会把整个测试进程打死。
fn bmap(out_shape : Array[Int32], target : Array[Int32]) -> Array[Int32] {
  broadcast_index_map(out_shape, target) catch {
    _ => []
  }
}

///|
fn n_of(shape : Array[Int32]) -> Int32 {
  numel_of(shape) catch {
    _ => 0
  }
}

///|
test "broadcast_index_map repeats a shorter operand along the leading axes" {
  // Trailing match: [2,3] <- [3] repeats the row.
  assert_eq(bmap([2, 3], [3]), [0, 1, 2, 0, 1, 2])
  // A size-1 axis keeps the same coordinate everywhere on that axis.
  assert_eq(bmap([2, 3], [1, 3]), [0, 1, 2, 0, 1, 2])
  assert_eq(bmap([2, 3], [2, 1]), [0, 0, 0, 1, 1, 1])
  // A scalar operand reads element 0 for every output element.
  assert_eq(bmap([2, 3], []), [0, 0, 0, 0, 0, 0])
  // Mixed: the middle axis is broadcast, the last one is kept.
  assert_eq(bmap([2, 2, 2], [2, 1, 2]), [0, 1, 0, 1, 2, 3, 2, 3])
}

///|
test "coords_of inverts the contiguous offset of every element" {
  let shapes : Array[Array[Int32]] = [[2, 3], [2, 2, 2], [5], [2, 1, 4]]
  for shape in shapes {
    let strides = @core.contiguous_strides(shape)
    let n = n_of(shape)
    let mut flat = 0
    while flat < n {
      let coords = coords_of(flat, shape, strides)
      assert_eq(coords.length(), shape.length())
      let mut rebuilt = 0
      let mut d = 0
      while d < shape.length() {
        assert_true(coords[d] >= 0 && coords[d] < shape[d])
        rebuilt = rebuilt + coords[d] * strides[d]
        d = d + 1
      }
      assert_eq(rebuilt, flat)
      flat = flat + 1
    }
  }
}

///|
fn dim_error(dim : Int32, rank : Int32) -> String {
  try {
    ignore(resolve_dim(dim, rank))
    ""
  } catch {
    e => e.to_str()
  }
}

///|
test "resolve_dim counts from the end and names an impossible index" {
  assert_eq(resolve_dim(0, 3), 0)
  assert_eq(resolve_dim(2, 3), 2)
  assert_eq(resolve_dim(-1, 3), 2)
  assert_eq(resolve_dim(-3, 3), 0)
  // The message keeps the value the caller wrote, not the normalised one.
  assert_eq(
    dim_error(3, 3),
    "InvalidArgument: dimension 3 out of range for rank 3",
  )
  assert_eq(
    dim_error(-4, 3),
    "InvalidArgument: dimension -4 out of range for rank 3",
  )
}

///|
test "binary operators refuse mismatched dtypes before touching data" {
  let f32 = @tensor.ones([2, 2])
  let i32 = @tensor.zeros([2, 2], dtype=@core.I32)
  let message = try {
    ignore(add(f32, i32))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "DTypeMismatch: operands have different dtypes: f32 vs i32",
  )
  // The same shape and dtype goes through, so the refusal above is about the
  // dtype and not about anything else in the call.
  assert_eq(add(f32, f32).data, [2.0, 2.0, 2.0, 2.0])
}

///|
test "binary operators refuse operands on different devices" {
  let cpu = @tensor.ones([2, 2])
  let other = @tensor.ones([2, 2], device=@core.CUDA(0))
  let message = try {
    ignore(add(cpu, other))
    ""
  } catch {
    e => e.to_str()
  }
  // Same dtype, different device: the device check is what fires, and the
  // message names both sides so the caller can see which operand to move.
  assert_eq(
    message, "InvalidArgument: operands live on different devices: cpu vs cuda:0",
  )
}
