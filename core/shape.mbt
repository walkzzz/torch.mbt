///|
/// The largest element count a tensor can address, i.e. `Int32` max.
let numel_limit : Int64 = 2147483647L

///|
/// The limit above as a public query, for the creation helpers that compute a
/// length **before** building a shape.
///
/// `arange` is the reason this exists：它把长度算成一个 `Double`，再 `to_int()`
/// 塞进 `[count]`。`4.0e9` 回绕成负数后被 `if n < 0 { 0 }` 吞成 0，`numel([0])`
/// 完全合法——**`numel` 那道上限判据永远看不到这个数**，因为它拿到的是回绕后的
/// 形状。上限必须在长度还是 `Double` 的时候判一次。
pub fn numel_cap() -> Int64 {
  numel_limit
}

///|
/// Whether a number read from a document can become an `Int32` counter.
///
/// `Double::to_int` **saturates and truncates**: it does not raise, it cannot tell
/// `1e999` or `3e9` apart from a real count of `2147483647`, and it turns `1.9`
/// into `1` without a word. So a reader has to refuse three shapes, and the one
/// that looks harmless is the third:
///
/// - negative — refused, but that was the *whole* check three times over
/// - `+inf`, or any finite value above the limit — saturates to 2147483647
/// - fractional — truncates to the floor, so `"steps": 1.9` quietly becomes step 1
///
/// The third one is not hypothetical: `nn/embed.mbt`, `nn/gather.mbt` and
/// `nn/loss.mbt` all guard an index with `raw != raw.floor()` before indexing,
/// while the three counter readers below did not — measured 2026-12-26,
/// `"steps": 1.9` loaded as step 1 and `"seen": 2.7` as seen 2.
///
/// `optim`'s optimizer `steps` (0.1.330), `train`'s `step` / `epoch` (0.1.331)
/// and `ReduceLROnPlateau`'s four counters (0.1.332) each carried the
/// negative-only half of this; the bound moved here in 0.1.332 and the
/// integrality check in 0.1.333, so the fourth reader has one call to make
/// instead of three comments to remember.
pub fn count_fits_int32(value : Double) -> Bool {
  value >= 0.0 && value <= numel_limit.to_double() && value == value.floor()
}

///|
/// Product of all dimensions. Raises on negative dimensions, and on a product
/// that does not fit in `Int32`.
///
/// The second refusal is not about memory: `Tensor.data` is indexed by `Int32`,
/// so a shape above `2^31 - 1` elements has no valid index and no buffer can be
/// the right size. Letting the multiply wrap was worse than an error -- `[65536,
/// 65536]` is 2^32 and wrapped to `0`, so the caller got an empty buffer under a
/// shape claiming four billion elements, and `from_data`'s length check agreed
/// with it because both sides used the same wrapped number.
///
/// The accumulation is widened to `Int64` and stops growing once past the limit:
/// stopping early keeps the value exact for the refusal it triggers (the product
/// through the first offending axis) and stops the multiply from overflowing
/// `Int64` on an absurd rank. A `0` axis short-circuits to `0` regardless of the
/// other axes, so `[65536, 65536, 0]` stays a legal empty tensor.
pub fn numel(shape : Array[Int32]) -> Int32 raise TorchError {
  let mut n : Int64 = 1
  let mut empty = false
  for dim in shape {
    if dim < 0 {
      raise InvalidArgument("negative dimension in shape")
    }
    if dim == 0 {
      empty = true
    }
    if n <= numel_limit {
      n = n * dim.to_int64()
    }
  }
  if empty {
    return 0
  }
  if n > numel_limit {
    raise InvalidArgument(
      "shape \{shape_to_str(shape)} needs \{n} elements, above the \{numel_limit} limit",
    )
  }
  n.to_int()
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
  // Two small operands can still describe a result that cannot be built: 65536
  // rows against 65536 columns is 2^32 elements, and the wrapped count would
  // become the allocation size of the elementwise kernel. `numel` owns the
  // sentence (and the widening) for that refusal, so ask it.
  ignore(numel(out))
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
      // No `out_strides[out_dim] == 0` arm: `out_strides` is computed from
      // `out_shape` two lines up, so a zero stride means some trailing dimension is
      // zero, which makes `numel(out_shape) == 0` and keeps this loop from running at
      // all. The broadcast itself is handled by the `target[d] == 1` test below —
      // that is the widened axis, and it is the only one this function has to zero.
      let coord = flat / out_strides[out_dim] % out_shape[out_dim]
      let c = if target[d] == 1 { 0 } else { coord }
      t_index = t_index + c * target_strides[d]
      d = d + 1
    }
    acc[t_index] = acc[t_index] + grad[flat]
    flat = flat + 1
  }
  acc
}
