///|
/// S307: `nonzero` now walks the flat scan as a coordinate odometer in both
/// passes (count, then place) instead of recomputing
/// `flat / logical[k] % shape[k] * in_strides[k]` for every axis of every
/// element. This file pins the public entry point against a copy of the
/// pre-0.1.462 division route kept here as the independent reference, and adds
/// direct row-major coordinate expectations so the odometer is not only checked
/// against its own predecessor.

///|
/// The pre-0.1.462 route: two ascending flat scans, each recomputing
/// `flat / logical[k] % shape[k]` per axis.
fn s307_old_nonzero(
  t : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("nonzero needs at least one axis")
  }
  let logical = @core.contiguous_strides(t.shape)
  let in_strides = t.strides
  let n = t.numel()
  let mut count = 0
  for flat in 0..<n {
    let mut src = 0
    for k in 0..<rank {
      src = src + flat / logical[k] % t.shape[k] * in_strides[k]
    }
    if t.data[src] != 0.0 {
      count = count + 1
    }
  }
  let out_shape : Array[Int32] = [count, rank]
  let data = Array::make(count * rank, 0.0)
  let mut row = 0
  for flat in 0..<n {
    let mut src = 0
    for k in 0..<rank {
      src = src + flat / logical[k] % t.shape[k] * in_strides[k]
    }
    if t.data[src] != 0.0 {
      for k in 0..<rank {
        data[row * rank + k] = (flat / logical[k] % t.shape[k]).to_double()
      }
      row = row + 1
    }
  }
  @tensor.Tensor::from_owned(data, out_shape, dtype=@core.I32, device=t.device)
}

///|
/// Element-wise equality that treats two `NaN`s as the same value: the pattern
/// below deliberately includes `NaN` (counted as non-zero) and `-0.0` (zero),
/// and `NaN == NaN` is false in IEEE arithmetic.
fn s307_same_bits(xs : Array[Double], ys : Array[Double]) -> Bool {
  if xs.length() != ys.length() {
    return false
  }
  for i in 0..<xs.length() {
    let x = xs[i]
    let y = ys[i]
    if x != y && !(x != x && y != y) {
      return false
    }
  }
  true
}

///|
/// Deterministic pattern: every fifth entry is `0.0`, the next is `-0.0`, the
/// next is `NaN`, and the rest alternate non-zero values. Corners are forced
/// non-zero and the last entry is zeroed on odd `n` so both full wraps and a
/// trailing zero get exercised.
fn s307_tensor(shape : Array[Int32]) -> @tensor.Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    let m = (i * 7 + 3) % 5
    data[i] = if m == 0 {
      0.0
    } else if m == 1 {
      -0.0
    } else if m == 2 {
      0.0 / 0.0
    } else if m == 3 {
      (i % 7).to_double() - 2.5
    } else {
      (i % 3).to_double() + 0.5
    }
  }
  if n > 0 {
    data[0] = 1.0
    data[n - 1] = 0.0
  }
  @tensor.Tensor::from_owned(data, shape, dtype=@core.F32, device=@core.CPU)
}

///|
fn s307_compare(t : @tensor.Tensor) -> Unit raise {
  let a = nonzero(t)
  let b = s307_old_nonzero(t)
  assert_eq(a.shape, b.shape)
  assert_true(a.dtype == @core.I32)
  assert_true(s307_same_bits(a.data, b.data))
}

///|
test "nonzero odometer matches the division route across ranks and edge shapes" {
  let shapes : Array[Array[Int32]] = [
    [1],
    [6],
    [4, 4],
    [3, 5, 2],
    [2, 3, 4, 5],
    [2, 2, 2, 2, 2],
    [1, 4, 1, 3],
    [4, 1, 1],
    [2, 0, 3],
    [0],
    [3, 0],
    [0, 2, 0],
    [1],
    [2, 1],
  ]
  for shape in shapes {
    s307_compare(s307_tensor(shape))
  }
  // All-zero and all-non-zero masks: count = 0 takes the empty second pass,
  // count = n fills every row.
  s307_compare(
    @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2, 3]),
  )
  s307_compare(
    @tensor.Tensor::from_data([1.0, -2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]),
  )
  // A padded view materializes to contiguous strides; the strided read and
  // the odometer still have to agree on the logical order.
  let base = @tensor.Tensor::from_data(
    [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0],
    [3, 3],
  )
  s307_compare(permute(base, [1, 0]))
  s307_compare(narrow(base, 0, 1, 2))
  s307_compare(
    expand(@tensor.Tensor::from_data([1.0, 0.0, 3.0], [1, 3]), [2, 3]),
  )
}

///|
test "nonzero odometer reports row-major logical coordinates directly" {
  // [2, 3, 4]: nonzeros at flat 0, 7 and 23 -> (0,0,0), (0,1,3), (1,2,3).
  let data = Array::make(24, 0.0)
  data[0] = 1.0
  data[7] = -2.5
  data[23] = 0.0 / 0.0
  let t = @tensor.Tensor::from_owned(
    data,
    [2, 3, 4],
    dtype=@core.F32,
    device=@core.CPU,
  )
  let out = nonzero(t)
  assert_eq(out.shape, [3, 3])
  assert_eq(out.data, [0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 1.0, 2.0, 3.0])
  // Empty mask: shape is [0, rank], not [0]; the second pass runs zero times.
  for shape in [[0], [2, 0, 3], [0, 4]] {
    let empty = @tensor.Tensor::from_data([], shape)
    let none = nonzero(empty)
    assert_eq(none.shape, [0, shape.length()])
    assert_eq(none.numel(), 0)
  }
  // Scalar is still refused, not answered with an empty table.
  let msg = try {
    ignore(nonzero(@tensor.Tensor::from_data([1.0], [])))
    ""
  } catch {
    @core.InvalidArgument(e) => e
    _ => "unexpected"
  }
  assert_eq(msg, "nonzero needs at least one axis")
}
