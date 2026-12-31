///|
/// `ops.tril` / `ops.triu`: the band per element, the batch planes, the dtype of
/// the zero fill, the structural-zero backward, and the rank guard.

///|
/// Row-major `[3, 4]` = `[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]`.
fn band_source() -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    [3, 4],
  )
}

///|
test "tril keeps the band at, above and below the diagonal" {
  let x = band_source()
  let at_zero = tril(x).data
  assert_eq(at_zero, [
    1.0, 0.0, 0.0, 0.0, //
     5.0, 6.0, 0.0, 0.0, //
     9.0, 10.0, 11.0, 0.0, //
  ])
  let plus_one = tril(x, diagonal=1).data
  assert_eq(plus_one, [
    1.0, 2.0, 0.0, 0.0, //
     5.0, 6.0, 7.0, 0.0, //
     9.0, 10.0, 11.0, 12.0, //
  ])
  let minus_one = tril(x, diagonal=-1).data
  assert_eq(minus_one, [
    0.0, 0.0, 0.0, 0.0, //
     5.0, 0.0, 0.0, 0.0, //
     9.0, 10.0, 0.0, 0.0, //
  ])
}

///|
test "triu is the other half, and the halves add back only with a shifted diagonal" {
  let x = band_source()
  let at_zero = triu(x).data
  assert_eq(at_zero, [
    1.0, 2.0, 3.0, 4.0, //
     0.0, 6.0, 7.0, 8.0, //
     0.0, 0.0, 11.0, 12.0, //
  ])
  let plus_one = triu(x, diagonal=1).data
  assert_eq(plus_one, [
    0.0, 2.0, 3.0, 4.0, //
     0.0, 0.0, 7.0, 8.0, //
     0.0, 0.0, 0.0, 12.0, //
  ])
  let minus_one = triu(x, diagonal=-1).data
  assert_eq(minus_one, [
    1.0, 2.0, 3.0, 4.0, //
     5.0, 6.0, 7.0, 8.0, //
     0.0, 10.0, 11.0, 12.0, //
  ])
  // The identity that actually holds: `tril(x, 0) + triu(x, 1)` is `x`, every cell
  // kept by exactly one side.
  let low0 = tril(x)
  let high1 = triu(x, diagonal=1)
  for i in 0..<12 {
    assert_eq(low0.data[i] + high1.data[i], x.data[i])
  }
  // And the one that does not: at the *same* diagonal both keep the line
  // `j == i + d`, so the sum is `x` plus that line again. Asserted as numbers,
  // because "tril + triu = x" is the sentence a reader will otherwise assume.
  let low = tril(x, diagonal=1)
  let high = triu(x, diagonal=1)
  for i in 0..<12 {
    let on_line = i == 1 || i == 6 || i == 11
    let want = if on_line { x.data[i] * 2.0 } else { x.data[i] }
    assert_eq(low.data[i] + high.data[i], want)
  }
}

///|
test "each batch plane gets its own band" {
  // `[2, 3, 3]` with `1 .. 18`, so plane 0 is `1 .. 9` and plane 1 is `10 .. 18`.
  let data = Array::make(18, 0.0)
  for i in 0..<18 {
    data[i] = (i + 1).to_double()
  }
  let x = @tensor.Tensor::from_data(data, [2, 3, 3])
  let got = tril(x).data
  let want = [
    1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0, //
     10.0, 0.0, 0.0, 13.0, 14.0, 0.0, 16.0, 17.0, 18.0, //
  ]
  assert_eq(got, want)
  // The same two planes through two separate rank-2 calls: same numbers, so a
  // batch ordinal leaking into the band would be visible here.
  let p0 = tril(
    @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [
      3, 3,
    ]),
  )
  let p1 = tril(
    @tensor.Tensor::from_data(
      [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0],
      [3, 3],
    ),
  )
  assert_eq(want[0:9], p0.data)
  assert_eq(want[9:18], p1.data)
}

///|
test "a diagonal past the far corner keeps everything or nothing" {
  let x = band_source()
  assert_eq(tril(x, diagonal=10).data, x.data)
  assert_eq(tril(x, diagonal=-10).data, Array::make(12, 0.0))
  assert_eq(triu(x, diagonal=-10).data, x.data)
  assert_eq(triu(x, diagonal=10).data, Array::make(12, 0.0))
  // `i + diagonal` in `Int32` overflows here: `2147483647 + 2` wraps negative,
  // which would turn "keep everything" into "keep nothing" for the last rows.
  assert_eq(tril(x, diagonal=2147483647).data, x.data)
  assert_eq(triu(x, diagonal=-2147483648).data, x.data)
  assert_eq(tril(x, diagonal=-2147483648).data, Array::make(12, 0.0))
}

///|
test "the zero fill goes through the tensor dtype" {
  // A BOOL mask stays a mask: `false` outside the band, not a float 0 that would
  // have to be cast back before `select`/`masked_fill` could read it.
  let mask = @tensor.Tensor::from_data(
    [
      1.0, 1.0, 1.0, //
       1.0, 1.0, 1.0, //
       1.0, 1.0, 1.0, //
    ],
    [3, 3],
    dtype=@core.BOOL,
  )
  let low = tril(mask)
  assert_eq(low.dtype.to_str(), "bool")
  assert_eq(low.data, [
    1.0, 0.0, 0.0, //
     1.0, 1.0, 0.0, //
     1.0, 1.0, 1.0, //
  ])
  let ints = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.I32,
  )
  let kept = triu(ints, diagonal=1)
  assert_eq(kept.dtype.to_str(), "i32")
  assert_eq(kept.data, [0.0, 2.0, 0.0, 0.0])
  let wide = @tensor.Tensor::from_data(
    [1.5, 2.5, 3.5, 4.5],
    [2, 2],
    dtype=@core.F64,
  )
  assert_eq(tril(wide).dtype.to_str(), "f64")
  assert_eq(tril(wide).data, [1.5, 0.0, 3.5, 4.5])
}

///|
test "backward keeps the band and zeroes the structural zeros" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    [3, 3],
    requires_grad=true,
  )
  let y = tril(x, diagonal=1)
  sum(y).backward()
  let g = x.grad.unwrap()
  // `sum(tril(x, d=1))`: `1` where the band kept the element, `0` where the
  // forward pass wrote a structural zero — the incoming gradient there is real
  // (it is `1` per element of a `sum`), but it must not reach `x`.
  assert_eq(g, [
    1.0, 1.0, 0.0, //
     1.0, 1.0, 1.0, //
     1.0, 1.0, 1.0, //
  ])
  let z = @tensor.Tensor::from_data(
    [1.0, 2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 0.0, 9.0],
    [3, 3],
    requires_grad=true,
  )
  sum(triu(z, diagonal=-1)).backward()
  assert_eq(z.grad.unwrap(), [
    1.0, 1.0, 1.0, //
     1.0, 1.0, 1.0, //
     0.0, 1.0, 1.0, //
  ])
}

///|
test "tril_mask itself survives an empty last axis" {
  // 0.1.463: the old body computed the batch count as `numel / (rows * cols)`,
  // so a `[2, 0]` input divided by zero and panicked. The mask side is asserted
  // here as well as through `tril`, because `tril` reaching the fix does not prove
  // a caller who wanted only the mask gets it.
  let flat = tril_mask(@tensor.Tensor::from_data([], [2, 0]))
  assert_eq(flat.shape, [2, 0])
  assert_eq(flat.dtype.to_str(), "bool")
  let no_rows = tril_mask(@tensor.Tensor::from_data([], [0, 3]))
  assert_eq(no_rows.shape, [0, 3])
  // A non-empty mask is still the band: `c - r <= 0` on `[2, 3]`.
  let band = tril_mask(
    @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [2, 3]),
  )
  assert_eq(band.data, [1.0, 0.0, 0.0, 1.0, 1.0, 0.0])
}

///|
test "rank 0 and rank 1 are refused by name, and an empty last axis is fine" {
  let scalar = @tensor.Tensor::from_data([1.0], [])
  let row = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let got = []
  for t in [scalar, row] {
    got.push(
      try {
        ignore(tril(t))
        ""
      } catch {
        e => e.to_str()
      },
    )
    got.push(
      try {
        ignore(triu(t))
        ""
      } catch {
        e => e.to_str()
      },
    )
  }
  assert_eq(got, [
    "InvalidArgument: tril needs at least a rank-2 tensor, got rank 0", "InvalidArgument: triu needs at least a rank-2 tensor, got rank 0",
    "InvalidArgument: tril needs at least a rank-2 tensor, got rank 1", "InvalidArgument: triu needs at least a rank-2 tensor, got rank 1",
  ])
  // An empty last axis makes the plane size zero; the loop body never runs, so
  // the modulo is never evaluated with a zero divisor.
  let flat = @tensor.Tensor::from_data([], [2, 0])
  let out = tril(flat)
  assert_eq(out.shape, [2, 0])
  assert_eq(out.numel(), 0)
  let no_rows = triu(@tensor.Tensor::from_data([], [0, 3]))
  assert_eq(no_rows.shape, [0, 3])
}
