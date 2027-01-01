///|
/// S325 / 0.1.478 measured `Tensor::transpose(0, 1)` against a bare blocked-copy loop on
/// `[2048, 768]` (`cmd/ltbench`). The plan to drop the zero-fill in
/// `tensor/view.mbt::permute_data` with `Array::unsafe_make_uninit` was falsified — the
/// uninitialised arm ran 1.19–1.25x slower than `Array::make(n, 0.0)` + loop in the same
/// process, alternating arms — and `permute_data` itself is unchanged. What the
/// measurement did show is that the blocked path had only one tested shape (`[3, 2]`,
/// S305): the 16x16 tile loop with partial tiles was covered only by small matrices.
/// These tests pin the blocked rank-2 path at its tile edges:
///
/// 1. every element of the result equals a division-based reference, for shapes that
///    straddle the 16x16 tile edges and leave one-row / one-column remainders, plus the
///    general odometer shapes (rank 1, 3, 4, `d0 == d1`, empty);
/// 2. payloads (-0.0, subnormal, NaN) are moved bit for bit, not recomputed;
/// 3. the result owns its buffer;
/// 4. the backward transpose (the same `permute_data` called on the upstream gradient)
///    on a blocked shape with partial tiles lands on the reference as well.
///
/// The pre-0.1.460 division route: per-axis `flat / out_strides[d] % out_shape[d]`.
fn s325_ref_permute(
  data : Array[Double],
  shape : Array[Int32],
  d0 : Int32,
  d1 : Int32,
) -> Array[Double] {
  let rank = shape.length()
  let out_shape = shape.copy()
  out_shape[d0] = shape[d1]
  out_shape[d1] = shape[d0]
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = @core.contiguous_strides(shape)
  let n = data.length()
  let out = Array::make(n, 0.0)
  let mut flat = 0
  while flat < n {
    let mut src = 0
    let mut d = 0
    while d < rank {
      let dim = if d == d0 { d1 } else if d == d1 { d0 } else { d }
      let coord = flat / out_strides[d] % out_shape[d]
      src = src + coord * in_strides[dim]
      d = d + 1
    }
    out[flat] = data[src]
    flat = flat + 1
  }
  out
}

///|
/// Values that never contain `0.0` nor `-0.0`, so a zero in the result can only come from
/// an indexing slip (a slot read twice / skipped).
fn s325_vals(shape : Array[Int32], salt : Int32) -> Array[Double] {
  let mut n = 1
  for d in shape {
    n = n * d
  }
  Array::makei(n, i => (((i * salt + 7) % 29).to_double() - 13.5) * 0.25 + 0.0)
}

///|
fn s325_compare(
  label : String,
  shape : Array[Int32],
  d0 : Int32,
  d1 : Int32,
  salt : Int32,
) -> Unit raise {
  let data = s325_vals(shape, salt)
  let t = Tensor::from_data(data, shape, dtype=@core.F64)
  let got = t.transpose(d0, d1)
  // The reference indexes `out_shape[d]` directly, so resolve negative axes first (the
  // public entry point already did; this is the same `axis + rank` rule).
  let rank = shape.length()
  let a0 = if d0 < 0 { d0 + rank } else { d0 }
  let a1 = if d1 < 0 { d1 + rank } else { d1 }
  let want = s325_ref_permute(data, shape, a0, a1)
  if got.numel() != want.length() {
    fail(label + ": numel differs")
  }
  for i in 0..<want.length() {
    if got.data[i] != want[i] {
      fail(label + ": differs at \{i}: got \{got.data[i]} want \{want[i]}")
    }
  }
  // The input has no zero, so any zero in the result is a slot the loops did not write
  // from a source element.
  let mut zeros = 0
  for i in 0..<got.numel() {
    if got.data[i] == 0.0 {
      zeros = zeros + 1
    }
  }
  if zeros != 0 {
    fail(label + ": \{zeros} zero slots in the result")
  }
}

///|
/// 1: blocked rank-2 shapes across the 16x16 tile edges and the general odometer shapes,
/// forward values against the division reference.
test "s325 transpose blocked path matches reference across tile edges" {
  // rank-2 blocked path, tile edges and remainders
  let blocked : Array[(String, Array[Int32], Int32, Int32, Int32)] = [
    ("[16,16] (0,1)", [16, 16], 0, 1, 3),
    ("[17,13] (0,1)", [17, 13], 0, 1, 5),
    ("[13,17] (0,1)", [13, 17], 0, 1, 3),
    ("[33,17] (0,1)", [33, 17], 0, 1, 5),
    ("[17,33] (0,1)", [17, 33], 0, 1, 7),
    ("[32,33] (0,1)", [32, 33], 0, 1, 3),
    ("[65,3] (0,1)", [65, 3], 0, 1, 5),
    ("[3,65] (0,1)", [3, 65], 0, 1, 7),
    ("[1,5] (0,1)", [1, 5], 0, 1, 3),
    ("[5,1] (0,1)", [5, 1], 0, 1, 3),
    ("[17,13] (1,0)", [17, 13], 1, 0, 5),
    ("[33,17] (-1,-2)", [33, 17], -1, -2, 3),
  ]
  for entry in blocked {
    let (label, shape, d0, d1, salt) = entry
    s325_compare(label, shape, d0, d1, salt)
  }
  // general odometer path (rank 1, rank 3, rank 4, d0 == d1, empty)
  let general : Array[(String, Array[Int32], Int32, Int32, Int32)] = [
    ("[5] (0,0)", [5], 0, 0, 3),
    ("[4,5] (0,0)", [4, 5], 0, 0, 3),
    ("[2,3,4] (0,2)", [2, 3, 4], 0, 2, 5),
    ("[2,3,4] (1,2)", [2, 3, 4], 1, 2, 3),
    ("[2,1,3,2] (1,3)", [2, 1, 3, 2], 1, 3, 5),
    ("[2,0,3] (0,2)", [2, 0, 3], 0, 2, 3),
    ("[0,3] (1,0)", [0, 3], 1, 0, 3),
  ]
  for entry in general {
    let (label, shape, d0, d1, salt) = entry
    s325_compare(label, shape, d0, d1, salt)
  }
}

///|
/// 2: payloads are moved, not recomputed. `0.0` and `-0.0` compare equal with `==`, so
/// the judge here is the little-endian byte pattern of each element.
test "s325 transpose moves bit patterns untouched" {
  let neg_zero = -0.0
  let subnormal = 1.0e-310
  let nan = 0.0 / 0.0
  let data : Array[Double] = [
    neg_zero,
    1.5,
    subnormal,
    -2.25,
    nan,
    0.125,
    3.0,
    -1.0,
    -subnormal,
    7.75,
    -0.5,
    4.0,
  ]
  // [3, 4]: a single 16x16 tile with a partial row remainder (rows = 3, n = 12).
  let t = Tensor::from_data(data, [3, 4], dtype=@core.F64)
  let y = t.transpose(0, 1)
  assert_eq(y.shape, [4, 3])
  for r in 0..<3 {
    for c in 0..<4 {
      let src = data[r * 4 + c]
      let got = y.data[c * 3 + r]
      if src.is_nan() {
        // NaN payloads may be canonicalised by a JS engine; the carrier must stay NaN.
        assert_true(got.is_nan())
      } else {
        // Bit equality: `-0.0 == 0.0` would pass a plain `!=` check and hide a normalised
        // zero; `reinterpret_as_uint64` sees the sign bit.
        assert_eq(got.reinterpret_as_uint64(), src.reinterpret_as_uint64())
      }
    }
  }
  // -0.0 stays -0.0 (sign bit set), not 0.0.
  assert_eq(y.data[0].reinterpret_as_uint64(), neg_zero.reinterpret_as_uint64())
  assert_true(y.data[0] == 0.0)
}

///|
/// 3: the result owns its buffer — writing to the source afterwards must not be visible
/// through the transposed tensor, and vice versa.
test "s325 transpose returns an independent buffer" {
  let t = Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    dtype=@core.F64,
  )
  let y = t.transpose(0, 1)
  // y is [3, 2]: y[0, :] = [1, 4]
  assert_eq(y.data[0], 1.0)
  assert_eq(y.data[1], 4.0)
  t.data[0] = 99.0
  assert_eq(y.data[0], 1.0)
  y.data[1] = -7.0
  assert_eq(t.data[3], 4.0)
}

///|
/// 4: backward of a blocked rank-2 transpose with partial tiles: the gradient tensor is
/// produced by the same `permute_data(g, out_shape, a0, a1)` on the upstream gradient,
/// so it must land on the reference on all 17 * 13 slots too.
test "s325 transpose backward matches reference on a partial-tile shape" {
  let rows = 17
  let cols = 13
  let data = s325_vals([rows, cols], 5)
  let leaf = Tensor::from_data(data, [rows, cols], requires_grad=true)
  let y = leaf.transpose(0, 1)
  let seed_vals = s325_vals([cols, rows], 7)
  let seed = Tensor::from_data(seed_vals, [cols, rows], dtype=@core.F64)
  y.backward_with(seed)
  match leaf.grad {
    None => fail("s325: gradient missing")
    Some(g) => {
      let want = s325_ref_permute(seed_vals, [cols, rows], 0, 1)
      assert_eq(g.length(), rows * cols)
      for i in 0..<(rows * cols) {
        if g[i] != want[i] {
          fail("s325 grad differs at \{i}: got \{g[i]} want \{want[i]}")
        }
      }
    }
  }
}
