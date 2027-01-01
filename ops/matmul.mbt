///|
/// Transposes the `[rows, cols]` block at `src_off` of `src` into the block at
/// `dst_off` of `dst`, which keeps the same `cols x rows` layout.
///
/// The offset form exists so a batched `matmul` can transpose one batch's slice
/// in place inside a single buffer: slicing an `Array` would copy, and the copy
/// is exactly the allocation the batch path is trying to avoid.
///
/// The walk is blocked (16 x 16 doubles = 2 KiB a side, 32 lines of 64 bytes) so
/// both sides stay in cache for the whole tile. Measured 2026-12-30 on native
/// release, one 768 x 768 buffer: the row-at-a-time walk below costs 3.62 ms
/// because every store lands `rows * 8` bytes away and evicts the line it just
/// filled; this blocked walk costs 1.77 ms (2.0x), and 4/8/16/32/64-wide blocks
/// measure 1.98 / 1.80 / 1.77 / 2.30 / 2.76 ms, so 16 is the plateau and not a
/// tuned constant. Both walks produce the same bytes: a transpose moves elements,
/// it does not combine them.
fn transpose2d_into(
  src : Array[Double],
  src_off : Int32,
  rows : Int32,
  cols : Int32,
  dst : Array[Double],
  dst_off : Int32,
) -> Unit {
  let block : Int32 = 16
  let mut r0 = 0
  while r0 < rows {
    let r_end = if r0 + block < rows { r0 + block } else { rows }
    let mut c0 = 0
    while c0 < cols {
      let c_end = if c0 + block < cols { c0 + block } else { cols }
      let mut r = r0
      while r < r_end {
        let base = src_off + r * cols
        let mut c = c0
        // Bounds: `r < r_end <= rows` and `c < c_end <= cols` keep the read inside
        // the `rows x cols` block; the write index is the same pair swapped, which
        // is inside the `cols x rows` destination block by construction.
        while c < c_end {
          dst.unsafe_set(dst_off + c * rows + r, src.unsafe_get(base + c))
          c = c + 1
        }
        r = r + 1
      }
      c0 = c_end
    }
    r0 = r_end
  }
}

///|
/// Transposes a row-major `[rows, cols]` buffer into `[cols, rows]`.
fn transpose2d(
  src : Array[Double],
  rows : Int32,
  cols : Int32,
) -> Array[Double] {
  let out = Array::make(rows * cols, 0.0)
  transpose2d_into(src, 0, rows, cols, out, 0)
  out
}

///|
/// Dot product of row `a_base` of `ad` with row `b_base` of the transposed
/// operand `btd`; the accumulator is split four ways to expose instruction
/// level parallelism. Used for the block edges.
fn dot_transposed(
  ad : Array[Double],
  a_base : Int32,
  btd : Array[Double],
  b_base : Int32,
  k : Int32,
) -> Double {
  let mut acc0 = 0.0
  let mut acc1 = 0.0
  let mut acc2 = 0.0
  let mut acc3 = 0.0
  let mut p = 0
  while p + 4 <= k {
    acc0 = acc0 + ad[a_base + p] * btd[b_base + p]
    acc1 = acc1 + ad[a_base + p + 1] * btd[b_base + p + 1]
    acc2 = acc2 + ad[a_base + p + 2] * btd[b_base + p + 2]
    acc3 = acc3 + ad[a_base + p + 3] * btd[b_base + p + 3]
    p = p + 4
  }
  while p < k {
    acc0 = acc0 + ad[a_base + p] * btd[b_base + p]
    p = p + 1
  }
  acc0 + acc1 + (acc2 + acc3)
}

///|
/// `out = ad @ btdᵀ` where `ad : [m, kk]` and `btd : [n, kk]` are row-major
/// with row strides `kk` and `ld` (`ld >= kk`).
///
/// The inner kernel works on a 4x4 tile of the output: sixteen accumulators
/// live in registers while each step of the contraction loads four values from
/// `ad` and four from `btd`, giving sixteen multiply-adds per eight loads.
/// Tiles are walked in row-major order so both operands stay in cache across a
/// tile row. The explicit stride lets the backward pass reuse the kernel on
/// operands whose row length differs from the contraction length.
fn matmul_kernel_into(
  ad : Array[Double],
  a_off : Int32,
  m : Int32,
  k : Int32,
  btd : Array[Double],
  b_off : Int32,
  ld : Int32,
  n : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let mut i = 0
  while i + 4 <= m {
    let a0 = a_off + i * k
    let a1 = a0 + k
    let a2 = a1 + k
    let a3 = a2 + k
    let o0 = o_off + i * n
    let o1 = o0 + n
    let o2 = o1 + n
    let o3 = o2 + n
    let mut j = 0
    while j + 4 <= n {
      let b0 = b_off + j * ld
      let b1 = b0 + ld
      let b2 = b1 + ld
      let b3 = b2 + ld
      let mut c00 = 0.0
      let mut c01 = 0.0
      let mut c02 = 0.0
      let mut c03 = 0.0
      let mut c10 = 0.0
      let mut c11 = 0.0
      let mut c12 = 0.0
      let mut c13 = 0.0
      let mut c20 = 0.0
      let mut c21 = 0.0
      let mut c22 = 0.0
      let mut c23 = 0.0
      let mut c30 = 0.0
      let mut c31 = 0.0
      let mut c32 = 0.0
      let mut c33 = 0.0
      let mut p = 0
      // The eight loads and sixteen stores below are unchecked (`unsafe_get` /
      // `unsafe_set`). Their indices are bounded by the two loop guards above:
      // `i + 4 <= m` fixes the four rows inside `[0, m)`, `j + 4 <= n` fixes the
      // four columns inside `[0, n)`, and `p < k` stays inside one contraction
      // row of `ad` and one row of `btd` (`ld >= k`). A checked load per access
      // was measured at 3.6-4.7 GFLOP/s on native release; removing the eight
      // per-step bounds checks lifts the same 4x4 tile to 5.2-6.9 GFLOP/s.
      while p < k {
        let v0 = ad.unsafe_get(a0 + p)
        let v1 = ad.unsafe_get(a1 + p)
        let v2 = ad.unsafe_get(a2 + p)
        let v3 = ad.unsafe_get(a3 + p)
        let w0 = btd.unsafe_get(b0 + p)
        let w1 = btd.unsafe_get(b1 + p)
        let w2 = btd.unsafe_get(b2 + p)
        let w3 = btd.unsafe_get(b3 + p)
        c00 = c00 + v0 * w0
        c01 = c01 + v0 * w1
        c02 = c02 + v0 * w2
        c03 = c03 + v0 * w3
        c10 = c10 + v1 * w0
        c11 = c11 + v1 * w1
        c12 = c12 + v1 * w2
        c13 = c13 + v1 * w3
        c20 = c20 + v2 * w0
        c21 = c21 + v2 * w1
        c22 = c22 + v2 * w2
        c23 = c23 + v2 * w3
        c30 = c30 + v3 * w0
        c31 = c31 + v3 * w1
        c32 = c32 + v3 * w2
        c33 = c33 + v3 * w3
        p = p + 1
      }
      out.unsafe_set(o0 + j, c00)
      out.unsafe_set(o0 + j + 1, c01)
      out.unsafe_set(o0 + j + 2, c02)
      out.unsafe_set(o0 + j + 3, c03)
      out.unsafe_set(o1 + j, c10)
      out.unsafe_set(o1 + j + 1, c11)
      out.unsafe_set(o1 + j + 2, c12)
      out.unsafe_set(o1 + j + 3, c13)
      out.unsafe_set(o2 + j, c20)
      out.unsafe_set(o2 + j + 1, c21)
      out.unsafe_set(o2 + j + 2, c22)
      out.unsafe_set(o2 + j + 3, c23)
      out.unsafe_set(o3 + j, c30)
      out.unsafe_set(o3 + j + 1, c31)
      out.unsafe_set(o3 + j + 2, c32)
      out.unsafe_set(o3 + j + 3, c33)
      j = j + 4
    }
    // Column remainder of this four-row band.
    while j < n {
      let b_base = j * ld
      out[o0 + j] = dot_transposed(ad, a0, btd, b_base, k)
      out[o1 + j] = dot_transposed(ad, a1, btd, b_base, k)
      out[o2 + j] = dot_transposed(ad, a2, btd, b_base, k)
      out[o3 + j] = dot_transposed(ad, a3, btd, b_base, k)
      j = j + 1
    }
    i = i + 4
  }
  // Row remainder.
  while i < m {
    let a_base = a_off + i * k
    let o_base = o_off + i * n
    let mut j = 0
    while j < n {
      out[o_base + j] = dot_transposed(ad, a_base, btd, b_off + j * ld, k)
      j = j + 1
    }
    i = i + 1
  }
}

///|
/// `out = x @ b` for a single row: `x` is one row of length `kk`, `b` is the
/// `[kk, n]` block at `b_off` of `bd` with row stride `n`, `out` is one row of
/// length `n`.
///
/// Why this exists next to `matmul_kernel_into` (decode shapes, `m = 1`): the
/// tiled kernel needs the right operand **transposed** so that both operands are
/// walked along contiguous rows, and that transpose copies `k * n` doubles (a
/// 768x768 weight is 4.7 MB) on every call. With one row on the left there is no
/// reuse to amortise the copy over: the contraction can read `b` row by row
/// straight from its own layout and keep the whole output row in cache. Measured
/// on native release, `[1,768] @ [768,768]` went 6.57 ms -> 0.30 ms.
fn matvec_into(
  bd : Array[Double],
  b_off : Int32,
  kk : Int32,
  n : Int32,
  x : Array[Double],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let mut j = 0
  while j < n {
    out.unsafe_set(o_off + j, 0.0)
    j = j + 1
  }
  let mut p = 0
  // Eight rows of `b` per step. Each added term stays in `p` order (the expression
  // is still a left-to-right chain into `out[j]`), so the result is bit-identical to
  // the one-row-at-a-time loop; what changes is how many loads are in flight. One
  // row at a time reached 11.7 GB/s on this machine, eight rows 24.1 GB/s against a
  // measured stream ceiling of 24.7 GB/s.
  //
  // Loads and the output read-modify-write are unchecked here for the same reason
  // as the 4x4 tile in `matmul_kernel_into`: `p + 8 <= kk` keeps all eight `p`
  // steps and all eight `b` rows inside their buffers, and `j < n` keeps every
  // index inside one output row (`o_off .. o_off + n`) and inside each `b` row
  // index inside one output row (`o_off .. o_off + n`) and inside each `b` row
  // (`b_base .. b_base + n`). The remainder loop uses the same bounds.
  while p + 8 <= kk {
    let v0 = x.unsafe_get(x_off + p)
    let v1 = x.unsafe_get(x_off + p + 1)
    let v2 = x.unsafe_get(x_off + p + 2)
    let v3 = x.unsafe_get(x_off + p + 3)
    let v4 = x.unsafe_get(x_off + p + 4)
    let v5 = x.unsafe_get(x_off + p + 5)
    let v6 = x.unsafe_get(x_off + p + 6)
    let v7 = x.unsafe_get(x_off + p + 7)
    let b0 = b_off + p * n
    let b1 = b0 + n
    let b2 = b1 + n
    let b3 = b2 + n
    let b4 = b3 + n
    let b5 = b4 + n
    let b6 = b5 + n
    let b7 = b6 + n
    let mut j = 0
    while j < n {
      out.unsafe_set(
        o_off + j,
        out.unsafe_get(o_off + j) +
        v0 * bd.unsafe_get(b0 + j) +
        v1 * bd.unsafe_get(b1 + j) +
        v2 * bd.unsafe_get(b2 + j) +
        v3 * bd.unsafe_get(b3 + j) +
        v4 * bd.unsafe_get(b4 + j) +
        v5 * bd.unsafe_get(b5 + j) +
        v6 * bd.unsafe_get(b6 + j) +
        v7 * bd.unsafe_get(b7 + j),
      )
      j = j + 1
    }
    p = p + 8
  }
  while p < kk {
    let v = x.unsafe_get(x_off + p)
    let base = b_off + p * n
    let mut j = 0
    while j < n {
      out.unsafe_set(
        o_off + j,
        out.unsafe_get(o_off + j) + v * bd.unsafe_get(base + j),
      )
      j = j + 1
    }
    p = p + 1
  }
}

///|
/// Two rows at a time: `out[row0] = b @ x[row0]`, `out[row1] = b @ x[row1]`, with the
/// weight block `b` (`[kk, n]`, row stride `n`) walked **once** for both rows.
///
/// Why this exists: `matvec_into` runs one input row per pass, so `m` rows read the
/// whole weight `m` times, and its inner step is 8 weight loads for 8 FMAs plus one
/// read-modify-write of the output — close to the load port's limit. Pairing two rows
/// turns the same 8 weight loads into 16 FMAs (the two input scalars are in registers),
/// so the ratio goes from 9 loads : 8 FMAs to 10 loads : 16 FMAs.
///
/// Bit-identity is what makes this usable as a routing change: each output keeps its
/// own `p`-ascending chain (`out + v0*b0 + v1*b1 + ... + v7*b7` per block, blocks in
/// `p` order), exactly the expression `matvec_into` evaluates. The two rows share
/// loads, never accumulators.
fn matvec_pair_into(
  bd : Array[Double],
  b_off : Int32,
  kk : Int32,
  n : Int32,
  x : Array[Double],
  x_off : Int32,
  x_row_stride : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let o0 = o_off
  let o1 = o_off + n
  let mut j = 0
  while j < n {
    out.unsafe_set(o0 + j, 0.0)
    out.unsafe_set(o1 + j, 0.0)
    j = j + 1
  }
  let x1 = x_off + x_row_stride
  let mut p = 0
  // Bounds: `p + 8 <= kk` keeps the eight weight rows inside `bd`; `j < n` keeps
  // every column inside both output rows and inside each weight row.
  while p + 8 <= kk {
    let v0 = x.unsafe_get(x_off + p)
    let v1 = x.unsafe_get(x_off + p + 1)
    let v2 = x.unsafe_get(x_off + p + 2)
    let v3 = x.unsafe_get(x_off + p + 3)
    let v4 = x.unsafe_get(x_off + p + 4)
    let v5 = x.unsafe_get(x_off + p + 5)
    let v6 = x.unsafe_get(x_off + p + 6)
    let v7 = x.unsafe_get(x_off + p + 7)
    let u0 = x.unsafe_get(x1 + p)
    let u1 = x.unsafe_get(x1 + p + 1)
    let u2 = x.unsafe_get(x1 + p + 2)
    let u3 = x.unsafe_get(x1 + p + 3)
    let u4 = x.unsafe_get(x1 + p + 4)
    let u5 = x.unsafe_get(x1 + p + 5)
    let u6 = x.unsafe_get(x1 + p + 6)
    let u7 = x.unsafe_get(x1 + p + 7)
    let b0 = b_off + p * n
    let b1 = b0 + n
    let b2 = b1 + n
    let b3 = b2 + n
    let b4 = b3 + n
    let b5 = b4 + n
    let b6 = b5 + n
    let b7 = b6 + n
    let mut j = 0
    while j < n {
      let w0 = bd.unsafe_get(b0 + j)
      let w1 = bd.unsafe_get(b1 + j)
      let w2 = bd.unsafe_get(b2 + j)
      let w3 = bd.unsafe_get(b3 + j)
      let w4 = bd.unsafe_get(b4 + j)
      let w5 = bd.unsafe_get(b5 + j)
      let w6 = bd.unsafe_get(b6 + j)
      let w7 = bd.unsafe_get(b7 + j)
      out.unsafe_set(
        o0 + j,
        out.unsafe_get(o0 + j) +
        v0 * w0 +
        v1 * w1 +
        v2 * w2 +
        v3 * w3 +
        v4 * w4 +
        v5 * w5 +
        v6 * w6 +
        v7 * w7,
      )
      out.unsafe_set(
        o1 + j,
        out.unsafe_get(o1 + j) +
        u0 * w0 +
        u1 * w1 +
        u2 * w2 +
        u3 * w3 +
        u4 * w4 +
        u5 * w5 +
        u6 * w6 +
        u7 * w7,
      )
      j = j + 1
    }
    p = p + 8
  }
  while p < kk {
    let base = b_off + p * n
    let v = x.unsafe_get(x_off + p)
    let u = x.unsafe_get(x1 + p)
    let mut j = 0
    while j < n {
      let w = bd.unsafe_get(base + j)
      out.unsafe_set(o0 + j, out.unsafe_get(o0 + j) + v * w)
      out.unsafe_set(o1 + j, out.unsafe_get(o1 + j) + u * w)
      j = j + 1
    }
    p = p + 1
  }
}

///|
/// `out = b @ x` for a single column: `b` is the `[rows, cols]` block at `b_off`/// with row stride `cols`, `x` has length `cols`, `out` has length `rows`.
///
/// This is `dA` of a one-row `matmul` (`dA = G @ Bᵀ` with `G` one row) and it
/// reads `b`'s rows as they are, i.e. no transpose and no `[cols, rows]` scratch.
fn row_dots_into(
  bd : Array[Double],
  b_off : Int32,
  rows : Int32,
  cols : Int32,
  x : Array[Double],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let mut r = 0
  while r < rows {
    out[o_off + r] = dot_transposed(bd, b_off + r * cols, x, x_off, cols)
    r = r + 1
  }
}

///|
/// Allocating form of `matmul_kernel_into` for the single-matrix path.
fn matmul_kernel(
  ad : Array[Double],
  m : Int32,
  k : Int32,
  btd : Array[Double],
  ld : Int32,
  n : Int32,
) -> Array[Double] {
  let out = Array::make(m * n, 0.0)
  matmul_kernel_into(ad, 0, m, k, btd, 0, ld, n, out, 0)
  out
}

///|
/// Matrix multiplication `[.., M, K] x [.., K, N] -> [.., M, N]`.
///
/// The contraction is always the last two axes. Everything to their left is a
/// batch: it must agree between the operands, except that a rank-2 right
/// operand is one matrix reused by every batch (the `x @ W` shape that
/// `nn.Linear` and every attention projection actually need).
///
/// Why the batch axis matters (缺口清单 `moonmind-开发进展与上游缺口-0.1.405.md`
/// 第 ② 条): with only rank-2 `matmul`, a caller that wants the same operation on
/// a batch of matrices has to loop in its own language, one tensor allocation per
/// slice; measured, equal-length batch 4 only reached 1.30x over the ragged loop.
/// The batching here keeps one output buffer and one reused transpose scratch.
pub fn matmul(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  check_compatible(a, b)
  let ar = a.rank()
  let br = b.rank()
  if ar < 2 || br < 2 {
    raise @core.InvalidArgument(
      "matmul needs at least rank 2, got \{ar} and \{br}",
    )
  }
  let m = a.shape[ar - 2]
  let k = a.shape[ar - 1]
  let k2 = b.shape[br - 2]
  let n = b.shape[br - 1]
  if k != k2 {
    raise @core.ShapeMismatch("matmul inner dimensions differ: \{k} vs \{k2}")
  }
  let ad = a.data
  let bd = b.data
  if ar == 2 && br == 2 && m == 1 {
    let data = Array::make(n, 0.0)
    matvec_into(bd, 0, k, n, ad, 0, data, 0)
    @tensor.tracked_output(data, [1, n], a.dtype, a.device, [a, b], fn(g) {
      // dA = G @ Bᵀ with `g` one row: row `p` of `b` dotted with `g`.
      let ga = Array::make(k, 0.0)
      row_dots_into(bd, 0, k, n, g, 0, ga, 0)
      // dB = Aᵀ @ G is an outer product when both sides are one row.
      let gb = Array::make(k * n, 0.0)
      let mut p = 0
      while p < k {
        let v = ad[p]
        let base = p * n
        let mut j = 0
        while j < n {
          gb[base + j] = v * g[j]
          j = j + 1
        }
        p = p + 1
      }
      @tensor.acc_grad(a, ga)
      @tensor.acc_grad(b, gb)
    })
  } else if ar == 2 && br == 2 {
    // Up to `matvec_max_rows` rows, run the one-row kernel once per row instead of
    // the tiled kernel. Measured on native release, `[m,768] @ [768,768]`: the
    // tiled path costs a fixed ~4.6 ms at `m = 2` (transpose 4.7 MB, then walk it
    // once) and only reaches 1.17x at `m = 64`; the row path costs `m` passes over
    // `b` but each pass runs at 22 GB/s instead of 1.9 GFLOP/s, i.e. 10.4x faster
    // at `m = 2`, 3.1x at `m = 8`, 1.4x at `m = 32`, break-even near `m = 128`.
    // The backward pass stays on the tiled kernel: `dB` there accumulates `m`
    // whole-matrix updates, so re-reading `b` per row is the wrong trade.
    let data = if m <= 64 {
      let d = Array::make(m * n, 0.0)
      // Two input rows share one pass over `b`: the weight block is read once for
      // both rows instead of twice (see `matvec_pair_into`). An odd row count keeps
      // one trailing single-row pass, and every output still keeps its own
      // `p`-ascending chain, so the numbers are bit-identical to the row-by-row route.
      let mut r = 0
      while r + 2 <= m {
        matvec_pair_into(bd, 0, k, n, ad, r * k, k, d, r * n)
        r = r + 2
      }
      if r < m {
        matvec_into(bd, 0, k, n, ad, r * k, d, r * n)
      }
      d
    } else {
      // Transpose `b` so both operands are walked along contiguous rows; the
      // tiled kernel then loads from two row-major buffers.
      let bt = transpose2d(bd, k, n)
      matmul_kernel(ad, m, k, bt, k, n)
    }
    @tensor.tracked_output(data, [m, n], a.dtype, a.device, [a, b], fn(g) {
      // dA = G @ Bᵀ : `b` is already row-major with rows of `n`, which is exactly
      // the right operand layout the kernel expects, so it is used untransposed.
      let ga = matmul_kernel(g, m, n, bd, n, k)
      // dB = Aᵀ @ G : transpose both sides, then run the same kernel.
      let at = transpose2d(ad, m, k)
      let gt = transpose2d(g, m, n)
      let gb = matmul_kernel(at, k, m, gt, m, n)
      @tensor.acc_grad(a, ga)
      @tensor.acc_grad(b, gb)
    })
  } else {
    let abatch = numel_of(a.shape[0:ar - 2].to_owned())
    let bbatch = if br == 2 {
      1
    } else {
      numel_of(b.shape[0:br - 2].to_owned())
    }
    if br > 2 && abatch != bbatch {
      raise @core.ShapeMismatch(
        "matmul batch dimensions differ: \{abatch} vs \{bbatch}",
      )
    }
    let mut out_shape = a.shape[0:ar - 2].to_owned()
    out_shape = out_shape + [m, n]
    let data = Array::make(abatch * m * n, 0.0)
    if m == 1 {
      // One row per batch on the left: same reason as the rank-2 fast path, the
      // transpose scratch would be filled and read exactly once.
      for bi in 0..<abatch {
        let b_off = if br == 2 { 0 } else { bi * k * n }
        matvec_into(bd, b_off, k, n, ad, bi * k, data, bi * n)
      }
    } else if m <= 64 {
      // Same trade as the rank-2 path, including the two-rows-per-pass kernel.
      for bi in 0..<abatch {
        let b_off = if br == 2 { 0 } else { bi * k * n }
        let a_off = bi * m * k
        let o_off = bi * m * n
        let mut r = 0
        while r + 2 <= m {
          matvec_pair_into(
            bd,
            b_off,
            k,
            n,
            ad,
            a_off + r * k,
            k,
            data,
            o_off + r * n,
          )
          r = r + 2
        }
        if r < m {
          matvec_into(bd, b_off, k, n, ad, a_off + r * k, data, o_off + r * n)
        }
      }
    } else {
      let bt = Array::make(k * n, 0.0)
      for bi in 0..<abatch {
        let b_off = if br == 2 { 0 } else { bi * k * n }
        transpose2d_into(bd, b_off, k, n, bt, 0)
        matmul_kernel_into(ad, bi * m * k, m, k, bt, 0, k, n, data, bi * m * n)
      }
    }
    @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
      let ga = Array::make(a.numel(), 0.0)
      let gb = Array::make(b.numel(), 0.0)
      let at = Array::make(m * k, 0.0)
      let gt = Array::make(n * m, 0.0)
      // One batch's `dB` lands here first: when `b` is rank-2 the batches all
      // contribute to the same numbers, so they must be **added** -- writing
      // straight into `gb` at offset 0 would leave only the last batch, and every
      // forward assertion would still pass.
      let gb_one = if br == 2 { Array::make(k * n, 0.0) } else { gb }
      for bi in 0..<abatch {
        let a_off = bi * m * k
        let b_off = if br == 2 { 0 } else { bi * k * n }
        let o_off = bi * m * n
        // dA_b = G_b @ B_bᵀ. `b` is already row-major with rows of `n`, which is
        // exactly the right operand layout the kernel wants when the contraction
        // is the `n` axis -- no transpose needed, same as the 2-D backward.
        matmul_kernel_into(g, o_off, m, n, bd, b_off, n, k, ga, a_off)
        // dB_b = A_bᵀ @ G_b ; a rank-2 `b` takes the sum over the batch, which is
        // what "one matrix reused everywhere" means for its gradient.
        transpose2d_into(ad, a_off, m, k, at, 0)
        transpose2d_into(g, o_off, m, n, gt, 0)
        matmul_kernel_into(at, 0, k, m, gt, 0, m, n, gb_one, b_off)
        if br == 2 {
          for i in 0..<(k * n) {
            gb[i] = gb[i] + gb_one[i]
          }
        }
      }
      @tensor.acc_grad(a, ga)
      @tensor.acc_grad(b, gb)
    })
  }
}

///|
/// Affine transform `x @ w + b`.
pub fn linear(
  x : @tensor.Tensor,
  weight : @tensor.Tensor,
  bias : @tensor.Tensor?,
) -> @tensor.Tensor raise @core.TorchError {
  let out = matmul(x, weight)
  match bias {
    Some(b) => add(out, b)
    None => out
  }
}

///|
/// One row of `w` dotted with `x`: `out[j] = Σ_p x[p] · w[j, p]`, with `w` in the
/// `[out, in]` layout (rows contiguous over `p`).
///
/// The accumulation order is `p` ascending in a single chain, which is exactly
/// what `matvec_into` does on the transposed buffer, so the result is bit-for-bit
/// the same as `matmul(x, w.t())` and not merely close.
fn linear_row_into(
  wd : Array[Double],
  w_off : Int32,
  k : Int32,
  n : Int32,
  xd : Array[Double],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let mut j = 0
  // Eight output rows per step: one load of `x[p]` is shared by eight rows of `w`,
  // and eight independent accumulators keep eight loads in flight. The scalar
  // (one output at a time) loop reached only about 30% of the bandwidth of
  // `matvec_into`'s eight-row block on the same 768x768 weight; each accumulator
  // here still adds `p = 0..k-1` in order, so the answer stays bit-for-bit the
  // same as `matmul(x, w.t())`.
  while j + 8 <= n {
    let w0 = w_off + j * k
    let w1 = w0 + k
    let w2 = w1 + k
    let w3 = w2 + k
    let w4 = w3 + k
    let w5 = w4 + k
    let w6 = w5 + k
    let w7 = w6 + k
    let mut a0 = 0.0
    let mut a1 = 0.0
    let mut a2 = 0.0
    let mut a3 = 0.0
    let mut a4 = 0.0
    let mut a5 = 0.0
    let mut a6 = 0.0
    let mut a7 = 0.0
    let mut p = 0
    // Bounds: `j + 8 <= n` keeps the eight rows inside `[0, n)` of `[n, k]`,
    // `p < k` keeps the column inside each row, and `x_off + p` inside the input row.
    while p < k {
      let xp = xd.unsafe_get(x_off + p)
      a0 = a0 + xp * wd.unsafe_get(w0 + p)
      a1 = a1 + xp * wd.unsafe_get(w1 + p)
      a2 = a2 + xp * wd.unsafe_get(w2 + p)
      a3 = a3 + xp * wd.unsafe_get(w3 + p)
      a4 = a4 + xp * wd.unsafe_get(w4 + p)
      a5 = a5 + xp * wd.unsafe_get(w5 + p)
      a6 = a6 + xp * wd.unsafe_get(w6 + p)
      a7 = a7 + xp * wd.unsafe_get(w7 + p)
      p = p + 1
    }
    out.unsafe_set(o_off + j, a0)
    out.unsafe_set(o_off + j + 1, a1)
    out.unsafe_set(o_off + j + 2, a2)
    out.unsafe_set(o_off + j + 3, a3)
    out.unsafe_set(o_off + j + 4, a4)
    out.unsafe_set(o_off + j + 5, a5)
    out.unsafe_set(o_off + j + 6, a6)
    out.unsafe_set(o_off + j + 7, a7)
    j = j + 8
  }
  while j < n {
    let base = w_off + j * k
    let mut acc = 0.0
    let mut p = 0
    while p < k {
      acc = acc + xd.unsafe_get(x_off + p) * wd.unsafe_get(base + p)
      p = p + 1
    }
    out.unsafe_set(o_off + j, acc)
    j = j + 1
  }
}

///|
/// 两行输入共用一遍权重：`out[r, j]` 与 `out[r+1, j]` 各自对八行输出沿 `p` 升序累加，
/// 所以每个输出元素的操作序列与 `linear_row_into` 完全相同——答案**逐位相同**，
/// 也与 `matmul(x, w.t())` 逐位相同（那条等价关系 `linear_row_into` 的注释钉了）。
///
/// 换到的是权重复用：八个输出行的 `w[j, p]`（64 字节）原本只喂 8 次乘加，这里喂 16 次，
/// 而两行输入只有 `2 * k` 个 double、常驻 L1。`matmul` 的 `m <= 64` 路上
/// `matvec_pair_into` 已经按同一个理由做过（0.1.471），这里补上 `linear_transposed`
/// 的那一半：它的 `rows <= 32` 分支此前是**逐行**调用 `linear_row_into`，
/// 每多一行就把整块 `[n, k]` 权重从头再扫一遍。
fn linear_row_pair_into(
  wd : Array[Double],
  w_off : Int32,
  k : Int32,
  n : Int32,
  xd : Array[Double],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let x1 = x_off + k
  let o1 = o_off + n
  let mut j = 0
  // Bounds: `j + 8 <= n` keeps the eight output rows inside `[0, n)` of `[n, k]`,
  // `p < k` keeps the column inside each weight row, `x1 + p` stays inside the second
  // input row, and `o1 + j + 7` stays inside the second output row.
  while j + 8 <= n {
    let w0 = w_off + j * k
    let w1 = w0 + k
    let w2 = w1 + k
    let w3 = w2 + k
    let w4 = w3 + k
    let w5 = w4 + k
    let w6 = w5 + k
    let w7 = w6 + k
    let mut b0 = 0.0
    let mut b1 = 0.0
    let mut b2 = 0.0
    let mut b3 = 0.0
    let mut b4 = 0.0
    let mut b5 = 0.0
    let mut b6 = 0.0
    let mut b7 = 0.0
    let mut c0 = 0.0
    let mut c1 = 0.0
    let mut c2 = 0.0
    let mut c3 = 0.0
    let mut c4 = 0.0
    let mut c5 = 0.0
    let mut c6 = 0.0
    let mut c7 = 0.0
    let mut p = 0
    while p < k {
      let va = xd.unsafe_get(x_off + p)
      let vb = xd.unsafe_get(x1 + p)
      b0 = b0 + va * wd.unsafe_get(w0 + p)
      b1 = b1 + va * wd.unsafe_get(w1 + p)
      b2 = b2 + va * wd.unsafe_get(w2 + p)
      b3 = b3 + va * wd.unsafe_get(w3 + p)
      b4 = b4 + va * wd.unsafe_get(w4 + p)
      b5 = b5 + va * wd.unsafe_get(w5 + p)
      b6 = b6 + va * wd.unsafe_get(w6 + p)
      b7 = b7 + va * wd.unsafe_get(w7 + p)
      c0 = c0 + vb * wd.unsafe_get(w0 + p)
      c1 = c1 + vb * wd.unsafe_get(w1 + p)
      c2 = c2 + vb * wd.unsafe_get(w2 + p)
      c3 = c3 + vb * wd.unsafe_get(w3 + p)
      c4 = c4 + vb * wd.unsafe_get(w4 + p)
      c5 = c5 + vb * wd.unsafe_get(w5 + p)
      c6 = c6 + vb * wd.unsafe_get(w6 + p)
      c7 = c7 + vb * wd.unsafe_get(w7 + p)
      p = p + 1
    }
    out.unsafe_set(o_off + j, b0)
    out.unsafe_set(o_off + j + 1, b1)
    out.unsafe_set(o_off + j + 2, b2)
    out.unsafe_set(o_off + j + 3, b3)
    out.unsafe_set(o_off + j + 4, b4)
    out.unsafe_set(o_off + j + 5, b5)
    out.unsafe_set(o_off + j + 6, b6)
    out.unsafe_set(o_off + j + 7, b7)
    out.unsafe_set(o1 + j, c0)
    out.unsafe_set(o1 + j + 1, c1)
    out.unsafe_set(o1 + j + 2, c2)
    out.unsafe_set(o1 + j + 3, c3)
    out.unsafe_set(o1 + j + 4, c4)
    out.unsafe_set(o1 + j + 5, c5)
    out.unsafe_set(o1 + j + 6, c6)
    out.unsafe_set(o1 + j + 7, c7)
    j = j + 8
  }
  while j < n {
    let base = w_off + j * k
    let mut s0 = 0.0
    let mut s1 = 0.0
    let mut p = 0
    while p < k {
      let wv = wd.unsafe_get(base + p)
      s0 = s0 + xd.unsafe_get(x_off + p) * wv
      s1 = s1 + xd.unsafe_get(x1 + p) * wv
      p = p + 1
    }
    out.unsafe_set(o_off + j, s0)
    out.unsafe_set(o1 + j, s1)
    j = j + 1
  }
}

///|
/// 四行输入 × 四行输出一块：16 个累加器，每步读 4 个权重（32 字节）和 4 个输入，
/// 做 16 次乘加。权重被四行输入复用，把「每多一行输入就重扫一遍整块权重」的流量
/// 压成四分之一；`cmd/ltbench` 同进程交替量到 rows = 4/8/16/32 上 2.5x / 2.1x /
/// 1.6x / 1.9x（逐行 9–11 GB/s，四行 18–20 GB/s）。
///
/// 每个累加器仍是各自输出上 `p` 升序的单链、每步 `x * w` 左加，所以答案与
/// `linear_row_into` 逐位相同，也就与 `matmul(x, w.t())` 逐位相同。
fn linear_row_quad_into(
  wd : Array[Double],
  w_off : Int32,
  k : Int32,
  n : Int32,
  xd : Array[Double],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let mut j = 0
  // Bounds: `j + 4 <= n` keeps the four output rows inside `[0, n)`, `p < k` keeps the
  // column inside each weight row, and `x_off + 3 * k + p` stays inside the fourth
  // input row (`3 * k + p < 4 * k`, the block the caller reserved).
  while j + 4 <= n {
    let w0 = w_off + j * k
    let w1 = w0 + k
    let w2 = w1 + k
    let w3 = w2 + k
    let mut a00 = 0.0
    let mut a01 = 0.0
    let mut a02 = 0.0
    let mut a03 = 0.0
    let mut a10 = 0.0
    let mut a11 = 0.0
    let mut a12 = 0.0
    let mut a13 = 0.0
    let mut a20 = 0.0
    let mut a21 = 0.0
    let mut a22 = 0.0
    let mut a23 = 0.0
    let mut a30 = 0.0
    let mut a31 = 0.0
    let mut a32 = 0.0
    let mut a33 = 0.0
    let mut p = 0
    while p < k {
      let v0 = xd.unsafe_get(x_off + p)
      let v1 = xd.unsafe_get(x_off + k + p)
      let v2 = xd.unsafe_get(x_off + 2 * k + p)
      let v3 = xd.unsafe_get(x_off + 3 * k + p)
      let c0 = wd.unsafe_get(w0 + p)
      let c1 = wd.unsafe_get(w1 + p)
      let c2 = wd.unsafe_get(w2 + p)
      let c3 = wd.unsafe_get(w3 + p)
      a00 = a00 + v0 * c0
      a01 = a01 + v0 * c1
      a02 = a02 + v0 * c2
      a03 = a03 + v0 * c3
      a10 = a10 + v1 * c0
      a11 = a11 + v1 * c1
      a12 = a12 + v1 * c2
      a13 = a13 + v1 * c3
      a20 = a20 + v2 * c0
      a21 = a21 + v2 * c1
      a22 = a22 + v2 * c2
      a23 = a23 + v2 * c3
      a30 = a30 + v3 * c0
      a31 = a31 + v3 * c1
      a32 = a32 + v3 * c2
      a33 = a33 + v3 * c3
      p = p + 1
    }
    out.unsafe_set(o_off + j, a00)
    out.unsafe_set(o_off + j + 1, a01)
    out.unsafe_set(o_off + j + 2, a02)
    out.unsafe_set(o_off + j + 3, a03)
    out.unsafe_set(o_off + n + j, a10)
    out.unsafe_set(o_off + n + j + 1, a11)
    out.unsafe_set(o_off + n + j + 2, a12)
    out.unsafe_set(o_off + n + j + 3, a13)
    out.unsafe_set(o_off + 2 * n + j, a20)
    out.unsafe_set(o_off + 2 * n + j + 1, a21)
    out.unsafe_set(o_off + 2 * n + j + 2, a22)
    out.unsafe_set(o_off + 2 * n + j + 3, a23)
    out.unsafe_set(o_off + 3 * n + j, a30)
    out.unsafe_set(o_off + 3 * n + j + 1, a31)
    out.unsafe_set(o_off + 3 * n + j + 2, a32)
    out.unsafe_set(o_off + 3 * n + j + 3, a33)
    j = j + 4
  }
  // `n` 不是 4 的倍数时剩下一到三列，四行各自补完；`j < n` 与 `r < 4` 把这些元素
  // 锁在四行输入 × 剩余列的范围内。
  while j < n {
    let base = w_off + j * k
    let mut r = 0
    while r < 4 {
      let mut acc = 0.0
      let mut p = 0
      while p < k {
        acc = acc + xd.unsafe_get(x_off + r * k + p) * wd.unsafe_get(base + p)
        p = p + 1
      }
      out.unsafe_set(o_off + r * n + j, acc)
      r = r + 1
    }
    j = j + 1
  }
}

///|
/// `dX = G @ W` for `y = X @ Wᵀ`, with `G : [rows, n]` and `W : [n, k]` (the
/// weight layout `linear_transposed` keeps). Each `dx[r, p]` is accumulated over
/// `j` ascending in a single chain (`a * w` added left to right), which is the
/// closed-form order; on tile-aligned shapes it is also bit-identical to the
/// traced 4x4 kernel. Four rows share one pass over each row of `W`: the row is
/// read left to right once per four input rows and the four output rows stay in
/// cache. Walking `W` as it is avoids transposing the weight just for the VJP.
fn linear_transposed_dx(
  g : Array[Double],
  rows : Int32,
  n : Int32,
  k : Int32,
  wd : Array[Double],
) -> Array[Double] {
  let dx = Array::make(rows * k, 0.0)
  let mut r0 = 0
  while r0 + 4 <= rows {
    let g0 = r0 * n
    let g1 = g0 + n
    let g2 = g1 + n
    let g3 = g2 + n
    let d0 = r0 * k
    let d1 = d0 + k
    let d2 = d1 + k
    let d3 = d2 + k
    let mut j = 0
    while j < n {
      let a0 = g.unsafe_get(g0 + j)
      let a1 = g.unsafe_get(g1 + j)
      let a2 = g.unsafe_get(g2 + j)
      let a3 = g.unsafe_get(g3 + j)
      let wb = j * k
      let mut p = 0
      while p < k {
        let wv = wd.unsafe_get(wb + p)
        dx.unsafe_set(d0 + p, dx.unsafe_get(d0 + p) + a0 * wv)
        dx.unsafe_set(d1 + p, dx.unsafe_get(d1 + p) + a1 * wv)
        dx.unsafe_set(d2 + p, dx.unsafe_get(d2 + p) + a2 * wv)
        dx.unsafe_set(d3 + p, dx.unsafe_get(d3 + p) + a3 * wv)
        p = p + 1
      }
      j = j + 1
    }
    r0 = r0 + 4
  }
  while r0 < rows {
    let gb = r0 * n
    let d0 = r0 * k
    let mut j = 0
    while j < n {
      let a0 = g.unsafe_get(gb + j)
      let wb = j * k
      let mut p = 0
      while p < k {
        dx.unsafe_set(
          d0 + p,
          dx.unsafe_get(d0 + p) + a0 * wd.unsafe_get(wb + p),
        )
        p = p + 1
      }
      j = j + 1
    }
    r0 = r0 + 1
  }
  dx
}

///|
/// `dW = Gᵀ @ X` for `y = X @ Wᵀ`: `dW[j, p] = Σ_r G[r, j] · X[r, p]`, laid out
/// `[n, k]` like `W`. Both small operands are transposed to `[n, rows]` and
/// `[k, rows]`, which is exactly the row-contiguous layout `matmul_kernel`
/// expects on both sides, so the weight-gradient math runs on the same 4x4 tiled
/// kernel the traced `matmul` backward uses (and avoids the extra transpose the
/// traced path paid for `w.t()`'s own backward). No weight-sized scratch is made.
fn linear_transposed_dw(
  g : Array[Double],
  xd : Array[Double],
  rows : Int32,
  n : Int32,
  k : Int32,
) -> Array[Double] {
  let gt = transpose2d(g, rows, n)
  let xt = transpose2d(xd, rows, k)
  matmul_kernel(gt, n, rows, xt, rows, k)
}

///|
/// `x @ wᵀ + b` with `w` in the `[out, in]` layout — the one `nn.Linear` stores
/// and the one a PyTorch state dict hands over.
///
/// Why this exists next to `linear` (0.1.432): `linear` takes `w` as `[in, out]`,
/// and `nn.Linear::apply` was reaching it as `matmul(x, w.t())`. `Tensor::t()`
/// materialises the transpose, so **every decode projection copied its whole
/// weight matrix first**. Same-session A/B, native release, `[1,768]` through a
/// 768x768 `Linear`, fastest of 5 rounds, two runs each side and the smaller one
/// kept: `.t()` alone 8.47 ms against 0.11 ms for the product on an
/// already-transposed weight, and the whole `apply` 8.64 ms (9.27 ms inside
/// `no_grad`, where no such separation exists yet). Here the row kernel reads `w`
/// row-major, left to right, once — no copy, no scratch buffer, no second pass over
/// 4.7 MB — and the same call measures 2.74 ms with recording on (the blocked
/// transpose is what pays there) and **0.266 ms inside `no_grad` (34.8x)**, with
/// the two routes agreeing to `worst abs diff = 0` on 768 outputs.
///
/// Rows `1..32` and `65+` take the copy-free route whether or not this call
/// records. Since 0.1.438 that route is a proper graph node rather than an
/// inference-only shortcut: `tracked_output` records `[x, weight]` as parents and
/// the VJP computes `dX = G @ W` and `dW = Gᵀ @ X` straight from the `[out, in]`
/// weight buffers, so training no longer materialises `w.t()` either.
/// `linear_transposed_dx` streams four output rows per pass over `W` with a
/// single `j`-ascending chain; `linear_transposed_dw` transposes only the
/// input-sized `G` and `X` to `[n, rows]` / `[k, rows]` and runs the same 4x4
/// tiled `matmul_kernel` the traced backward uses. Forward stays bit-for-bit
/// equal to `matmul(x, w.t())`; `dX` is bit-for-bit the closed-form chain, while
/// `dW` reuses the tiled kernel's remainder `dot_transposed` grouping and can
/// differ from the scalar chain in the last bit on shapes whose `n`/`k` are not
/// tile-aligned (checked at relative `1e-12` in the tests). `tracked_output`
/// still decides from the recording state and parent flags, so `no_grad` keeps
/// producing a plain leaf. Rows `33..64` remain on `matmul(x, w.t())`: that
/// segment's `matvec` route re-associates the last bits against the tiled kernel
/// (1 ulp measured), and 0.1.433 measured the row kernel losing on wasm at 64
/// rows; above it the fallback's one transpose is amortised by the tiled kernel
/// reusing each weight band across rows.
///
pub fn linear_transposed(
  x : @tensor.Tensor,
  weight : @tensor.Tensor,
  bias : @tensor.Tensor?,
) -> @tensor.Tensor raise @core.TorchError {
  if weight.rank() != 2 {
    raise @core.InvalidArgument(
      "linear_transposed needs a rank-2 weight, got rank \{weight.rank()}",
    )
  }
  let xr = x.rank()
  if xr < 1 {
    raise @core.InvalidArgument(
      "linear_transposed needs at least one input axis",
    )
  }
  check_compatible(x, weight)
  let n = weight.shape[0]
  let k = weight.shape[1]
  if x.shape[xr - 1] != k {
    raise @core.ShapeMismatch(
      "linear_transposed expects last dim \{k}, got \{x.shape[xr - 1]}",
    )
  }
  match bias {
    Some(b) => {
      check_compatible(x, b)
      if b.rank() != 1 || b.shape[0] != n {
        raise @core.ShapeMismatch(
          "linear_transposed bias must be [\{n}], got \{@core.shape_to_str(b.shape)}",
        )
      }
    }
    None => ()
  }
  let rows = numel_of(x.shape) / k
  // 0.1.452: fuse the bias add into this call's own output buffer whenever the
  // result is not going into the graph. The old route built `y`, handed it to
  // `add(y, b)`, and `add`'s broadcast path allocated two flat index maps of
  // `rows * n` entries plus a second full-size output buffer, computing
  // `flat / stride % dim` per element just to read `b[j]`. Here the same stored
  // values are produced with one extra read of `b` per element and no scratch:
  // every element is rounded to `x.dtype`, added to the already-rounded bias
  // entry, and rounded again — the exact two casts `tracked_output` + `add`
  // performed, so the answer stays bit-for-bit equal. Shapes/dtypes/devices that
  // `add` would reject (and any tracked result, including a `bias` that needs a
  // gradient, and the rows 33..64 fallback) still go through `add` unchanged.
  let is_fast = rows >= 1 && (rows <= 32 || rows >= 65)
  let fuse_bias : @tensor.Tensor? = if is_fast {
    match bias {
      Some(b) =>
        if b.dtype == x.dtype &&
          b.device == x.device &&
          b.dtype != @core.BOOL &&
          !(@core.is_grad_enabled() &&
          (x.requires_grad || weight.requires_grad || b.requires_grad)) {
          Some(b)
        } else {
          None
        }
      None => None
    }
  } else {
    None
  }
  let y = if is_fast {
    let data = Array::make(rows * n, 0.0)
    if rows <= 32 {
      // 四行一块复用权重：`linear_row_into` 每调用一次就把整块 `[n, k]` 权重从头扫
      // 一遍，逐行调用等于把 prefill（2..32 行）的权重读取重复了 `rows` 倍。
      // 四行共用一遍后每步载入服务 16 次乘加（逐行 9–11 GB/s → 四行 18–20 GB/s）。
      // 每个输出仍是自己的 `p` 升序链，答案逐位不变。尾部先退两行、再退一行。
      let mut r = 0
      while r + 4 <= rows {
        linear_row_quad_into(weight.data, 0, k, n, x.data, r * k, data, r * n)
        r = r + 4
      }
      while r + 2 <= rows {
        linear_row_pair_into(weight.data, 0, k, n, x.data, r * k, data, r * n)
        r = r + 2
      }
      if r < rows {
        linear_row_into(weight.data, 0, k, n, x.data, r * k, data, r * n)
      }
    } else {
      // `weight` is stored `[n, k]` row-major, which is exactly the transposed
      // right-operand layout `matmul_kernel_into` already expects (`btd[j, p]`).
      // Writing straight into `data` therefore skips the `weight.t()` copy for
      // rows >= 65 too, and uses the same tiled accumulation the old fallback's
      // `m >= 65` route produced. Rows 33..64 stay on `matmul`'s `matvec` route:
      // that path's 8-term update reassociates differently (last-bit differences),
      // and 0.1.433 measured the row kernel losing on wasm at 64 rows.
      matmul_kernel_into(x.data, 0, rows, k, weight.data, 0, k, n, data, 0)
    }
    match fuse_bias {
      Some(b) => {
        let bd = b.data
        let dt = x.dtype
        let mut r = 0
        while r < rows {
          let base = r * n
          let mut j = 0
          while j < n {
            data.unsafe_set(
              base + j,
              dt.cast_value(
                dt.cast_value(data.unsafe_get(base + j)) + bd.unsafe_get(j),
              ),
            )
            j = j + 1
          }
          r = r + 1
        }
      }
      None => ()
    }
    @tensor.tracked_output(data, [rows, n], x.dtype, x.device, [x, weight], fn(
      g,
    ) {
      let ga = linear_transposed_dx(g, rows, n, k, weight.data)
      let gb = linear_transposed_dw(g, x.data, rows, n, k)
      @tensor.acc_grad(x, ga)
      @tensor.acc_grad(weight, gb)
    })
  } else {
    matmul(x.reshape([rows, k]), weight.t())
  }
  let shifted = match fuse_bias {
    Some(_) => y
    None =>
      match bias {
        Some(b) => add(y, b)
        None => y
      }
  }
  let out_shape = Array::make(xr, 0)
  for i in 0..<(xr - 1) {
    out_shape[i] = x.shape[i]
  }
  out_shape[xr - 1] = n
  shifted.reshape(out_shape)
}
