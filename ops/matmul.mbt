///|
/// Transposes a row-major `[rows, cols]` buffer into `[cols, rows]`.
fn transpose2d(
  src : Array[Double],
  rows : Int32,
  cols : Int32,
) -> Array[Double] {
  let out = Array::make(rows * cols, 0.0)
  let mut r = 0
  while r < rows {
    let base = r * cols
    let mut c = 0
    while c < cols {
      out[c * rows + r] = src[base + c]
      c = c + 1
    }
    r = r + 1
  }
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
fn matmul_kernel(
  ad : Array[Double],
  m : Int32,
  k : Int32,
  btd : Array[Double],
  ld : Int32,
  n : Int32,
) -> Array[Double] {
  let out = Array::make(m * n, 0.0)
  let mut i = 0
  while i + 4 <= m {
    let a0 = i * k
    let a1 = a0 + k
    let a2 = a1 + k
    let a3 = a2 + k
    let o0 = i * n
    let o1 = o0 + n
    let o2 = o1 + n
    let o3 = o2 + n
    let mut j = 0
    while j + 4 <= n {
      let b0 = j * ld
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
      while p < k {
        let v0 = ad[a0 + p]
        let v1 = ad[a1 + p]
        let v2 = ad[a2 + p]
        let v3 = ad[a3 + p]
        let w0 = btd[b0 + p]
        let w1 = btd[b1 + p]
        let w2 = btd[b2 + p]
        let w3 = btd[b3 + p]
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
      out[o0 + j] = c00
      out[o0 + j + 1] = c01
      out[o0 + j + 2] = c02
      out[o0 + j + 3] = c03
      out[o1 + j] = c10
      out[o1 + j + 1] = c11
      out[o1 + j + 2] = c12
      out[o1 + j + 3] = c13
      out[o2 + j] = c20
      out[o2 + j + 1] = c21
      out[o2 + j + 2] = c22
      out[o2 + j + 3] = c23
      out[o3 + j] = c30
      out[o3 + j + 1] = c31
      out[o3 + j + 2] = c32
      out[o3 + j + 3] = c33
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
    let a_base = i * k
    let o_base = i * n
    let mut j = 0
    while j < n {
      out[o_base + j] = dot_transposed(ad, a_base, btd, j * ld, k)
      j = j + 1
    }
    i = i + 1
  }
  out
}

///|
/// 2-D matrix multiplication `[M, K] x [K, N] -> [M, N]`.
pub fn matmul(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  check_compatible(a, b)
  if a.rank() != 2 || b.rank() != 2 {
    raise @core.InvalidArgument(
      "matmul expects rank-2 tensors, got \{@core.shape_to_str(a.shape)} and \{@core.shape_to_str(b.shape)}",
    )
  }
  let m = a.shape[0]
  let k = a.shape[1]
  let k2 = b.shape[0]
  let n = b.shape[1]
  if k != k2 {
    raise @core.ShapeMismatch("matmul inner dimensions differ: \{k} vs \{k2}")
  }
  let ad = a.data
  let bd = b.data
  // Transpose `b` so both operands are walked along contiguous rows; the
  // tiled kernel then loads from two row-major buffers.
  let bt = transpose2d(bd, k, n)
  let data = matmul_kernel(ad, m, k, bt, k, n)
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
