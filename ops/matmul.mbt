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
  let data = Array::make(m * n, 0.0)
  // Transpose `b` so both operands are walked along contiguous rows; the dot
  // product then keeps its accumulator in registers while staying cache
  // friendly on both sides. The accumulator is split in four so the loop
  // exposes instruction-level parallelism to the backend.
  let bt = Array::make(n * k, 0.0)
  let mut q = 0
  while q < k {
    let b_row = q * n
    let mut j2 = 0
    while j2 < n {
      bt[j2 * k + q] = bd[b_row + j2]
      j2 = j2 + 1
    }
    q = q + 1
  }
  let mut i = 0
  while i < m {
    let a_base = i * k
    let out_base = i * n
    let mut j = 0
    while j < n {
      let b_base = j * k
      let mut acc0 = 0.0
      let mut acc1 = 0.0
      let mut acc2 = 0.0
      let mut acc3 = 0.0
      let mut p = 0
      while p + 4 <= k {
        acc0 = acc0 + ad[a_base + p] * bt[b_base + p]
        acc1 = acc1 + ad[a_base + p + 1] * bt[b_base + p + 1]
        acc2 = acc2 + ad[a_base + p + 2] * bt[b_base + p + 2]
        acc3 = acc3 + ad[a_base + p + 3] * bt[b_base + p + 3]
        p = p + 4
      }
      while p < k {
        acc0 = acc0 + ad[a_base + p] * bt[b_base + p]
        p = p + 1
      }
      data[out_base + j] = acc0 + acc1 + acc2 + acc3
      j = j + 1
    }
    i = i + 1
  }
  @tensor.tracked_output(data, [m, n], a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(m * k, 0.0)
    let gb = Array::make(k * n, 0.0)
    let mut r = 0
    while r < m {
      let g_row = r * n
      let a_row = r * k
      // dA = G * B^T: both rows of `g` and `bt` are contiguous.
      let mut p = 0
      while p < k {
        let mut acc = 0.0
        let mut j = 0
        while j < n {
          acc = acc + g[g_row + j] * bt[j * k + p]
          j = j + 1
        }
        ga[a_row + p] = acc
        p = p + 1
      }
      // dB = A^T * G: scatter one output row of `g` over a column of `gb`.
      let mut j = 0
      while j < n {
        let gr = g[g_row + j]
        if gr != 0.0 {
          let mut p = 0
          while p < k {
            gb[p * n + j] = gb[p * n + j] + gr * ad[a_row + p]
            p = p + 1
          }
        }
        j = j + 1
      }
      r = r + 1
    }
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
