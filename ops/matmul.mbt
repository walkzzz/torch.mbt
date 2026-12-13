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
  let data = Array::make(m * n, 0.0)
  let mut i = 0
  while i < m {
    let mut j = 0
    while j < n {
      let mut acc = 0.0
      let mut p = 0
      while p < k {
        acc = acc + a.data[i * k + p] * b.data[p * n + j]
        p = p + 1
      }
      data[i * n + j] = acc
      j = j + 1
    }
    i = i + 1
  }
  @tensor.tracked_output(data, [m, n], a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(m * k, 0.0)
    let gb = Array::make(k * n, 0.0)
    let mut r = 0
    while r < m {
      let mut j = 0
      while j < n {
        let gr = g[r * n + j]
        if gr != 0.0 {
          let mut p = 0
          while p < k {
            ga[r * k + p] = ga[r * k + p] + gr * b.data[p * n + j]
            gb[p * n + j] = gb[p * n + j] + gr * a.data[r * k + p]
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
