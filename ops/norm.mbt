///|
/// Layer normalization over the last dimension, differentiable end to end.
pub fn layer_norm(
  input : @tensor.Tensor,
  gamma : @tensor.Tensor,
  beta : @tensor.Tensor,
  eps~ : Double = 1.0e-5,
) -> @tensor.Tensor raise @core.TorchError {
  // `eps` sits under the square root: a negative or `NaN` value turns every
  // variance below `|eps|` into `NaN`, and `+inf` divides the whole tensor by
  // infinity, leaving finite zeros.  The layer-level guard cannot cover this
  // door -- calling `ops.layer_norm` directly skips it.
  if !(eps >= 0.0 && eps < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "layer_norm eps must be finite and non-negative, got \{eps}",
    )
  }
  if input.rank() < 1 {
    raise @core.InvalidArgument("layer_norm expects at least a rank-1 tensor")
  }
  let d = input.shape[input.rank() - 1]
  if gamma.numel() != d || beta.numel() != d {
    raise @core.ShapeMismatch(
      "layer_norm affine parameters must match the last dim",
    )
  }
  let original = input.shape
  let flat = input.reshape([-1, d])
  let mu = mean_dim(flat, 1, keepdim=true)
  let centered = sub(flat, mu)
  let variance = mean_dim(mul(centered, centered), 1, keepdim=true)
  let denom = sqrt(add_scalar(variance, eps))
  let normed = div(centered, denom)
  let scaled = mul(normed, gamma)
  let out = add(scaled, beta)
  out.reshape(original)
}

///|
/// Batch normalization for `[N, C, H, W]` inputs using batch statistics.
pub fn batch_norm(
  input : @tensor.Tensor,
  gamma : @tensor.Tensor,
  beta : @tensor.Tensor,
  eps~ : Double = 1.0e-5,
) -> @tensor.Tensor raise @core.TorchError {
  if input.rank() != 4 {
    raise @core.InvalidArgument("batch_norm expects a 4-D tensor")
  }
  // Same bound as `ops.layer_norm`: `sqrt(var + inf) = inf` flattens the batch
  // to zeros while the running statistics the layer keeps stay correct.
  if !(eps >= 0.0 && eps < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "batch_norm eps must be finite and non-negative, got \{eps}",
    )
  }
  let n = input.shape[0]
  let c = input.shape[1]
  let h = input.shape[2]
  let w = input.shape[3]
  if gamma.numel() != c || beta.numel() != c {
    raise @core.ShapeMismatch(
      "batch_norm affine parameters must match channels",
    )
  }
  let per_channel = n * h * w
  // 空批（`N = 0`，或 `H*W = 0`）：`sum / per_channel` 在这里是 `0/0`，`mean_v` /
  // `var_v` 会变成 NaN。这个 NaN 不会外泄——输出缓冲本身为空，下面第二个循环里
  // `while ni < n` 一次都不执行，`data` 里没有任何元素被写成 NaN。行为是对的
  // （输出空、`gamma`/`beta` 梯度为 0、`input` 梯度为空），但它是**靠缓冲为空兜住的**，
  // 不是显式的空批语义。`ops/batch_norm_empty_batch_sprint151_wbtest.mbt` 把这三件事
  // 钉成回归：谁要在这里接 running stats，必须先把 `per_channel == 0` 分出来，
  // 而不是继续让 NaN 在局部数组里过一趟。
  let mean_v = Array::make(c, 0.0)
  let var_v = Array::make(c, 0.0)
  let mut ci = 0
  while ci < c {
    let mut sum = 0.0
    let mut ni = 0
    while ni < n {
      let mut i = 0
      while i < h * w {
        sum = sum + input.data[(ni * c + ci) * h * w + i]
        i = i + 1
      }
      ni = ni + 1
    }
    let mu = sum / per_channel.to_double()
    let mut acc = 0.0
    let mut n2 = 0
    while n2 < n {
      let mut i2 = 0
      while i2 < h * w {
        let d = input.data[(n2 * c + ci) * h * w + i2] - mu
        acc = acc + d * d
        i2 = i2 + 1
      }
      n2 = n2 + 1
    }
    mean_v[ci] = mu
    var_v[ci] = acc / per_channel.to_double()
    ci = ci + 1
  }
  let data = Array::make(input.numel(), 0.0)
  let inv_std = Array::make(c, 0.0)
  let mut ci2 = 0
  while ci2 < c {
    let inv = 1.0 / (var_v[ci2] + eps).sqrt()
    inv_std[ci2] = inv
    let mut ni = 0
    while ni < n {
      let mut i = 0
      while i < h * w {
        let idx = (ni * c + ci2) * h * w + i
        let xhat = (input.data[idx] - mean_v[ci2]) * inv
        data[idx] = xhat * gamma.data[ci2] + beta.data[ci2]
        i = i + 1
      }
      ni = ni + 1
    }
    ci2 = ci2 + 1
  }
  @tensor.tracked_output(
    data,
    input.shape,
    input.dtype,
    input.device,
    [input, gamma, beta],
    fn(g) {
      let gx = Array::make(input.numel(), 0.0)
      let gg = Array::make(c, 0.0)
      let gb = Array::make(c, 0.0)
      let mut ch = 0
      while ch < c {
        let mut sum_dy = 0.0
        let mut sum_dy_xhat = 0.0
        let mut ni = 0
        while ni < n {
          let mut i = 0
          while i < h * w {
            let idx = (ni * c + ch) * h * w + i
            let xhat = (input.data[idx] - mean_v[ch]) * inv_std[ch]
            let dy = g[idx]
            sum_dy = sum_dy + dy
            sum_dy_xhat = sum_dy_xhat + dy * xhat
            gg[ch] = gg[ch] + dy * xhat
            gb[ch] = gb[ch] + dy
            i = i + 1
          }
          ni = ni + 1
        }
        let m = per_channel.to_double()
        let inv = inv_std[ch]
        let gamma_c = gamma.data[ch]
        let mut n3 = 0
        while n3 < n {
          let mut i3 = 0
          while i3 < h * w {
            let idx = (n3 * c + ch) * h * w + i3
            let xhat = (input.data[idx] - mean_v[ch]) * inv
            gx[idx] = gamma_c *
              inv /
              m *
              (m * g[idx] - sum_dy - xhat * sum_dy_xhat)
            i3 = i3 + 1
          }
          n3 = n3 + 1
        }
        ch = ch + 1
      }
      @tensor.acc_grad(input, gx)
      @tensor.acc_grad(gamma, gg)
      @tensor.acc_grad(beta, gb)
    },
  )
}
