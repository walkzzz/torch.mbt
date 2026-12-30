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
  let needs_grad = @core.is_grad_enabled() &&
    (input.requires_grad || gamma.requires_grad || beta.requires_grad)
  // The fused path only takes the shapes the affine parameters are normally
  // built with (`[d]` or `[1, d]`), on matching float dtype/device. Every other
  // case, including all mismatches and refusals, stays on the composition so
  // its error order and wording are unchanged.
  if d > 0 &&
    !needs_grad &&
    input.dtype.is_float() &&
    gamma.dtype == input.dtype &&
    beta.dtype == input.dtype &&
    gamma.device == input.device &&
    beta.device == input.device &&
    (gamma.shape == [d] || gamma.shape == [1, d]) &&
    (beta.shape == [d] || beta.shape == [1, d]) {
    return layer_norm_fused(input, gamma, beta, eps, input.numel() / d, d)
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

///|
/// Group normalization (`torch.nn.functional.group_norm`): the channel axis is
/// split into `num_groups` groups and every group normalizes over its own
/// channels plus every trailing axis, so the statistics never cross a group.
///
/// Rank 2 (`[N, C]`) is allowed and normalizes over `C / G` channels; any
/// higher rank treats the trailing axes as one flat spatial extent. `gamma` and
/// `beta` are optional (`None` means "identity, no shift"), as in PyTorch.
///
/// Implementation is composition, not a second kernel: view as
/// `[N * G, (C / G) * rest]`, take the mean and variance of each row, then affine
/// with `gamma` / `beta` widened to `[1, C, 1, ...]`. Every step is one of the
/// ops that already carries its own backward, so `input` / `gamma` / `beta`
/// gradients come from the chain — there is nothing here to keep in sync with
/// `layer_norm`'s hand-written backward.
pub fn group_norm(
  input : @tensor.Tensor,
  gamma : @tensor.Tensor?,
  beta : @tensor.Tensor?,
  num_groups~ : Int32 = 1,
  eps~ : Double = 1.0e-5,
) -> @tensor.Tensor raise @core.TorchError {
  // Same door as `layer_norm` / `batch_norm`: `eps` sits under the square root,
  // and this one is also reachable without the layer's own guard.
  if !(eps >= 0.0 && eps < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "group_norm eps must be finite and non-negative, got \{eps}",
    )
  }
  if input.rank() < 2 {
    raise @core.InvalidArgument(
      "group_norm expects at least a rank-2 tensor (batch, channels)",
    )
  }
  if num_groups <= 0 {
    raise @core.InvalidArgument(
      "group_norm num_groups must be positive, got \{num_groups}",
    )
  }
  let n = input.shape[0]
  let c = input.shape[1]
  if c % num_groups != 0 {
    // Reported on `num_groups`, not on `C`: a caller that mistyped the group
    // count should not be told to reshape its input.
    raise @core.InvalidArgument(
      "group_norm num_groups must divide the channel count: \{c} channels into \{num_groups} groups",
    )
  }
  for p in [gamma, beta] {
    match p {
      Some(t) =>
        if t.numel() != c {
          raise @core.ShapeMismatch(
            "group_norm affine parameters must match channels: \{t.numel()} vs \{c}",
          )
        }
      None => ()
    }
  }
  let cg = c / num_groups
  // 尾轴相乘自己来：`numel_of` 收的是 `Array`，`shape[2:]` 是 `ArrayView`。
  let mut rest : Int32 = 1
  let mut ax = 2
  while ax < input.rank() {
    rest = rest * input.shape[ax]
    ax = ax + 1
  }
  if cg * rest == 0 {
    // `mean_dim` would refuse too, but with its own wording; the empty set here
    // comes from the caller's shape, so name the shape.
    raise @core.InvalidArgument(
      "group_norm normalizes over an empty set: \{c} channels into \{num_groups} groups over \{rest} trailing elements",
    )
  }
  let gamma_requires = match gamma {
    Some(g) => g.requires_grad
    None => false
  }
  let beta_requires = match beta {
    Some(b) => b.requires_grad
    None => false
  }
  let needs_grad = @core.is_grad_enabled() &&
    (input.requires_grad || gamma_requires || beta_requires)
  let gamma_ok = match gamma {
    Some(g) => g.dtype == input.dtype && g.device == input.device
    None => true
  }
  let beta_ok = match beta {
    Some(b) => b.dtype == input.dtype && b.device == input.device
    None => true
  }
  if !needs_grad && input.dtype.is_float() && gamma_ok && beta_ok {
    return group_norm_fused(
      input,
      gamma,
      beta,
      eps,
      n * num_groups,
      num_groups,
      cg,
      rest,
    )
  }
  let original = input.shape
  let flat = input.reshape([n * num_groups, cg * rest])
  let mu = mean_dim(flat, 1, keepdim=true)
  let centered = sub(flat, mu)
  let variance = mean_dim(mul(centered, centered), 1, keepdim=true)
  let denom = sqrt(add_scalar(variance, eps))
  let normed = div(centered, denom).reshape(original)
  // Widened to `[1, C, 1, ...]` because the broadcast aligns trailing axes; a
  // plain `[C]` would line up with the *spatial* axis and be rejected (or, for
  // rank 2, silently do the right thing and hide the rank-3 bug).
  let wide = [1, c] + Array::make(input.rank() - 2, 1)
  let mut out = normed
  match gamma {
    Some(g) => out = mul(out, g.reshape(wide))
    None => ()
  }
  match beta {
    Some(b) => out = add(out, b.reshape(wide))
    None => ()
  }
  out
}
