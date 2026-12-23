///|
/// `relu` is `max(x, 0)`, so it follows the same NaN rule as `max`, `min`,
/// `argmax` and `max_pool2d`: a NaN comes out as NaN instead of falling through
/// the `else` branch as `0`. Without that, `relu` -- the one activation every
/// model has -- was the single place where a NaN in the activations vanished.
pub fn relu(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { if x != x { x } else if x > 0.0 { x } else { 0.0 } }, fn(
    x,
    _,
  ) {
    if x != x {
      x
    } else if x > 0.0 {
      1.0
    } else {
      0.0
    }
  })
}

///|
/// Leaky ReLU: `x` where positive, `slope * x` otherwise.
///
/// The negative branch exists to keep a gradient flowing through a unit that
/// would otherwise be dead, so the slope must be strictly positive; `slope = 0`
/// is plain `relu` spelled another way and is accepted, but the zero-derivative
/// case is what the caller is trying to avoid.
pub fn leaky_relu(
  t : @tensor.Tensor,
  slope~ : Double = 0.01,
) -> @tensor.Tensor raise @core.TorchError {
  if slope < 0.0 {
    raise @core.InvalidArgument("leaky_relu slope must be non-negative")
  }
  unary_op(t, fn(x) { if x > 0.0 { x } else { slope * x } }, fn(x, _) {
    if x > 0.0 {
      1.0
    } else {
      slope
    }
  })
}

///|
pub fn sigmoid(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { 1.0 / (1.0 + exp_kernel(-x)) }, fn(_, y) { y * (1.0 - y) })
}

///|
pub fn tanh(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { tanh_kernel(x) }, fn(_, y) { 1.0 - y * y })
}

///|
pub fn gelu(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  // Tanh approximation of GELU.
  let c = 0.7978845608028654
  unary_op(
    t,
    fn(x) { 0.5 * x * (1.0 + tanh_kernel(c * (x + 0.044715 * x * x * x))) },
    fn(x, _y) {
      let inner = c * (x + 0.044715 * x * x * x)
      let th = tanh_kernel(inner)
      let d_inner = c * (1.0 + 3.0 * 0.044715 * x * x)
      0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * d_inner
    },
  )
}

///|
/// SiLU / Swish: `x * sigmoid(x)`.
pub fn silu(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { x / (1.0 + exp_kernel(-x)) }, fn(x, _y) {
    let s = 1.0 / (1.0 + exp_kernel(-x))
    s * (1.0 + x * (1.0 - s))
  })
}

///|
/// Numerically stable softmax along `dim` (default: last dimension).
pub fn softmax(
  t : @tensor.Tensor,
  dim~ : Int32 = -1,
) -> @tensor.Tensor raise @core.TorchError {
  // Softmax produces probabilities in [0, 1]; storing them in an integer or
  // boolean tensor truncates every value to 0 or 1 and destroys the
  // distribution, so the dtype is refused instead of silently mangled.
  if !t.dtype.is_float() {
    raise @core.InvalidArgument(
      "softmax expects a float dtype, got \{t.dtype.to_str()}",
    )
  }
  let d = resolve_dim(dim, t.rank())
  let dim_size = t.shape[d]
  let st = t.strides
  let inner = st[d]
  // A zero-width axis has no slice to normalise, and `numel / (dim_size *
  // inner)` would divide by zero there -- an integer trap, not a `TorchError`,
  // so it kills the process instead of raising. The guard comes before the
  // division and follows the elementwise contract: empty in, empty out, same
  // shape and dtype, with a zero-length gradient on the way back.
  if dim_size == 0 {
    return @tensor.tracked_output(
      Array::make(t.numel(), 0.0),
      t.shape,
      t.dtype,
      t.device,
      [t],
      fn(g) { @tensor.acc_grad(t, Array::make(g.length(), 0.0)) },
    )
  }
  let outer = t.numel() / (dim_size * inner)
  let tdata = t.data
  let data = Array::make(t.numel(), 0.0)
  let mut o = 0
  while o < outer {
    let mut i = 0
    while i < inner {
      let base = o * dim_size * inner + i
      let mut max_v = tdata[base]
      let mut k = 1
      while k < dim_size {
        let v = tdata[base + k * inner]
        if v > max_v {
          max_v = v
        }
        k = k + 1
      }
      let mut sum = 0.0
      let mut k2 = 0
      while k2 < dim_size {
        let e = exp_kernel(tdata[base + k2 * inner] - max_v)
        data[base + k2 * inner] = e
        sum = sum + e
        k2 = k2 + 1
      }
      // One reciprocal beats a division per element.
      let inv = 1.0 / sum
      let mut k3 = 0
      while k3 < dim_size {
        data[base + k3 * inner] = data[base + k3 * inner] * inv
        k3 = k3 + 1
      }
      i = i + 1
    }
    o = o + 1
  }
  @tensor.tracked_output(data, t.shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    let mut oo = 0
    while oo < outer {
      let mut ii = 0
      while ii < inner {
        let base = oo * dim_size * inner + ii
        let mut dot = 0.0
        let mut k = 0
        while k < dim_size {
          dot = dot + g[base + k * inner] * data[base + k * inner]
          k = k + 1
        }
        let mut k2 = 0
        while k2 < dim_size {
          gt[base + k2 * inner] = data[base + k2 * inner] *
            (g[base + k2 * inner] - dot)
          k2 = k2 + 1
        }
        ii = ii + 1
      }
      oo = oo + 1
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
/// Log-softmax, computed directly as `x - (max + ln(sum(exp(x - max))))`.
///
/// This is not `log(softmax(x))`: taking the logarithm once per row keeps full
/// precision for very negative logits and avoids one `ln` per element.
pub fn log_softmax(
  t : @tensor.Tensor,
  dim~ : Int32 = -1,
) -> @tensor.Tensor raise @core.TorchError {
  // Same contract as `softmax`: log-probabilities are not representable in an
  // integer or boolean buffer.
  if !t.dtype.is_float() {
    raise @core.InvalidArgument(
      "log_softmax expects a float dtype, got \{t.dtype.to_str()}",
    )
  }
  let d = resolve_dim(dim, t.rank())
  let dim_size = t.shape[d]
  let inner = t.strides[d]
  // Same zero-width guard as `softmax`, for the same reason: the division below
  // would trap before any error could be raised.
  if dim_size == 0 {
    return @tensor.tracked_output(
      Array::make(t.numel(), 0.0),
      t.shape,
      t.dtype,
      t.device,
      [t],
      fn(g) { @tensor.acc_grad(t, Array::make(g.length(), 0.0)) },
    )
  }
  let outer = t.numel() / (dim_size * inner)
  let tdata = t.data
  let data = Array::make(t.numel(), 0.0)
  let mut o = 0
  while o < outer {
    let mut i = 0
    while i < inner {
      let base = o * dim_size * inner + i
      let mut max_v = tdata[base]
      let mut k = 1
      while k < dim_size {
        let v = tdata[base + k * inner]
        if v > max_v {
          max_v = v
        }
        k = k + 1
      }
      let mut sum = 0.0
      let mut k2 = 0
      while k2 < dim_size {
        sum = sum + exp_kernel(tdata[base + k2 * inner] - max_v)
        k2 = k2 + 1
      }
      let shift = max_v + @numerics.fast_ln(sum)
      let mut k3 = 0
      while k3 < dim_size {
        data[base + k3 * inner] = tdata[base + k3 * inner] - shift
        k3 = k3 + 1
      }
      i = i + 1
    }
    o = o + 1
  }
  @tensor.tracked_output(data, t.shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    let mut oo = 0
    while oo < outer {
      let mut ii = 0
      while ii < inner {
        let base = oo * dim_size * inner + ii
        let mut gsum = 0.0
        let mut k = 0
        while k < dim_size {
          gsum = gsum + g[base + k * inner]
          k = k + 1
        }
        let mut k2 = 0
        while k2 < dim_size {
          // softmax(x) = exp(log_softmax(x)), so the softmax value is reused.
          gt[base + k2 * inner] = g[base + k2 * inner] -
            exp_kernel(data[base + k2 * inner]) * gsum
          k2 = k2 + 1
        }
        ii = ii + 1
      }
      oo = oo + 1
    }
    @tensor.acc_grad(t, gt)
  })
}
