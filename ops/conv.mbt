///|
/// 2-D convolution over `[N, C, H, W]` with `[O, C, KH, KW]` weights.
/// `stride` and `padding` are symmetric (square).
pub fn conv2d(
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  bias : @tensor.Tensor?,
  stride~ : Int32 = 1,
  padding~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  if input.rank() != 4 || weight.rank() != 4 {
    raise @core.InvalidArgument("conv2d expects 4-D input and weight")
  }
  let n = input.shape[0]
  let c = input.shape[1]
  let h = input.shape[2]
  let w = input.shape[3]
  let o = weight.shape[0]
  let c2 = weight.shape[1]
  let kh = weight.shape[2]
  let kw = weight.shape[3]
  if c != c2 {
    raise @core.ShapeMismatch("conv2d channel mismatch: \{c} vs \{c2}")
  }
  if @core.numel([n, c, h, w]) != input.numel() {
    raise @core.InvalidArgument("inconsistent input shape")
  }
  let out_h = (h + 2 * padding - kh) / stride + 1
  let out_w = (w + 2 * padding - kw) / stride + 1
  if out_h <= 0 || out_w <= 0 {
    raise @core.InvalidArgument("conv2d kernel larger than padded input")
  }
  let data = Array::make(n * o * out_h * out_w, 0.0)
  let mut ni = 0
  while ni < n {
    let mut oi = 0
    while oi < o {
      let mut oh = 0
      while oh < out_h {
        let mut ow = 0
        while ow < out_w {
          let mut acc = 0.0
          let mut ci = 0
          while ci < c {
            let mut xh = 0
            while xh < kh {
              let ih = oh * stride - padding + xh
              if ih >= 0 && ih < h {
                let mut xi = 0
                while xi < kw {
                  let iw = ow * stride - padding + xi
                  if iw >= 0 && iw < w {
                    let xv = input.data[((ni * c + ci) * h + ih) * w + iw]
                    let wv = weight.data[((oi * c + ci) * kh + xh) * kw + xi]
                    acc = acc + xv * wv
                  }
                  xi = xi + 1
                }
              }
              xh = xh + 1
            }
            ci = ci + 1
          }
          let offset = ((ni * o + oi) * out_h + oh) * out_w + ow
          data[offset] = acc
          ow = ow + 1
        }
        oh = oh + 1
      }
      oi = oi + 1
    }
    ni = ni + 1
  }
  let output = @tensor.tracked_output(
    data,
    [n, o, out_h, out_w],
    input.dtype,
    input.device,
    [input, weight],
    fn(g) {
      let gx = Array::make(n * c * h * w, 0.0)
      let gw = Array::make(o * c * kh * kw, 0.0)
      let mut nn = 0
      while nn < n {
        let mut oo = 0
        while oo < o {
          let mut oh = 0
          while oh < out_h {
            let mut ow = 0
            while ow < out_w {
              let gr = g[((nn * o + oo) * out_h + oh) * out_w + ow]
              if gr != 0.0 {
                let mut cc = 0
                while cc < c {
                  let mut xh = 0
                  while xh < kh {
                    let ih = oh * stride - padding + xh
                    if ih >= 0 && ih < h {
                      let mut xi = 0
                      while xi < kw {
                        let iw = ow * stride - padding + xi
                        if iw >= 0 && iw < w {
                          let x_idx = ((nn * c + cc) * h + ih) * w + iw
                          let w_idx = ((oo * c + cc) * kh + xh) * kw + xi
                          gx[x_idx] = gx[x_idx] + gr * weight.data[w_idx]
                          gw[w_idx] = gw[w_idx] + gr * input.data[x_idx]
                        }
                        xi = xi + 1
                      }
                    }
                    xh = xh + 1
                  }
                  cc = cc + 1
                }
              }
              ow = ow + 1
            }
            oh = oh + 1
          }
          oo = oo + 1
        }
        nn = nn + 1
      }
      @tensor.acc_grad(input, gx)
      @tensor.acc_grad(weight, gw)
    },
  )
  match bias {
    Some(b) => {
      let expanded = reshape_bias(b, o)
      add(output, expanded)
    }
    None => output
  }
}

///|
fn reshape_bias(
  bias : @tensor.Tensor,
  o : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  if bias.numel() != o {
    raise @core.ShapeMismatch(
      "conv2d bias must have one value per output channel",
    )
  }
  bias.reshape([1, o, 1, 1])
}

///|
/// Max pooling over `[N, C, H, W]`.
pub fn max_pool2d(
  input : @tensor.Tensor,
  kernel : Int32,
  stride~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  if input.rank() != 4 {
    raise @core.InvalidArgument("max_pool2d expects a 4-D tensor")
  }
  let s = if stride == 0 { kernel } else { stride }
  let n = input.shape[0]
  let c = input.shape[1]
  let h = input.shape[2]
  let w = input.shape[3]
  let out_h = (h - kernel) / s + 1
  let out_w = (w - kernel) / s + 1
  if out_h <= 0 || out_w <= 0 {
    raise @core.InvalidArgument("max_pool2d kernel larger than input")
  }
  let data = Array::make(n * c * out_h * out_w, 0.0)
  let arg = Array::make(n * c * out_h * out_w, 0)
  let mut nc = 0
  while nc < n * c {
    let mut oh = 0
    while oh < out_h {
      let mut ow = 0
      while ow < out_w {
        let mut best = -1.0e308
        let mut best_idx = 0
        let mut xh = 0
        while xh < kernel {
          let mut xi = 0
          while xi < kernel {
            let ih = oh * s + xh
            let iw = ow * s + xi
            let idx = (nc * h + ih) * w + iw
            if input.data[idx] > best {
              best = input.data[idx]
              best_idx = idx
            }
            xi = xi + 1
          }
          xh = xh + 1
        }
        let out_idx = (nc * out_h + oh) * out_w + ow
        data[out_idx] = best
        arg[out_idx] = best_idx
        ow = ow + 1
      }
      oh = oh + 1
    }
    nc = nc + 1
  }
  @tensor.tracked_output(
    data,
    [n, c, out_h, out_w],
    input.dtype,
    input.device,
    [input],
    fn(g) {
      let gi = Array::make(input.numel(), 0.0)
      for i in 0..<g.length() {
        gi[arg[i]] = gi[arg[i]] + g[i]
      }
      @tensor.acc_grad(input, gi)
    },
  )
}
