///|
/// 2-D average pooling over the last two axes (`torch.nn.AvgPool2d` with
/// `count_include_pad=True` and no padding). Windows overlap, so the backward
/// pass accumulates instead of assigning.
pub fn avg_pool2d(
  input : @tensor.Tensor,
  kernel : Int32,
  stride~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  if input.rank() != 4 {
    raise @core.InvalidArgument("avg_pool2d expects a 4-D tensor")
  }
  if kernel <= 0 {
    raise @core.InvalidArgument("avg_pool2d kernel must be positive")
  }
  let s = if stride == 0 { kernel } else { stride }
  if s <= 0 {
    raise @core.InvalidArgument("avg_pool2d stride must be positive")
  }
  let n = input.shape[0]
  let c = input.shape[1]
  let h = input.shape[2]
  let w = input.shape[3]
  // Checked before the division: `(h - kernel) / s` truncates toward zero, so a
  // kernel that overhangs by less than `s` would otherwise yield `out = 1` and
  // read past the input instead of being rejected.
  if kernel > h || kernel > w {
    raise @core.InvalidArgument("avg_pool2d kernel larger than input")
  }
  // S182: 下面原来还有一道 `out_h <= 0 || out_w <= 0`，报同一句话。它在结构上
  // 永远不成立（`kernel <= h`、`kernel <= w`、`s > 0` ⇒ 商非负 ⇒ `out >= 1`），
  // 是上面那句落位之前留下的残留；两处报同一消息还会让人以为存在另一种越界。
  let out_h = (h - kernel) / s + 1
  let out_w = (w - kernel) / s + 1
  // One reciprocal for the whole tensor; the divisor is the window area.
  let inv = 1.0 / (kernel * kernel).to_double()
  let data = Array::make(n * c * out_h * out_w, 0.0)
  let xdata = input.data
  let mut nc = 0
  while nc < n * c {
    let mut oh = 0
    while oh < out_h {
      let mut ow = 0
      while ow < out_w {
        let mut sum = 0.0
        let mut xh = 0
        while xh < kernel {
          let row = (nc * h + oh * s + xh) * w
          let mut xi = 0
          while xi < kernel {
            sum = sum + xdata[row + ow * s + xi]
            xi = xi + 1
          }
          xh = xh + 1
        }
        data[(nc * out_h + oh) * out_w + ow] = sum * inv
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
      let mut nc2 = 0
      while nc2 < n * c {
        let mut oh2 = 0
        while oh2 < out_h {
          let mut ow2 = 0
          while ow2 < out_w {
            let grad = g[(nc2 * out_h + oh2) * out_w + ow2] * inv
            let mut xh = 0
            while xh < kernel {
              let row = (nc2 * h + oh2 * s + xh) * w
              let mut xi = 0
              while xi < kernel {
                gi[row + ow2 * s + xi] = gi[row + ow2 * s + xi] + grad
                xi = xi + 1
              }
              xh = xh + 1
            }
            ow2 = ow2 + 1
          }
          oh2 = oh2 + 1
        }
        nc2 = nc2 + 1
      }
      @tensor.acc_grad(input, gi)
    },
  )
}
