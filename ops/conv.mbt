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
  if stride <= 0 {
    raise @core.InvalidArgument("conv2d stride must be positive")
  }
  // 负 padding 是「裁掉边缘」而不是 pad。这里不支持，而且此前它也不是被这条拒的：
  // `padding = -10` 让 `padded_h` 变成负数，撞上的是下游那句 `kernel larger than padded input`——
  // 用户读到的意思是他 kernel 写大了，真正的错在 padding 的符号上。
  // 与 `stride must be positive` 同理：参数自己越界，就在参数这一行报。
  if padding < 0 {
    raise @core.InvalidArgument("conv2d padding must not be negative")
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
  // Checked before the division so a kernel that overhangs by less than `stride`
  // cannot truncate to `out = 1` and read past the padded input.
  //
  // S156: 这段算术原来全在 `Int32` 里。`conv2d(zeros([1,1,1,1]), zeros([1,1,1,1]),
  // padding=1073741823)` 的 `h + 2 * padding` 是 `2^31 - 1`，`out_h` 也是它，
  // `n * o * out_h * out_w` 回绕成 1 —— `Array::make` 拿到一个「合法」的小长度，
  // 后面的坐标计算却按四十亿个位置算，越界写直接 `PanicError` 打死进程。
  // `padding` 是调用方随手填的数，不该有这种权力；先在 `Int64` 里算、判一次上限。
  let padded_h = h.to_int64() + 2L * padding.to_int64()
  let padded_w = w.to_int64() + 2L * padding.to_int64()
  if kh.to_int64() > padded_h || kw.to_int64() > padded_w {
    raise @core.InvalidArgument("conv2d kernel larger than padded input")
  }
  // S182: 这里原来还有第二道 `out_h64 <= 0 || out_w64 <= 0` 守卫，报的是同一句
  // `conv2d kernel larger than padded input`。它在结构上永远不成立：上面已经判过
  // `kh <= padded_h`、`kw <= padded_w`，而 `stride > 0`，所以 `padded_h - kh >= 0`
  // 的整除商非负，`out_h64 >= 1`。删掉它，因为留着会让审计读成「第一道之外还有
  // 一种没被它覆盖的情形」——实际没有，而且覆盖率永远到不了它，反被当成缺测试。
  let out_h64 = (padded_h - kh.to_int64()) / stride.to_int64() + 1L
  let out_w64 = (padded_w - kw.to_int64()) / stride.to_int64() + 1L
  // 逐步乘、越限即停：`out_h64` 自己可以到 `2^33`（`padding` 是 `Int32`），
  // 直接连乘会溢出 `Int64`，而溢出成负数之后 `> cap` 是假 —— 判据会漏。
  let mut total : Int64 = 1
  for d in [n.to_int64(), o.to_int64(), out_h64, out_w64] {
    if d > @core.numel_cap() || total > @core.numel_cap() {
      total = if d > total { d } else { total }
      break
    }
    total = total * d
  }
  if total > @core.numel_cap() {
    raise @core.InvalidArgument(
      "conv2d output needs \{total} elements, above the \{@core.numel_cap()} limit",
    )
  }
  let out_h = out_h64.to_int()
  let out_w = out_w64.to_int()
  let data = Array::make(n * o * out_h * out_w, 0.0)
  let idata = input.data
  let wdata = weight.data
  let mut ni = 0
  while ni < n {
    let in_n = ni * c * h * w
    let out_n = ni * o * out_h * out_w
    let mut oi = 0
    while oi < o {
      let w_o = oi * c * kh * kw
      let out_o = out_n + oi * out_h * out_w
      let mut oh = 0
      while oh < out_h {
        let ih0 = oh * stride - padding
        let out_row = out_o + oh * out_w
        let mut ow = 0
        while ow < out_w {
          let iw0 = ow * stride - padding
          // Clip the kernel window instead of testing bounds per element.
          let xi0 = if iw0 < 0 { -iw0 } else { 0 }
          let xi1 = if iw0 + kw > w { w - iw0 } else { kw }
          let mut acc = 0.0
          let mut ci = 0
          while ci < c {
            let in_c = in_n + ci * h * w
            let w_c = w_o + ci * kh * kw
            let mut xh = 0
            while xh < kh {
              let ih = ih0 + xh
              if ih >= 0 && ih < h {
                let in_row = in_c + ih * w + iw0
                let w_row = w_c + xh * kw
                let mut xi = xi0
                while xi < xi1 {
                  acc = acc + idata[in_row + xi] * wdata[w_row + xi]
                  xi = xi + 1
                }
              }
              xh = xh + 1
            }
            ci = ci + 1
          }
          data[out_row + ow] = acc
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
        let in_n = nn * c * h * w
        let out_n = nn * o * out_h * out_w
        let mut oo = 0
        while oo < o {
          let w_o = oo * c * kh * kw
          let out_o = out_n + oo * out_h * out_w
          let mut oh = 0
          while oh < out_h {
            let ih0 = oh * stride - padding
            let out_row = out_o + oh * out_w
            let mut ow = 0
            while ow < out_w {
              let gr = g[out_row + ow]
              if gr != 0.0 {
                let iw0 = ow * stride - padding
                let xi0 = if iw0 < 0 { -iw0 } else { 0 }
                let xi1 = if iw0 + kw > w { w - iw0 } else { kw }
                let mut cc = 0
                while cc < c {
                  let in_c = in_n + cc * h * w
                  let w_c = w_o + cc * kh * kw
                  let mut xh = 0
                  while xh < kh {
                    let ih = ih0 + xh
                    if ih >= 0 && ih < h {
                      let in_row = in_c + ih * w + iw0
                      let w_row = w_c + xh * kw
                      let mut xi = xi0
                      while xi < xi1 {
                        let x_idx = in_row + xi
                        let w_idx = w_row + xi
                        gx[x_idx] = gx[x_idx] + gr * wdata[w_idx]
                        gw[w_idx] = gw[w_idx] + gr * idata[x_idx]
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
  if kernel <= 0 {
    raise @core.InvalidArgument("max_pool2d kernel must be positive")
  }
  let s = if stride == 0 { kernel } else { stride }
  if s <= 0 {
    raise @core.InvalidArgument("max_pool2d stride must be positive")
  }
  let n = input.shape[0]
  let c = input.shape[1]
  let h = input.shape[2]
  let w = input.shape[3]
  if kernel > h || kernel > w {
    raise @core.InvalidArgument("max_pool2d kernel larger than input")
  }
  // S182: 第二道 `out_h <= 0 || out_w <= 0` 守卫已删。上面那句保证 `kernel <= h`
  // 且 `kernel <= w`，`s > 0`，所以 `out_h`、`out_w` 都 >= 1；它永远不会触发，
  // 却报同一句话，读起来像「还有第二种越界情形」。
  let out_h = (h - kernel) / s + 1
  let out_w = (w - kernel) / s + 1
  let data = Array::make(n * c * out_h * out_w, 0.0)
  let arg = Array::make(n * c * out_h * out_w, 0)
  let xdata = input.data
  let mut nc = 0
  while nc < n * c {
    let mut oh = 0
    while oh < out_h {
      let mut ow = 0
      while ow < out_w {
        // Seeded from the window's own first element rather than from a large
        // negative constant: `-1.0e308` is not a maximum, it is a clamp, and it
        // leaked out of every window made only of NaN (which stores as `-inf`
        // and then divides or exponentiates as if it were a real number). It
        // also forced `arg` to index 0, so the backward pass pushed gradient at
        // an element that was never the maximum.
        let first = (nc * h + oh * s) * w + ow * s
        let mut best = xdata[first]
        let mut best_idx = first
        // Branch-free NaN accumulator. `v - v` is `+0` for every finite value and
        // `NaN` for a NaN, so one add per element records "this window saw a NaN"
        // without a comparison the branch predictor has to guess -- the pooling
        // kernel is the hot loop of this file and one extra branch per element
        // measured as a 1.45x regression on `cmd/bench`. `Infinity` also lands in
        // this accumulator (`Inf - Inf` is a NaN); the rescan below then finds no
        // NaN element and keeps the maximum the scan already produced, so the
        // accumulator can be wrong in that direction without being wrong.
        let mut nan_acc = best - best
        let mut xh = 0
        while xh < kernel {
          let row = (nc * h + oh * s + xh) * w
          let mut xi = 0
          while xi < kernel {
            let idx = row + ow * s + xi
            let v = xdata[idx]
            if v > best {
              best = v
              best_idx = idx
            }
            nan_acc = nan_acc + (v - v)
            xi = xi + 1
          }
          xh = xh + 1
        }
        if nan_acc != nan_acc {
          // Cold path: the window saw something that is not a number. Take the
          // first NaN in row-major window order, so the value and the index the
          // backward pass uses describe the same element. `>` cannot rank a NaN,
          // and leaving it to the comparison is what made the result depend on
          // where the NaN sat.
          let mut found = -1
          let mut yh = 0
          while yh < kernel && found < 0 {
            let row = (nc * h + oh * s + yh) * w
            let mut yi = 0
            while yi < kernel && found < 0 {
              let idx = row + ow * s + yi
              let v = xdata[idx]
              if v != v {
                found = idx
              }
              yi = yi + 1
            }
            yh = yh + 1
          }
          if found >= 0 {
            best = xdata[found]
            best_idx = found
          }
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
