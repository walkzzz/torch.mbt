///|
/// Elementwise binary operator with numpy-style broadcasting.
fn binary_op(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  forward : (Double, Double) -> Double,
  backward : (Double, Array[Double], Int32, Array[Double], Int32) -> (
    Double,
    Double,
  ),
) -> @tensor.Tensor raise @core.TorchError {
  check_compatible(a, b)
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = numel_of(out_shape)
  let data = Array::make(n, 0.0)
  if a.shape == b.shape {
    // No broadcasting: index maps would only add indirection and allocations.
    let ad = a.data
    let bd = b.data
    for k in 0..<n {
      data[k] = forward(ad[k], bd[k])
    }
    return @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(
      g,
    ) {
      let ga = Array::make(n, 0.0)
      let gb = Array::make(n, 0.0)
      for k in 0..<n {
        let (da, db) = backward(g[k], ad, k, bd, k)
        ga[k] = da
        gb[k] = db
      }
      @tensor.acc_grad(a, ga)
      @tensor.acc_grad(b, gb)
    })
  }
  let ai = broadcast_index_map(out_shape, a.shape)
  let bi = broadcast_index_map(out_shape, b.shape)
  let ad = a.data
  let bd = b.data
  for k in 0..<n {
    data[k] = forward(ad[ai[k]], bd[bi[k]])
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(ad.length(), 0.0)
    let gb = Array::make(bd.length(), 0.0)
    for k in 0..<n {
      let (da, db) = backward(g[k], ad, ai[k], bd, bi[k])
      ga[ai[k]] = ga[ai[k]] + da
      gb[bi[k]] = gb[bi[k]] + db
    }
    @tensor.acc_grad(a, ga)
    @tensor.acc_grad(b, gb)
  })
}

///|
pub fn add(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  binary_op(a, b, fn(x, y) { x + y }, fn(g, _, _, _, _) { (g, g) })
}

///|
pub fn sub(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  binary_op(a, b, fn(x, y) { x - y }, fn(g, _, _, _, _) { (g, -g) })
}

///|
pub fn mul(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  binary_op(a, b, fn(x, y) { x * y }, fn(g, av, ia, bv, ib) {
    (g * bv[ib], g * av[ia])
  })
}

///|
pub fn div(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  binary_op(a, b, fn(x, y) { x / y }, fn(g, av, ia, bv, ib) {
    (g / bv[ib], -g * av[ia] / (bv[ib] * bv[ib]))
  })
}

///|
pub fn neg(a : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(a, fn(x) { -x }, fn(_, _) { -1.0 })
}

///|
/// Unary operator on the flat buffer.
fn unary_op(
  a : @tensor.Tensor,
  forward : (Double) -> Double,
  backward : (Double, Double) -> Double,
) -> @tensor.Tensor raise @core.TorchError {
  let n = a.data.length()
  let ad = a.data
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = forward(ad[i])
  }
  @tensor.tracked_output(data, a.shape, a.dtype, a.device, [a], fn(g) {
    let ga = Array::make(n, 0.0)
    for i in 0..<n {
      ga[i] = g[i] * backward(ad[i], data[i])
    }
    @tensor.acc_grad(a, ga)
  })
}

///|
pub fn add_scalar(
  t : @tensor.Tensor,
  v : Double,
) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { x + v }, fn(_, _) { 1.0 })
}

///|
pub fn mul_scalar(
  t : @tensor.Tensor,
  v : Double,
) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { x * v }, fn(_, _) { v })
}

///|
pub fn div_scalar(
  t : @tensor.Tensor,
  v : Double,
) -> @tensor.Tensor raise @core.TorchError {
  if v == 0.0 {
    raise @core.InvalidArgument("division by zero scalar")
  }
  unary_op(t, fn(x) { x / v }, fn(_, _) { 1.0 / v })
}

///|
pub fn pow_scalar(
  t : @tensor.Tensor,
  p : Double,
) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { pow_kernel(x, p) }, fn(x, _) {
    if x == 0.0 {
      0.0
    } else {
      p * pow_kernel(x, p - 1.0)
    }
  })
}

///|
pub fn exp(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { exp_kernel(x) }, fn(_, y) { y })
}

///|
pub fn log(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { if x <= 0.0 { -1.0e30 } else { @numerics.fast_ln(x) } }, fn(
    x,
    _,
  ) {
    if x <= 0.0 {
      0.0
    } else {
      1.0 / x
    }
  })
}

///|
pub fn abs(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { x.abs() }, fn(x, _) { if x < 0.0 { -1.0 } else { 1.0 } })
}

///|
pub fn sqrt(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  // A negative input is a domain error, so it reports as NaN. The earlier
  // `x <= 0.0 -> 0.0` guard was there for the gradient at zero -- `0.5 / sqrt(0)`
  // is infinite -- but it also turned every negative input into a plausible `0`,
  // which is how a diverged parameter disappears at each square root.
  unary_op(t, fn(x) { if x < 0.0 { 0.0 / 0.0 } else { x.sqrt() } }, fn(x, _) {
    if x < 0.0 {
      0.0 / 0.0
    } else if x == 0.0 {
      0.0
    } else {
      0.5 / x.sqrt()
    }
  })
}

///|
/// Elementwise equality mask; returns 1.0/0.0 and does not track gradients.
pub fn equal_mask(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  check_compatible(a, b)
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = numel_of(out_shape)
  let ai = broadcast_index_map(out_shape, a.shape)
  let bi = broadcast_index_map(out_shape, b.shape)
  let data = Array::make(n, 0.0)
  for k in 0..<n {
    data[k] = if a.data[ai[k]] == b.data[bi[k]] { 1.0 } else { 0.0 }
  }
  // 这一支走不到：`data` 的长度就是 `numel_of(out_shape)`，且没有父节点，
  // `tracked_output` 的长度校验不会失败。但「走不到」不等于「崩了就没关系」——
  // 原来的消息是 `"unreachable"`，它一句里有三个空缺：哪个函数、多少元素、原始原因。
  // 哪天 `tracked_output` 的约定变了，拿到这句话的人只能去读源码。
  // S196: 换成能就地看出问题形态的一句话。
  @tensor.tracked_output(data, out_shape, @core.F32, a.device, [], fn(_) { () }) catch {
    e =>
      raise @core.InvalidArgument(
        "equal_mask could not materialise \{n} output values: \{e.to_str()}",
      )
  }
}
