///|
/// A `BOOL` tensor is a mask, not a number.
///
/// Before this check, `bool` went through the arithmetic path and came back
/// quantised to 0/1 by the output dtype: `mul_scalar(mask, -1.0)` then
/// `add_scalar(1.0)` — the natural way to write `1 - mask` — returned all ones,
/// because `-1` quantised to `1` and `1 + 1` quantised to `1`. Nothing raised, and
/// the mask that came out looked like a mask. Refusing is the only cheap answer:
/// 0/1 arithmetic has no meaning anyone asked for, and the caller who really wants
/// numbers can say `to_dtype(f32)`.
///
/// `what` names the call, because "arithmetic on bool failed" leaves the reader
/// guessing which of the five entry points they hit.
fn require_number(
  t : @tensor.Tensor,
  what : String,
) -> Unit raise @core.TorchError {
  if t.dtype == @core.BOOL {
    raise @core.InvalidArgument(
      "\{what} on a bool tensor is not defined: bool is a mask, not a number; convert it with to_dtype(f32) first",
    )
  }
}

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
  what~ : String = "arithmetic",
) -> @tensor.Tensor raise @core.TorchError {
  require_number(a, what)
  require_number(b, what)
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
  // 0.1.455: an operand that already has the output shape needs no index map —
  // its map would be the identity `0..n-1`, so reading `k` directly skips one
  // `n`-entry allocation and fill (and, for the common bias add `[rows, n] + [n]`,
  // leaves only the shorter operand's map to build, now with the odometer walk
  // in `broadcast_index_map`). Shapes stay checked before this point, so the map
  // is only built after `broadcast_shape` accepted the pair. 0.1.456 moves the
  // `None`/`Some` choice into `optional_broadcast_index_map` (shared with the
  // comparison masks below).
  let ai = optional_broadcast_index_map(out_shape, a.shape)
  let bi = optional_broadcast_index_map(out_shape, b.shape)
  let ad = a.data
  let bd = b.data
  for k in 0..<n {
    let ia = match ai {
      Some(m) => m[k]
      None => k
    }
    let ib = match bi {
      Some(m) => m[k]
      None => k
    }
    data[k] = forward(ad[ia], bd[ib])
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(ad.length(), 0.0)
    let gb = Array::make(bd.length(), 0.0)
    for k in 0..<n {
      let ia = match ai {
        Some(m) => m[k]
        None => k
      }
      let ib = match bi {
        Some(m) => m[k]
        None => k
      }
      let (da, db) = backward(g[k], ad, ia, bd, ib)
      ga[ia] = ga[ia] + da
      gb[ib] = gb[ib] + db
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
  binary_op(a, b, fn(x, y) { x + y }, fn(g, _, _, _, _) { (g, g) }, what="add")
}

///|
pub fn sub(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  binary_op(a, b, fn(x, y) { x - y }, fn(g, _, _, _, _) { (g, -g) }, what="sub")
}

///|
pub fn mul(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  binary_op(
    a,
    b,
    fn(x, y) { x * y },
    fn(g, av, ia, bv, ib) { (g * bv[ib], g * av[ia]) },
    what="mul",
  )
}

///|
pub fn div(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  binary_op(
    a,
    b,
    fn(x, y) { x / y },
    fn(g, av, ia, bv, ib) { (g / bv[ib], -g * av[ia] / (bv[ib] * bv[ib])) },
    what="div",
  )
}

///|
pub fn neg(a : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(a, fn(x) { -x }, fn(_, _) { -1.0 }, what="neg")
}

///|
/// Unary operator on the flat buffer.
fn unary_op(
  a : @tensor.Tensor,
  forward : (Double) -> Double,
  backward : (Double, Double) -> Double,
  what~ : String = "arithmetic",
) -> @tensor.Tensor raise @core.TorchError {
  require_number(a, what)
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
  unary_op(t, fn(x) { x + v }, fn(_, _) { 1.0 }, what="add_scalar")
}

///|
/// `t - v`, elementwise. The gradient is `1`, not `-1`: the scalar is a constant, so
/// only the tensor's side moves — the same reason `add_scalar` has no subtraction
/// in its backward.
pub fn sub_scalar(
  t : @tensor.Tensor,
  v : Double,
) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { x - v }, fn(_, _) { 1.0 }, what="sub_scalar")
}

///|
pub fn mul_scalar(
  t : @tensor.Tensor,
  v : Double,
) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { x * v }, fn(_, _) { v }, what="mul_scalar")
}

///|
pub fn div_scalar(
  t : @tensor.Tensor,
  v : Double,
) -> @tensor.Tensor raise @core.TorchError {
  if v == 0.0 {
    raise @core.InvalidArgument("division by zero scalar")
  }
  unary_op(t, fn(x) { x / v }, fn(_, _) { 1.0 / v }, what="div_scalar")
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
/// The one comparison pass behind every mask producer.
///
/// All five comparisons (`equal` / `less` / `greater` / `less_equal` /
/// `greater_equal`) differ only in the predicate, so the broadcast, the index
/// maps and the materialisation message live here once. Five copies of this loop
/// would be five places for the broadcast to drift, and the drift would show up
/// as a mask that is the wrong *shape* for exactly one comparison -- the kind of
/// difference no numerical test notices, because the numbers it does produce are
/// correct.
///
/// `what` is the operator name in the materialisation message; the message has to
/// name the call the caller made, not the helper it went through.
fn cmp_mask(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  tap : (Double, Double) -> Bool,
  what : String,
) -> @tensor.Tensor raise @core.TorchError {
  check_compatible(a, b)
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = numel_of(out_shape)
  // 0.1.456: a full-shape operand compares against itself element by element —
  // no index map, `k` is the index on both sides. `x < x` style shapes
  // (`equal_mask(x, x)`) are now allocation-free.
  let ai = optional_broadcast_index_map(out_shape, a.shape)
  let bi = optional_broadcast_index_map(out_shape, b.shape)
  let data = Array::make(n, 0.0)
  for k in 0..<n {
    let ia = match ai {
      Some(m) => m[k]
      None => k
    }
    let ib = match bi {
      Some(m) => m[k]
      None => k
    }
    data[k] = if tap(a.data[ia], b.data[ib]) { 1.0 } else { 0.0 }
  }
  materialise_cmp(data, out_shape, n, a.device, what)
}

///|
/// Elementwise equality mask; returns 1.0/0.0 and does not track gradients.
pub fn equal_mask(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  cmp_mask(a, b, fn(x, y) { x == y }, "equal_mask")
}

///|
/// Elementwise `<` mask: 1.0 where `a < b`, 0.0 elsewhere.
///
/// A comparison with `NaN` is false on every side, `<=` and `>=` included: that
/// is what makes `less(x, y) == !greater_equal(x, y)` hold for ordinary values
/// and *not* hold for `NaN` — the pair that catches a `<` written as `!>=`.
pub fn less(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  cmp_mask(a, b, fn(x, y) { x < y }, "less")
}

///|
/// Elementwise `>` mask: 1.0 where `a > b`, 0.0 elsewhere.
pub fn greater(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  cmp_mask(a, b, fn(x, y) { x > y }, "greater")
}

///|
/// Elementwise `<=` mask. Distinct from `greater` negated at `NaN`, which is the
/// reason this is a kernel and not a caller-side negation.
pub fn less_equal(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  cmp_mask(a, b, fn(x, y) { x <= y }, "less_equal")
}

///|
/// Elementwise `>=` mask. Distinct from `less` negated at `NaN`.
pub fn greater_equal(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  cmp_mask(a, b, fn(x, y) { x >= y }, "greater_equal")
}

///|
/// Materialises the mask buffer, keeping S196's message shape for every caller.
///
/// This branch is unreachable — `data` is `numel_of(out_shape)` long and the
/// output has no parents — but "unreachable" is not "harmless": the message names
/// which comparison failed, how many values it wanted, and the original reason,
/// so the day the `tracked_output` contract changes the reader does not have to
/// open the source.
fn materialise_cmp(
  data : Array[Double],
  out_shape : Array[Int32],
  n : Int32,
  device : @core.Device,
  what : String,
) -> @tensor.Tensor raise @core.TorchError {
  @tensor.tracked_output(data, out_shape, @core.F32, device, [], fn(_) { () }) catch {
    e =>
      raise @core.InvalidArgument(
        "\{what} could not materialise \{n} output values: \{e.to_str()}",
      )
  }
}
