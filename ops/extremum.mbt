///|
/// Elementwise `max(a, b)`, with NumPy broadcasting.
///
/// This is the piece G11 (清单 §5 第 ②) calls out: `maximum(x, 0.0)` is the
/// ReLU-shaped write everyone reaches for, and without it the script either
/// grows a `select` chain or falls back to eager loops.
///
/// Ties and NaN share one rule: **both sides get half the gradient**. Torch does
/// the same for `maximum` (a tie has no winner, and sending the whole gradient
/// left makes the answer depend on argument order). NaN propagates into the
/// value rather than being swallowed by a comparison — `NaN > x` is false in
/// every direction, so "pick the bigger one" would otherwise delete the NaN and
/// report a finite answer.
pub fn maximum(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  extremum(a, b, "maximum", true)
}

///|
/// Elementwise `min(a, b)`. Same tie / NaN rule as `maximum`.
pub fn minimum(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  extremum(a, b, "minimum", false)
}

///|
/// The one broadcast pass behind `maximum` / `minimum`.
///
/// `what` is the operator name in the bool-tensor refusal and nowhere else: the
/// two operators differ only in which side wins, and a second copy of the
/// broadcast + gradient-accumulation loop is a second place for the broadcast to
/// drift (the same reason `cmp_mask` exists for the comparisons).
fn extremum(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  what : String,
  take_bigger : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  require_number(a, what)
  require_number(b, what)
  check_compatible(a, b)
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = numel_of(out_shape)
  // 0.1.456: full-shape operands need no index map — `k` indexes them directly
  // in both the forward and the backward pass (same rule as `binary_op`).
  let ai = optional_broadcast_index_map(out_shape, a.shape)
  let bi = optional_broadcast_index_map(out_shape, b.shape)
  let data = Array::make(n, 0.0)
  // Share of the gradient that goes to `a` at each output position; `b` gets the
  // complement. Materialised in the forward pass so the backward pass does not
  // have to re-derive the broadcast mapping *and* re-compare.
  let share_a = Array::make(n, 0.0)
  for k in 0..<n {
    let ia = match ai {
      Some(m) => m[k]
      None => k
    }
    let ib = match bi {
      Some(m) => m[k]
      None => k
    }
    let av = a.data[ia]
    let bv = b.data[ib]
    let no_winner = av != av || bv != bv || av == bv
    if no_winner {
      // NaN in `a` wins the value slot (NaN must not be replaced by a finite
      // number), NaN in `b` is what propagates otherwise; a plain tie keeps `a`
      // for symmetry with `av >= bv`.
      data[k] = if av != av { av } else { bv }
      share_a[k] = 0.5
    } else {
      let left_wins = if take_bigger { av > bv } else { av < bv }
      data[k] = if left_wins { av } else { bv }
      share_a[k] = if left_wins { 1.0 } else { 0.0 }
    }
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(a.numel(), 0.0)
    let gb = Array::make(b.numel(), 0.0)
    for k in 0..<n {
      let ia = match ai {
        Some(m) => m[k]
        None => k
      }
      let ib = match bi {
        Some(m) => m[k]
        None => k
      }
      let to_a = g[k] * share_a[k]
      ga[ia] = ga[ia] + to_a
      gb[ib] = gb[ib] + (g[k] - to_a)
    }
    @tensor.acc_grad(a, ga)
    @tensor.acc_grad(b, gb)
  })
}
