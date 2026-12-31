///|
/// Vector p-norm along one dimension: `||x||_p = (Σ|x_i|^p)^(1/p)`.
///
/// This is the `norm` G11 still owed: `layer_norm` / `batch_norm` normalise with
/// the L2 norm *inside* a layer, but there was no way to ask for "how long is
/// this row" -- gradient clipping (`clip_grad_norm` computes its own sum of
/// squares), weight-decay bookkeeping, cosine similarity and unit-norm
/// renormalisation all had to rebuild the reduction by hand.
///
/// `p = 1`, `p = 2`, `p = +inf` and every finite `p > 1` are supported. `p < 1`
/// is refused rather than computed: those are not norms (the triangle inequality
/// fails, so `||a + b|| <= ||a|| + ||b||` no longer holds and any "clipping"
/// built on them is not a clipping), and their gradient at `x = 0` is unbounded
/// -- `p = 0.5` sends a zero element to infinity. `p = 0` is refused for the same
/// reason even though torch spells it as "number of non-zeros": that is a count,
/// not a norm, and silently returning a count here would make `clip_grad_norm`
/// divide by a population.
///
/// The empty-axis asymmetry follows `sum` and `max` instead of being invented
/// here: a finite `p` sums over nothing (the norm of the empty vector is `0`,
/// which is what torch answers too), while `p = inf` asks for the maximum of an
/// empty set and is refused.
pub fn norm(
  t : @tensor.Tensor,
  dim~ : Int32 = -1,
  p~ : Double = 2.0,
  keepdim~ : Bool = false,
) -> @tensor.Tensor raise @core.TorchError {
  require_number(t, "norm")
  // NaN test written this way so the compiler does not fold it.
  if p != p {
    raise @core.InvalidArgument("norm p must not be NaN")
  }
  let is_inf = p == 1.0 / 0.0
  // `-inf` and every `p < 1` land here: `-inf < 1.0` is true, so the message
  // covers the negative exponents as well without a second branch.
  if !is_inf && p < 1.0 {
    raise @core.InvalidArgument(
      "norm p must be at least 1: a p-norm with p < 1 is not a norm (the triangle inequality fails) and its gradient at zero is unbounded, got \{p}",
    )
  }
  let d = resolve_dim(dim, t.rank())
  if is_inf && t.shape[d] == 0 {
    raise @core.InvalidArgument(
      "norm with p = inf over an empty dimension is undefined, got shape \{@core.shape_to_str(t.shape)} at dim \{d}",
    )
  }
  let out_shape = reduced_shape(t.shape, d, keepdim)
  let out_strides = @core.contiguous_strides(out_shape)
  let rank = t.shape.length()
  let n = t.numel()
  let m = numel_of(out_shape)
  let data = Array::make(m, 0.0)
  let out_map = Array::make(n, 0)
  // Per-row flags and shares are materialised in the forward pass so the
  // backward pass never re-derives the row mapping *and* re-compares: the same
  // reason `extremum` materialises `share_a`.
  let nan_row = Array::make(m, false)
  let share = Array::make(n, 0.0)
  // 0.1.468: same output-offset odometer as `sum_dim` — `delta[k]` is the
  // change in the row slot `o` when input axis `k` steps by one (`0` on the
  // reduce axis, the mapped output stride elsewhere), so the per-element
  // coordinate array and its `rank` divisions are gone. Row mapping and the
  // ascending-`flat` accumulation order are unchanged, so values and gradients
  // stay bit-for-bit where they were.
  let delta = Array::make(rank, 0)
  for k in 0..<rank {
    if k != d {
      let ok = if keepdim { k } else if k < d { k } else { k - 1 }
      delta[k] = out_strides[ok]
    }
  }
  let coords = Array::make(rank, 0)
  let mut o = 0
  let mut flat = 0
  while flat < n {
    out_map[flat] = o
    let x = t.data[flat]
    let ax = x.abs()
    if ax != ax {
      nan_row[o] = true
    }
    if is_inf {
      if ax > data[o] {
        data[o] = ax
      }
    } else if p == 1.0 {
      data[o] = data[o] + ax
    } else if p == 2.0 {
      data[o] = data[o] + x * x
    } else {
      // `ax >= 0` on every path, so this is the non-negative branch of
      // `pow_kernel` -- no sign juggling for a negative base is reachable.
      data[o] = data[o] + pow_kernel(ax, p)
    }
    flat = flat + 1
    if flat < n {
      let mut k = rank - 1
      while k >= 0 {
        let next = coords[k] + 1
        if next == t.shape[k] {
          coords[k] = 0
          o = o - (t.shape[k] - 1) * delta[k]
          k = k - 1
        } else {
          coords[k] = next
          o = o + delta[k]
          break
        }
      }
    }
  }
  // `p = 2` takes the square root directly: `pow(s, 0.5)` is `sqrt` on some
  // targets and `fast_pow` on others, and `sqrt(25)` must answer exactly `5.0`
  // for a norm to be usable as a comparison key.
  for o in 0..<m {
    if p == 2.0 && !is_inf {
      data[o] = data[o].sqrt()
    } else if !is_inf && p != 1.0 {
      data[o] = pow_kernel(data[o], 1.0 / p)
    }
    if nan_row[o] {
      // A NaN anywhere in the row poisons the whole norm: `p = 2` already has it
      // through `sum`, `p = 1` through `sum |x|`, but `p = inf` would otherwise
      // *swallow* it, because `NaN > v` is false in every direction.
      data[o] = 0.0 / 0.0
    }
  }
  if is_inf {
    // Ties split the gradient evenly, the rule `maximum` / `minimum` already
    // state: the maximum slot has no single winner, and giving it all to the
    // first index would make the answer depend on storage order.
    let ties = Array::make(m, 0)
    let mut f2 = 0
    while f2 < n {
      let o = out_map[f2]
      if data[o].abs() == t.data[f2].abs() && !nan_row[o] {
        ties[o] = ties[o] + 1
      }
      f2 = f2 + 1
    }
    let mut f3 = 0
    while f3 < n {
      let o = out_map[f3]
      if ties[o] > 0 && data[o].abs() == t.data[f3].abs() {
        share[f3] = 1.0 / ties[o].to_double()
      }
      f3 = f3 + 1
    }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(n, 0.0)
    let mut f = 0
    while f < n {
      let o = out_map[f]
      let x = t.data[f]
      let go = g[o]
      let ax = x.abs()
      if nan_row[o] {
        // No direction to report: the row's forward value is already NaN, and a
        // finite gradient here would quietly turn that NaN into a trainable
        // number on the next step.
      } else if is_inf {
        gt[f] = go * sign_of(x) * share[f]
      } else {
        let s = data[o]
        if s == 0.0 {
          // The all-zero row: `||0||_p = 0` and `x / ||x||_p` is `0/0`. Torch
          // answers `0` here too; the alternative is a NaN that would reach
          // every parameter on the next `backward`.
        } else if p == 1.0 {
          gt[f] = go * sign_of(x)
        } else if p == 2.0 {
          gt[f] = go * x / s
        } else {
          gt[f] = go *
            sign_of(x) *
            pow_kernel(ax, p - 1.0) /
            pow_kernel(s, p - 1.0)
        }
      }
      f = f + 1
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
/// `sign`, with `sign(0) = 0` -- the subgradient `norm` uses at a zero element.
///
/// `ops.abs` reports `+1` at zero instead (see `docs/limits.md`), so `norm(p = 1)`
/// and `sum(abs(x))` disagree *exactly* at zero and nowhere else.
fn sign_of(x : Double) -> Double {
  if x > 0.0 {
    1.0
  } else if x < 0.0 {
    -1.0
  } else {
    0.0
  }
}
