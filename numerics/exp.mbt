///|
/// `2^e` for `e` in `[-1022, 1023]`, built from the IEEE-754 exponent field.
///
/// Exact over that range; the caller guarantees normal results, which is why
/// the exponentials below split their exponent into two halves instead of
/// trying to build a subnormal scale in one step.
fn pow2(e : Int32) -> Double {
  ((e.to_int64() + 1023L) << 52).reinterpret_as_double()
}

///|
/// `1/ln 2`, the exponent-reduction factor for the kernels below.
let inv_ln2 : Double = 1.4426950408889634

///|
/// High half of `ln 2` (24 significant bits), chosen so `k * ln2_hi` is exact
/// for every `|k| < 2^30`, leaving the low half to carry the residual.
let ln2_hi : Double = 0.6931471803691238

///|
/// Low half of `ln 2`: `ln 2 - ln2_hi`.
let ln2_lo : Double = 1.9082149292705877e-10

///|
/// Largest argument whose exponential is finite (`ln DBL_MAX`).
let exp_max : Double = 709.782712893384

///|
/// Smallest argument that does not round to zero (`ln 2^-1074`).
let exp_min : Double = -745.1332191019411

///|
/// Scale `p` by `2^k`, splitting the exponent so both halves stay normal.
///
/// `k` can reach -1075 near the underflow boundary, where `2^k` on its own is
/// not representable; two normal halves keep it exact until the final
/// multiply, which rounds to the nearest subnormal exactly as the exact
/// product would.
fn scale_by_pow2(p : Double, k : Int32) -> Double {
  p * pow2(k - k / 2) * pow2(k / 2)
}

///|
/// Exponential, accurate to at most `1e-11` relative -- measured `9.4e-12` at
/// `x = -595.76` on a `1e-2` grid over `[-700, 700]`, held there by
/// `precision_bounds_sprint76_wbtest.mbt`.
///
/// Reduction uses `k = round(x / ln2)` with the split `ln2_hi + ln2_lo`, so
/// the residual satisfies `|r| <= 0.347` and `x - k ln2` is formed without
/// cancellation. `exp(r)` is a degree-9 Taylor polynomial; at that radius the
/// first omitted term is below `7e-12`. Saturates like IEEE-754: `+inf` above
/// `exp_max`, `0` below `exp_min`, NaN passes through.
///
/// The reduction is written out rather than factored into a helper returning
/// `(k, r)`: a tuple return allocates on native, and that costs more than the
/// arithmetic it would save.
pub fn fast_exp(x : Double) -> Double {
  if x != x {
    return x
  }
  if x > exp_max {
    return @double.infinity
  }
  if x < exp_min {
    return 0.0
  }
  let y = x * inv_ln2
  let n = y.to_int()
  let frac = y - n.to_double()
  let k = if frac > 0.5 { n + 1 } else if frac < -0.5 { n - 1 } else { n }
  let kd = k.to_double()
  let r = x - kd * ln2_hi - kd * ln2_lo
  let mut p = 1.0 / 362880.0
  p = 1.0 / 40320.0 + r * p
  p = 1.0 / 5040.0 + r * p
  p = 1.0 / 720.0 + r * p
  p = 1.0 / 120.0 + r * p
  p = 1.0 / 24.0 + r * p
  p = 1.0 / 6.0 + r * p
  p = 0.5 + r * p
  p = 1.0 + r * p
  p = 1.0 + r * p
  scale_by_pow2(p, k)
}

///|
/// Exponential aimed at `f32` tensors: degree-6 polynomial, relative error at
/// most `1.7e-7` -- measured `1.61e-7` at `x = -2.43` on a `1e-3` grid over
/// `[-80, 20]`, so about 1.4x the resolution of the `f32` storage itself
/// (`1.19e-7`) and two decades inside the `1e-4` tolerance. The bound is held by
/// `precision_bounds_sprint76_wbtest.mbt`; before 0.1.225 this line claimed
/// `~1.2e-7`, which was a quarter optimistic and pinned by nothing.
///
/// The reference `@math.exp` costs ~22 ns on wasm; this is ~1.5x cheaper
/// there and slightly cheaper on native, which matters because softmax and
/// cross-entropy spend most of their time in it. Same saturation and special
/// cases as `fast_exp`.
pub fn approx_exp(x : Double) -> Double {
  if x != x {
    return x
  }
  if x > exp_max {
    return @double.infinity
  }
  if x < exp_min {
    return 0.0
  }
  let y = x * inv_ln2
  let n = y.to_int()
  let frac = y - n.to_double()
  let k = if frac > 0.5 { n + 1 } else if frac < -0.5 { n - 1 } else { n }
  let kd = k.to_double()
  let r = x - kd * ln2_hi - kd * ln2_lo
  let mut p = 1.0 / 720.0
  p = 1.0 / 120.0 + r * p
  p = 1.0 / 24.0 + r * p
  p = 1.0 / 6.0 + r * p
  p = 0.5 + r * p
  p = 1.0 + r * p
  p = 1.0 + r * p
  scale_by_pow2(p, k)
}
