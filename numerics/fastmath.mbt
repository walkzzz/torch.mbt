///|
/// `π/4`, the residual-angle scale for the turn-based trigonometric kernels.
let pi_over_4 : Double = @math.PI / 4.0

///|
/// `ln 2`, used to fold the binary exponent back in. Taken from the reference
/// implementation once at module init so the constant is correct to the last
/// bit without a hand-copied literal.
let ln2 : Double = @math.ln(2.0)

///|
/// Above this mantissa the reduction splits at `sqrt(2)` so that the series
/// argument stays below `(sqrt(2) - 1) / (sqrt(2) + 1) ≈ 0.1716`.
const SQRT2 : Double = 1.4142135623730951

///|
/// Neutralizes the sign bit and the exponent field.
const MANTISSA_MASK : Int64 = 0x000FFFFFFFFFFFFFL

///|
/// Exponent field of an IEEE-754 double, before the bias is removed.
const EXP_MASK : Int64 = 0x7FF0000000000000L

///|
/// Bit pattern of a mantissa in `[1, 2)`.
const ONE_BITS : Int64 = 0x3FF0000000000000L

///|
/// `2^54`, used to lift subnormals into the normal range.
const SUBNORMAL_SCALE : Double = 18014398509481984.0

///|
/// Natural logarithm, accurate to ~1e-12 relative and roughly an order of
/// magnitude cheaper than `@math.ln` on this toolchain.
///
/// The input is decomposed into `x = m * 2^k` with `m ∈ [sqrt(1/2), sqrt(2))`
/// by reading the exponent field directly, then `ln(m)` is evaluated through
/// `ln m = 2 atanh((m-1)/(m+1))` with the series truncated after `s^13`.
/// With `|s| ≤ 0.1716` the first omitted term is below `3e-12`.
///
/// Follows IEEE-754 special cases: `ln(0) = -inf`, `ln(x < 0) = NaN`,
/// `ln(+inf) = +inf`, `ln(NaN) = NaN`, and subnormal inputs are scaled by
/// `2^54` before reduction so they do not lose the exponent.
pub fn fast_ln(x : Double) -> Double {
  // NaN test written this way so the compiler does not fold it.
  if x != x {
    return x
  }
  if x <= 0.0 {
    return if x == 0.0 { @double.neg_infinity } else { @double.not_a_number }
  }
  let mut bits = x.reinterpret_as_int64()
  let mut biased = ((bits & EXP_MASK) >> 52).to_int()
  let mut k = 0
  if biased == 0 {
    // Subnormal: lift into the normal range; scaling by a power of two is
    // exact, so the only adjustment needed is on the exponent.
    bits = (x * SUBNORMAL_SCALE).reinterpret_as_int64()
    biased = ((bits & EXP_MASK) >> 52).to_int()
    k = -54
  } else if biased == 0x7FF {
    // +inf (a NaN would have been returned above).
    return x
  }
  let mut m = ((bits & MANTISSA_MASK) | ONE_BITS).reinterpret_as_double()
  k = k + biased - 1023
  if m > SQRT2 {
    m = m * 0.5
    k = k + 1
  }
  let s = (m - 1.0) / (m + 1.0)
  let s2 = s * s
  let mut p = 1.0 / 13.0
  p = 1.0 / 11.0 + s2 * p
  p = 1.0 / 9.0 + s2 * p
  p = 1.0 / 7.0 + s2 * p
  p = 1.0 / 5.0 + s2 * p
  p = 1.0 / 3.0 + s2 * p
  p = 1.0 + s2 * p
  k.to_double() * ln2 + 2.0 * s * p
}

///|
/// `sin(k * π/4)` for `k = 0..7`.
let octant_sin : FixedArray[Double] = [
  0.0, 0.7071067811865476, 1.0, 0.7071067811865476, 0.0, -0.7071067811865476, -1.0,
  -0.7071067811865476,
]

///|
/// `cos(k * π/4)` for `k = 0..7`.
let octant_cos : FixedArray[Double] = [
  1.0, 0.7071067811865476, 0.0, -0.7071067811865476, -1.0, -0.7071067811865476, 0.0,
  0.7071067811865476,
]

///|
/// Polynomial `sin(2πt)`.
///
/// The argument is taken in turns (`t = 0.5` is half a turn), which is how
/// normal sampling uses it: `sin`/`cos` of `2π u` for `u` uniform in `[0, 1)`.
/// Measuring in turns makes the range reduction exact — scaling by 8 is a
/// power-of-two multiply and subtracting the octant leaves a residual that is
/// exact to a few ulps — so no Payne-Hanek reduction is needed. The residual
/// angle is bounded by `π/8`, where the truncated series are good to ~1e-12.
///
/// Prefer `sin_turns`, which dispatches to this or to the platform `libm`
/// depending on the build target.
pub fn fast_sin_turns(t : Double) -> Double {
  let turns = (t - @double.floor(t)) * 8.0
  let mut octant = turns.to_int()
  let mut residual = turns - octant.to_double()
  if residual >= 0.5 {
    residual = residual - 1.0
    octant = octant + 1
  }
  octant = octant & 7
  let a = residual * pi_over_4
  let a2 = a * a
  let sa = a *
    (
      1.0 +
      a2 *
      (
        -1.0 / 6.0 +
        a2 * (1.0 / 120.0 + a2 * (-1.0 / 5040.0 + a2 * (1.0 / 362880.0)))
      )
    )
  let ca = 1.0 +
    a2 * (-0.5 + a2 * (1.0 / 24.0 + a2 * (-1.0 / 720.0 + a2 * (1.0 / 40320.0))))
  let sk = octant_sin[octant]
  let ck = octant_cos[octant]
  sk * ca + ck * sa
}

///|
/// Polynomial `cos(2πt)`; see `fast_sin_turns` for the reduction scheme.
pub fn fast_cos_turns(t : Double) -> Double {
  let turns = (t - @double.floor(t)) * 8.0
  let mut octant = turns.to_int()
  let mut residual = turns - octant.to_double()
  if residual >= 0.5 {
    residual = residual - 1.0
    octant = octant + 1
  }
  octant = octant & 7
  let a = residual * pi_over_4
  let a2 = a * a
  let sa = a *
    (
      1.0 +
      a2 *
      (
        -1.0 / 6.0 +
        a2 * (1.0 / 120.0 + a2 * (-1.0 / 5040.0 + a2 * (1.0 / 362880.0)))
      )
    )
  let ca = 1.0 +
    a2 * (-0.5 + a2 * (1.0 / 24.0 + a2 * (-1.0 / 720.0 + a2 * (1.0 / 40320.0))))
  let sk = octant_sin[octant]
  let ck = octant_cos[octant]
  ck * ca - sk * sa
}

///|
/// `sin(2πt)`, dispatching per build target.
///
/// On native the platform `libm` costs 7-9 ns per call, so the polynomial only
/// adds work; on wasm and js the core implementation is pure MoonBit at
/// ~90-100 ns per call, where the polynomial wins by ~4x. The two are separate
/// functions rather than one returning a pair: a tuple return allocates, which
/// costs more than the trigonometric work it would save.
#cfg(target="native")
pub fn sin_turns(t : Double) -> Double {
  @math.sin(2.0 * @math.PI * t)
}

///|
/// `cos(2πt)`, dispatching per build target; see `sin_turns`.
#cfg(target="native")
pub fn cos_turns(t : Double) -> Double {
  @math.cos(2.0 * @math.PI * t)
}

///|
/// `sin(2πt)` for targets without a fast platform implementation.
#cfg(not(target="native"))
pub fn sin_turns(t : Double) -> Double {
  fast_sin_turns(t)
}

///|
/// `cos(2πt)` for targets without a fast platform implementation.
#cfg(not(target="native"))
pub fn cos_turns(t : Double) -> Double {
  fast_cos_turns(t)
}
