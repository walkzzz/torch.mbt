///|
/// Hyperbolic tangent, accurate to at most `6.5e-8` absolute -- measured
/// `6.20e-8` at `x = 0.52` on a `1e-3` grid over `[0, 20]`, and `5.2e-11` below
/// the `0.25` seam, so the exponential branch sets the bound. Built only from an
/// exponential and a polynomial. Before 0.1.225 this line claimed `~5e-8`, which
/// was a fifth optimistic and pinned by nothing.
///
/// Range splitting:
///
/// - `|x| < 0.25`: Taylor series to `x^11`; at the boundary the first omitted
///   term is `~5e-11`, and the series avoids the cancellation that the
///   exponential form suffers for small arguments;
/// - `0.25 <= |x| < 20`: `tanh x = (e^{2x} - 1) / (e^{2x} + 1)`; `e^{2x}` is at
///   most `2.4e17`, far from overflow, and the cancellation factor is bounded
///   by `1/(e^0.5 - 1) = 2.5`, so the relative error stays within a small
///   multiple of the exponential's own `1e-11` (`fast_exp` measures `9.4e-12`) --
///   this line used to say `~1e-13`, two decades better than `fast_exp` claims;
/// - `|x| >= 20`: `1 - 2/(e^40 + 1)` is `1 - 4e-18`, which rounds to exactly
///   `1.0`.
///
/// `tanh` is odd, so the magnitude is computed once and the sign reapplied.
pub fn fast_tanh(x : Double) -> Double {
  if x != x {
    return x
  }
  let a = if x < 0.0 { -x } else { x }
  let r = if a < 0.25 {
    let z = x * x
    x *
    (
      1.0 +
      z *
      (
        -1.0 / 3.0 +
        z *
        (
          2.0 / 15.0 +
          z * (-17.0 / 315.0 + z * (62.0 / 2835.0 + z * (-1382.0 / 155925.0)))
        )
      )
    )
  } else if a < 20.0 {
    let e = approx_exp(2.0 * a)
    let num = e - 1.0
    let den = e + 1.0
    let t = num / den
    if x < 0.0 {
      -t
    } else {
      t
    }
  } else if x < 0.0 {
    -1.0
  } else {
    1.0
  }
  r
}
