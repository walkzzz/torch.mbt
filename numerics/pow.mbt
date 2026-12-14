///|
/// `x^y` via `exp(y ln x)`, accurate to ~1e-10 relative over the range the
/// operators use.
///
/// Special cases follow IEEE-754 `pow`: `x^0 = 1` for every `x` (including
/// `0^0` and `NaN^0`), `0^y` is `0` for `y > 0` and `+inf` for `y < 0`, and any
/// `NaN` operand yields `NaN`.
///
/// Negative bases are delegated to `@math.pow`: the sign depends on whether the
/// exponent is an integer or an odd/even rational, and no operator in this
/// library differentiates powers of negative values, so the extra branch would
/// only buy correctness the callers never need.
///
/// Uses the higher-order `fast_exp` (not `approx_exp`): a general exponent
/// compounds the reduction error through `y ln x`, and this path only serves
/// exponents outside the `0/0.5/1/2/3` fast paths.
pub fn fast_pow(x : Double, y : Double) -> Double {
  if y == 0.0 {
    return 1.0
  }
  if x != x || y != y {
    return @double.not_a_number
  }
  if x == 0.0 {
    return if y > 0.0 { 0.0 } else { @double.infinity }
  }
  if x < 0.0 {
    return @math.pow(x, y)
  }
  fast_exp(y * fast_ln(x))
}
