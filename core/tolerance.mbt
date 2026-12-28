///|
/// The relative/absolute error band a computation is allowed to drift within when
/// it runs at `dtype` instead of F64.
///
/// The numbers are the acceptance matrix from the specification: F32
/// `1e-4 / 1e-5`, F16 `1e-2 / 1e-3`, BF16 `5e-2 / 5e-3`. Integer and boolean
/// dtypes carry no slack, because their arithmetic is exact and a mismatch means
/// a real bug rather than rounding.
///
/// Keeping the matrix in one place stops tests from inventing their own bounds:
/// "within F16 tolerance" should mean the same thing everywhere.
pub struct Tolerance {
  rtol : Double
  atol : Double
}

///|
pub fn Tolerance::new(rtol : Double, atol : Double) -> Tolerance {
  { rtol, atol, }
}

///|
pub fn Tolerance::rtol(self : Tolerance) -> Double {
  self.rtol
}

///|
pub fn Tolerance::atol(self : Tolerance) -> Double {
  self.atol
}

///|
/// The documented band for `dtype`.
pub fn DType::tolerance(self : DType) -> Tolerance {
  match self {
    DType::F32 => Tolerance::new(1.0e-4, 1.0e-5)
    // Only the transcendental kernels are inexact at this width; storage keeps
    // every bit, so the band is set by the series truncations (`fast_ln` 3e-12).
    DType::F64 => Tolerance::new(1.0e-11, 1.0e-12)
    DType::F16 => Tolerance::new(1.0e-2, 1.0e-3)
    DType::BF16 => Tolerance::new(5.0e-2, 5.0e-3)
    DType::I32 | DType::I64 | DType::BOOL => Tolerance::new(0.0, 0.0)
  }
}

///|
/// The infinity this build produces, kept in a function so no compiler is tempted
/// to fold it into a literal.
fn positive_infinity() -> Double {
  let one : Double = 1.0
  let zero : Double = 0.0
  one / zero
}

///|
/// `|actual - expected| <= atol + rtol * |expected|`, with the two values a
/// tolerance cannot describe answered first.
///
/// A tolerance is a statement about *rounding*: "this many ulps of drift is
/// acceptable at this dtype". There is no rounding between infinities and none
/// around a `NaN`, so those pairs are decided before the band is consulted:
/// identical values (including `±inf`, `±0`) are allowed, and every other pair
/// that involves a non-finite value is refused.
///
/// Without that step the formula gets both answers backwards. When `expected` is
/// infinite the budget `atol + rtol * |expected|` is infinite too, so `-inf`
/// counts as "within tolerance" of `+inf`; when the two are the same infinity the
/// difference is `NaN` and nothing is within tolerance of it, including itself.
pub fn Tolerance::allows(
  self : Tolerance,
  expected : Double,
  actual : Double,
) -> Bool {
  if actual == expected {
    return true
  }
  let diff = (actual - expected).abs()
  if diff != diff {
    return false
  }
  if diff == positive_infinity() {
    return false
  }
  diff <= self.atol + self.rtol * expected.abs()
}

///|
/// Convenience wrapper: `dtype.tolerance().allows(expected, actual)`.
pub fn DType::within(self : DType, expected : Double, actual : Double) -> Bool {
  self.tolerance().allows(expected, actual)
}

///|
/// The worst relative-or-absolute drift over two equally shaped buffers, i.e. the
/// smallest `rtol` that would accept every element with this `atol`.
///
/// Tests use it to report "how far off" a low-precision run was instead of only
/// asserting a boolean, which is what makes a tolerance failure diagnosable.
///
/// A `NaN` or an unequal infinity anywhere makes the answer an infinity rather
/// than a finite number: `NaN` never compares greater than `worst`, so a loop that
/// only tracks the maximum would report `0` for a buffer that is entirely `NaN` —
/// the most wrong answer this function can give, because it reads as "perfect".
pub fn max_relative_error(
  expected : Array[Double],
  actual : Array[Double],
) -> Double raise TorchError {
  if expected.length() != actual.length() {
    raise InvalidArgument(
      "cannot compare \{expected.length()} values with \{actual.length()}",
    )
  }
  let mut worst = 0.0
  for i, e in expected {
    let a = actual[i]
    if a == e {
      continue
    }
    let diff = (a - e).abs()
    if diff != diff || diff == positive_infinity() {
      return positive_infinity()
    }
    let scale = e.abs().max(1.0)
    let err = diff / scale
    if err > worst {
      worst = err
    }
  }
  worst
}
