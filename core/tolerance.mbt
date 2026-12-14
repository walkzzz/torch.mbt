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
    DType::F16 => Tolerance::new(1.0e-2, 1.0e-3)
    DType::BF16 => Tolerance::new(5.0e-2, 5.0e-3)
    DType::I32 | DType::I64 | DType::BOOL => Tolerance::new(0.0, 0.0)
  }
}

///|
/// `|actual - expected| <= atol + rtol * |expected|`.
///
/// The relative term scales with the value, so a large activation gets a large
/// absolute budget while a value near zero falls back to `atol` — the asymmetry
/// is deliberate, matching how the reference implementations compare outputs.
pub fn Tolerance::allows(
  self : Tolerance,
  expected : Double,
  actual : Double,
) -> Bool {
  let diff = (actual - expected).abs()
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
    let diff = (actual[i] - e).abs()
    let scale = e.abs().max(1.0)
    let err = diff / scale
    if err > worst {
      worst = err
    }
  }
  worst
}
