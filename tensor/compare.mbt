///|
/// Comparing two tensors is the first thing anyone does after a load, a
/// conversion or a backend switch, and the repository kept growing local helpers
/// for it -- `gap_between` in one test file, a max-relative-error in core, a
/// hand-rolled loop in another. These are the two primitives those were all
/// reaching for.

///|
/// The largest `|a - b|` over the two tensors.
///
/// Shapes and dtypes must match exactly: a comparison that broadcasts or casts
/// would answer a different question than the one asked, so a mismatch is an
/// error rather than a best effort.
///
/// A position that involves `NaN` reports an infinite difference instead of being
/// skipped. `NaN > worst` is false, so a loop that only tracks the maximum used to
/// answer `0` for a buffer that is entirely `NaN` — the one answer that reads as
/// "identical". Zero is kept for a genuine zero, including the pair `(inf, inf)`,
/// where the two values are equal even though `inf - inf` is not a number.
pub fn Tensor::max_abs_diff(
  self : Tensor,
  other : Tensor,
) -> Double raise @core.TorchError {
  self.check_same_layout(other, "max_abs_diff")
  let mut worst = 0.0
  for i in 0..<self.numel() {
    let a = self.data[i]
    let b = other.data[i]
    if a == b {
      continue
    }
    let diff = (a - b).abs()
    if diff != diff || diff == positive_infinity() {
      return positive_infinity()
    }
    if diff > worst {
      worst = diff
    }
  }
  worst
}

///|
/// Element-wise closeness, the check a caller usually wants: `|a - b| <= atol +
/// rtol * |b|` for every element.
///
/// The relative term is against `b`, so the same pair of tensors is judged
/// symmetrically only up to rounding; callers comparing two computed results use
/// the default tolerances, callers comparing against a stored reference pass the
/// tolerance their format guarantees.
///
/// NaN never compares equal, including to itself: a tensor that has gone NaN is
/// not "close" to anything, and a check that silently ignores it is how a broken
/// run gets archived as a reference.
///
/// Equal infinities *are* close, and opposite ones are not. The tolerance band
/// cannot decide that on its own — `|b|` is infinite, so the band is infinite too
/// and `-inf` would pass against `+inf` — so a pair is settled before the band is
/// consulted: identical (including `±inf`) is close, any other pair with a
/// non-finite member is not.
pub fn Tensor::allclose(
  self : Tensor,
  other : Tensor,
  atol~ : Double = 1.0e-5,
  rtol~ : Double = 1.0e-5,
) -> Bool raise @core.TorchError {
  self.check_same_layout(other, "allclose")
  for i in 0..<self.numel() {
    let a = self.data[i]
    let b = other.data[i]
    if a == b {
      continue
    }
    let diff = (a - b).abs()
    if diff != diff || diff == positive_infinity() {
      return false
    }
    let scale = b.abs()
    if diff > atol + rtol * scale {
      return false
    }
  }
  true
}

///|
fn Tensor::check_same_layout(
  self : Tensor,
  other : Tensor,
  what : String,
) -> Unit raise @core.TorchError {
  if @core.shape_to_str(self.shape) != @core.shape_to_str(other.shape) {
    raise @core.ShapeMismatch(
      "\{what} needs equal shapes: \{@core.shape_to_str(self.shape)} vs \{@core.shape_to_str(other.shape)}",
    )
  }
  if self.dtype != other.dtype {
    raise @core.DTypeMismatch("\{what} needs equal dtypes")
  }
}
