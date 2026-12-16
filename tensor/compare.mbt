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
pub fn Tensor::max_abs_diff(
  self : Tensor,
  other : Tensor,
) -> Double raise @core.TorchError {
  self.check_same_layout(other, "max_abs_diff")
  let mut worst = 0.0
  for i in 0..<self.numel() {
    let a = self.data[i]
    let b = other.data[i]
    let diff = if a > b { a - b } else { b - a }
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
    let diff = if a > b { a - b } else { b - a }
    if !(diff == diff) {
      return false
    }
    let scale = if b > 0.0 { b } else { -b }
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
