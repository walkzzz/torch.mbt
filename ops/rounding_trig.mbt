///|
/// `floor`, `ceil`, `round`, `sin`, `cos` and `erf` -- the G11 remainder that
/// does not need an axis, a batch or a reduction.
///
/// The three rounding operators come back with a **zero** gradient rather than a
/// refusal: `floor` is piecewise constant, so its derivative is 0 almost
/// everywhere, and at the integer points the answer is 0 by convention (PyTorch
/// does the same). Rounding inside a differentiable pipeline is a real pattern
/// -- quantisation, bucketing, straight-through estimators -- and refusing the
/// backward pass there would force every caller into a hand-built `no_grad`
/// region for no gain.

///|
/// `round`, but with halves going to the even neighbour (banker's rounding):
/// `0.5 -> 0`, `1.5 -> 2`, `2.5 -> 2`, `-0.5 -> 0`, `-2.5 -> -2`.
///
/// Half-to-even is what `torch.round` does, and it is not a detail: half-away
/// rounding biases a sum of many rounded values upward by half a unit per
/// element, which is exactly the error a quantiser or a bucketing key cannot
/// afford. `@math.round` is half-away, so the tie case is handled here.
fn round_half_even(x : Double) -> Double {
  // NaN test written this way so the compiler does not fold it.
  if x != x {
    return x
  }
  if x == 1.0 / 0.0 || x == -1.0 / 0.0 {
    return x
  }
  let fl = x.floor()
  let diff = x - fl
  if diff > 0.5 {
    fl + 1.0
  } else if diff < 0.5 {
    fl
  } else if fl % 2.0 == 0.0 {
    // Tie on an even floor: that is the even neighbour (`.5 -> .0`).
    fl
  } else {
    fl + 1.0
  }
}

///|
pub fn floor(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { x.floor() }, fn(_, _) { 0.0 }, what="floor")
}

///|
pub fn ceil(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { x.ceil() }, fn(_, _) { 0.0 }, what="ceil")
}

///|
pub fn round(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { round_half_even(x) }, fn(_, _) { 0.0 }, what="round")
}

///|
pub fn sin(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { sin_kernel(x) }, fn(x, _) { cos_kernel(x) }, what="sin")
}

///|
pub fn cos(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(t, fn(x) { cos_kernel(x) }, fn(x, _) { -sin_kernel(x) }, what="cos")
}

///|
/// `2 / sqrt(π)`, the derivative of `erf` at the origin.
let two_over_sqrt_pi : Double = 1.1283791670955126

///|
/// `erf`, via the package kernel (see `erf_kernel` for the algorithm and the
/// `1.5e-7` absolute bound). The gradient is exact up to the same `exp` the
/// forward pass uses: `d/dx erf(x) = 2/sqrt(π) e^{-x²}`.
pub fn erf(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  unary_op(
    t,
    fn(x) { erf_kernel(x) },
    fn(x, _) { two_over_sqrt_pi * exp_kernel(-x * x) },
    what="erf",
  )
}
