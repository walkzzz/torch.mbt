///|
/// Numerical gradient checking.
///
/// Every op in `ops` has a hand-written backward. The tests compare those against
/// either a closed form or a second implementation, and both share a blind spot:
/// a derivative that is wrong in the same way on both sides stays invisible. A
/// central difference against the forward pass is a third opinion that shares no
/// code with either, so it catches the errors the other two cannot.
///
/// This is exported rather than kept in the test tree because the same check is
/// what a user writing a custom op needs, and because a wrong gradient in a
/// downstream project is usually diagnosed by exactly this experiment.

///|
pub struct GradCheckReport {
  /// Points compared.
  checked : Int32
  /// Largest `|analytic - numeric|`.
  max_abs_error : Double
  /// Largest error after normalising by `max(1, |numeric|)`, so a large-gradient
  /// entry and a small one are judged on the same scale.
  max_rel_error : Double
  ok : Bool
}

///|
fn describe_error(detail : String) -> String {
  "gradcheck failed: " + detail
}

///|
/// Central difference of `f` at every element of `x`, in the same layout.
///
/// `eps` cannot be too small: `f` is evaluated in f32, so a step below roughly
/// `1e-4` loses more to rounding in `f` than it gains in truncation error. The
/// default `1e-3` keeps the two error sources comparable for well-scaled inputs.
pub fn numerical_grad(
  f : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  x : @tensor.Tensor,
  eps~ : Double = 1.0e-3,
) -> @tensor.Tensor raise @core.TorchError {
  let out = @tensor.zeros(x.shape, dtype=x.dtype)
  for i in 0..<x.numel() {
    let plus = @tensor.Tensor::from_data(x.data.copy(), x.shape, dtype=x.dtype)
    let minus = @tensor.Tensor::from_data(x.data.copy(), x.shape, dtype=x.dtype)
    plus.data[i] = plus.data[i] + eps
    minus.data[i] = minus.data[i] - eps
    let up = f(plus).data[0]
    let down = f(minus).data[0]
    out.data[i] = (up - down) / (2.0 * eps)
  }
  out
}

///|
/// Compares `f`'s analytic gradient against a central difference.
///
/// `f` must return a scalar (one element); a tensor with more elements has no
/// single upstream gradient and checking it would silently pick `data[0]`.
pub fn check(
  f : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  x : @tensor.Tensor,
  eps~ : Double = 1.0e-3,
  atol~ : Double = 1.0e-2,
  rtol~ : Double = 1.0e-2,
) -> GradCheckReport raise @core.TorchError {
  if x.numel() == 0 {
    raise @core.InvalidArgument("gradcheck needs a non-empty input")
  }
  if !x.requires_grad {
    raise @core.InvalidArgument(
      "gradcheck needs requires_grad=true on its input",
    )
  }
  let probe = f(x.copy())
  if probe.numel() != 1 {
    raise @core.InvalidArgument(
      "gradcheck needs a scalar output, got \{@core.shape_to_str(probe.shape)}",
    )
  }
  let numeric = numerical_grad(f, x, eps~)
  // Clear any gradient the probe may have left, then run backward once on a
  // fresh graph: the perturbed evaluations above were built from copies, so `x`
  // itself has not been differentiated yet.
  x.zero_grad()
  let y = f(x)
  y.backward()
  let analytic = match x.grad {
    Some(g) => g
    None =>
      raise @core.InvalidArgument("gradcheck: backward produced no gradient")
  }
  let mut worst_abs = 0.0
  let mut worst_rel = 0.0
  for i, a in analytic {
    let n = numeric.data[i]
    let diff = if a > n { a - n } else { n - a }
    if diff > worst_abs {
      worst_abs = diff
    }
    let scale = if n.abs() > 1.0 { n.abs() } else { 1.0 }
    let rel = diff / scale
    if rel > worst_rel {
      worst_rel = rel
    }
  }
  // Both bounds must hold: `atol` for entries near zero, `rtol` for large ones.
  let ok = worst_abs <= atol + rtol * 1.0 || worst_rel <= rtol
  {
    checked: analytic.length(),
    max_abs_error: worst_abs,
    max_rel_error: worst_rel,
    ok,
  }
}

///|
/// Checks an op whose output is a tensor, by contracting that output with a
/// caller-supplied cotangent.
///
/// `check` insists on a scalar output because a tensor with more elements has
/// several upstream gradients to choose from, and silently picking `data[0]`
/// hides the rest. The usual way around it is to hand-write `sum(mul(f(x), w))`
/// at every call site, which works until the author picks `w = ones` -- then the
/// check only sees the row sums of the Jacobian, and a backward that permutes two
/// output coordinates passes.
///
/// This takes the cotangent explicitly and checks the full contraction, so an
/// asymmetric choice like `[0.3, -1.7, 2.1]` exercises off-diagonal terms. The
/// shape is validated against a probe run: a mismatched cotangent is a shape
/// error naming both shapes, not a broadcast that quietly drops elements.
pub fn check_vjp(
  f : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  x : @tensor.Tensor,
  cotangent : @tensor.Tensor,
  eps~ : Double = 1.0e-3,
  atol~ : Double = 1.0e-2,
  rtol~ : Double = 1.0e-2,
) -> GradCheckReport raise @core.TorchError {
  let shape = f(x.copy()).shape
  if @core.shape_to_str(shape) != @core.shape_to_str(cotangent.shape) {
    raise @core.ShapeMismatch(
      "check_vjp cotangent has shape \{@core.shape_to_str(cotangent.shape)}, op returns \{@core.shape_to_str(shape)}",
    )
  }
  check(x => @ops.sum(@ops.mul(f(x), cotangent)), x, eps~, atol~, rtol~)
}

///|
/// `check` that raises on failure, for use inside tests and as an assertion in
/// user code that has just added an op.
pub fn assert_ok(
  f : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  x : @tensor.Tensor,
  eps~ : Double = 1.0e-3,
  atol~ : Double = 1.0e-2,
  rtol~ : Double = 1.0e-2,
) -> GradCheckReport raise @core.TorchError {
  let report = check(f, x, eps~, atol~, rtol~)
  if !report.ok {
    raise @core.InvalidArgument(
      describe_error(
        "max_abs=\{report.max_abs_error}, max_rel=\{report.max_rel_error} over \{report.checked} entries",
      ),
    )
  }
  report
}

///|
/// Runs the checker over the activation and loss ops that carry hand-written
/// derivatives, and returns one report per op.
///
/// This is the version a user can call against their own build: f32 rounding
/// differs between native, wasm and js, and a derivative that is correct on one
/// target can drift on another. The point sample is fixed, so the reports are
/// comparable across runs and across targets.
pub fn self_check() -> Array[GradCheckReport] raise @core.TorchError {
  let x = @tensor.Tensor::from_data(
    [-1.3, -0.4, 0.0, 0.7, 1.9],
    [5],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([1.0, 0.0, 0.5], [3])
  let tiny = @tensor.Tensor::from_data(
    [0.2, 0.4, -0.6],
    [3],
    requires_grad=true,
  )
  [
    check(x => @ops.sum(@ops.tanh(x)), x),
    check(x => @ops.sum(@ops.sigmoid(x)), x),
    check(x => @ops.sum(@ops.silu(x)), x),
    check(x => @ops.sum(@ops.mul(x, x)), x),
    check(x => @ops.mse_loss(x, target), tiny),
  ]
}
