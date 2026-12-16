///|
/// Numerical gradient checking for a whole module.
///
/// The op-level checks in this package test each derivative in isolation. What
/// they cannot see is the wiring: a `Sequential` that applies its layers in the
/// wrong order, a `Linear` whose weight is used untransposed, a branch that reads
/// a parameter twice. Each of those leaves every op's backward correct and the
/// module's gradient wrong, and the symptom — training that converges slowly or
/// not at all — looks like a hyperparameter problem.
///
/// This perturbs each parameter element of a built module, recomputes the loss
/// through the module's own `forward`, and compares the resulting finite
/// difference against what `backward` accumulated. It is the same experiment as
/// `check`, one level up.
///
/// The loss closure is evaluated from scratch for every perturbation, and the
/// module's state must not change between evaluations. That rules out modules
/// that update running statistics (`BatchNorm2d`) or sample masks (`Dropout`) in
/// training mode: their loss would differ between the `+eps` and `-eps` runs for
/// reasons unrelated to the perturbation.

///|
fn compare_gradients(
  analytic : Array[Double],
  numeric : Array[Double],
  atol : Double,
  rtol : Double,
) -> GradCheckReport {
  let mut worst_abs = 0.0
  let mut worst_rel = 0.0
  for i, a in analytic {
    let n = numeric[i]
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
  {
    checked: analytic.length(),
    max_abs_error: worst_abs,
    max_rel_error: worst_rel,
    ok: worst_abs <= atol + rtol * 1.0 || worst_rel <= rtol,
  }
}

///|
/// One row per parameter tensor, named `param <index> <shape>`.
///
/// Rows are returned rather than thrown so a caller can see which tensor drifted:
/// a module with a bad branch usually has one wrong tensor and several correct
/// ones, and the index says which branch.
pub fn check_module(
  model : &@nn.Module,
  loss : () -> @tensor.Tensor raise @core.TorchError,
  eps~ : Double = 1.0e-3,
  atol~ : Double = 1.0e-2,
  rtol~ : Double = 1.0e-2,
) -> Array[OpCheck] raise @core.TorchError {
  let params = model.parameters()
  if params.is_empty() {
    raise @core.InvalidArgument("check_module needs a module with parameters")
  }
  for p in params {
    if !p.requires_grad {
      raise @core.InvalidArgument(
        "check_module needs parameters with requires_grad=true",
      )
    }
  }
  let probe = loss()
  if probe.numel() != 1 {
    raise @core.InvalidArgument(
      "check_module needs a scalar loss, got \{@core.shape_to_str(probe.shape)}",
    )
  }
  // Analytic pass: one forward/backward over the untouched parameters.
  @tensor.zero_grads(params)
  let objective = loss()
  objective.backward()
  let analytic : Array[Array[Double]] = []
  for p in params {
    // A parameter the loss never touched has an all-zero gradient; recording it
    // as an explicit zero vector (rather than an empty one) keeps the comparison
    // aligned with the numeric side, so a module that is not wired into the loss
    // fails instead of being skipped.
    let grads = if p.grad is Some(g) {
      g.copy()
    } else {
      let zeros : Array[Double] = []
      for _ in 0..<p.numel() {
        zeros.push(0.0)
      }
      zeros
    }
    analytic.push(grads)
  }
  let rows : Array[OpCheck] = []
  for i, p in params {
    let name = "param \{i} \{@core.shape_to_str(p.shape)}"
    let numeric : Array[Double] = []
    for j in 0..<p.numel() {
      let original = p.data[j]
      p.data[j] = original + eps
      let up = loss().data[0]
      p.data[j] = original - eps
      let down = loss().data[0]
      p.data[j] = original
      numeric.push((up - down) / (2.0 * eps))
    }
    let report = compare_gradients(analytic[i], numeric, atol, rtol)
    rows.push({ name, report, note: "", })
  }
  // Leave the module as it was found: the analysis wrote `grad` through backward.
  @tensor.zero_grads(params)
  rows
}

///|
/// `check_module` that raises on the first failing parameter tensor.
pub fn assert_module_check(
  model : &@nn.Module,
  loss : () -> @tensor.Tensor raise @core.TorchError,
  eps~ : Double = 1.0e-3,
  atol~ : Double = 1.0e-2,
  rtol~ : Double = 1.0e-2,
) -> Int32 raise @core.TorchError {
  let rows = check_module(model, loss, eps~, atol~, rtol~)
  for row in rows {
    if !row.ok() {
      raise @core.InvalidArgument(
        "module gradcheck failed at \{row.name()}: max_abs=\{row.report().max_abs_error}, max_rel=\{row.report().max_rel_error}",
      )
    }
  }
  rows.length()
}
