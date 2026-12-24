///|
/// Both BCE doors check the target with an out-of-range test:
/// `t < 0.0 || t > 1.0`. Every comparison against a `NaN` is false, so a `NaN`
/// label is accepted by both.
///
/// Probe before the fix (probability form with `pred = [0.5, 0.5]`,
/// `target = [NaN, 0.0]`): accepted, `loss = NaN`, `grad = [NaN, 1]`. The
/// logits form with `logits = [0, 0]`, `target = [NaN, 1]`: accepted,
/// `loss = NaN`, `grad = [NaN, -0.25]`. Under the same door `1.5`, `-0.5`,
/// `+inf` and `-inf` are all refused, so `NaN` was the only way through.
///
/// A `NaN` label is not a hypothetical: it is what a missing or unparsable
/// annotation becomes after a cast to a float tensor. One such label turns the
/// whole batch's loss into `NaN` — every parameter gets a `NaN` update on the
/// next step — while the gradient array shows only that one entry as `NaN`, so
/// nothing in the output points at the label.
///
/// The range stays the closed `[0, 1]` and the messages stay as they are
/// (`got NaN` is what `\{t}` already prints). Only the form changes: written
/// positively, a `NaN` fails the test.

///|
fn s92_error(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.ShapeMismatch(m) => "ShapeMismatch: " + m
    @core.IoError(m) => "IoError: " + m
    _ => "other"
  }
}

///|
test "both bce doors refuse a NaN target" {
  let nan = 0.0 / 0.0
  let seen : Array[String] = []
  seen.push(
    s92_error(() => {
      let pred = @tensor.Tensor::from_data([0.5, 0.5], [2])
      let target = @tensor.Tensor::from_data([nan, 0.0], [2])
      ignore(bce_loss(pred, target))
    }),
  )
  seen.push(
    s92_error(() => {
      let logits = @tensor.Tensor::from_data([0.0, 0.0], [2])
      let target = @tensor.Tensor::from_data([nan, 1.0], [2])
      ignore(bce_with_logits_loss(logits, target))
    }),
  )
  assert_eq(seen, [
    "InvalidArgument: bce_loss targets must be in [0, 1], got NaN", "InvalidArgument: bce_with_logits_loss targets must be in [0, 1], got NaN",
  ])
}

///|
test "the closed target range still keeps both endpoints" {
  // `t = 1` and `t = 0` are legal labels, and the numbers they produce are the
  // same as before. `pred = 0.8` is asymmetric so the two endpoints give
  // different losses; `p = 0.5` would hide a mix-up.
  let pred = @tensor.Tensor::from_data([0.8], [1], requires_grad=true)
  let one = @tensor.Tensor::from_data([1.0], [1])
  let loss_one = bce_loss(pred, one)
  assert_true((loss_one.data[0] - (0.0 - @math.ln(0.8))).abs() < 1.0e-6)
  loss_one.backward()
  let g = match pred.grad {
    Some(g) => g
    None => abort("bce_loss produced no gradient")
  }
  assert_true((g[0] - (0.8 - 1.0) / (0.8 * 0.2)).abs() < 1.0e-6)

  let zero = @tensor.Tensor::from_data([0.0], [1])
  let loss_zero = bce_loss(pred, zero)
  assert_true((loss_zero.data[0] - (0.0 - @math.ln(0.2))).abs() < 1.0e-6)

  // The logits form keeps its endpoints too: `sigmoid(0) - t` is `-0.5` / `0.5`.
  let logits = @tensor.Tensor::from_data([0.0], [1], requires_grad=true)
  let l1 = bce_with_logits_loss(logits, one)
  assert_true((l1.data[0] - @math.ln(2.0)).abs() < 1.0e-6)
  l1.backward()
  let gl = match logits.grad {
    Some(g) => g
    None => abort("bce_with_logits_loss produced no gradient")
  }
  assert_true((gl[0] - (0.0 - 0.5)).abs() < 1.0e-6)
  let l0 = bce_with_logits_loss(logits, zero)
  assert_true((l0.data[0] - @math.ln(2.0)).abs() < 1.0e-6)

  // And the out-of-range values that were already refused stay refused.
  let out = @tensor.Tensor::from_data([1.5], [1])
  assert_eq(
    s92_error(() => ignore(bce_loss(pred, out))),
    "InvalidArgument: bce_loss targets must be in [0, 1], got 1.5",
  )
  let inf = @tensor.Tensor::from_data([1.0 / 0.0], [1])
  assert_eq(
    s92_error(() => ignore(bce_with_logits_loss(logits, inf))),
    "InvalidArgument: bce_with_logits_loss targets must be in [0, 1], got Infinity",
  )
}
