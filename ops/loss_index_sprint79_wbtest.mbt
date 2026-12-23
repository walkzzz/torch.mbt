///|
/// S79: the two losses pick a class with `to_int` and check the range of the
/// truncated result.
///
/// `to_int` truncates toward zero, so `3.5` became class `3` and `-0.5` became
/// class `0`. The second one is the dangerous one: `-0.5` is out of range, but
/// the check ran on the truncated `0`, which is not, so an off-by-a-half label
/// bug -- a target built from a float CSV column, a `mean` target, a mis-scaled
/// one-hot -- trained happily on class 0 and produced a plausible loss.
///
/// `ops/embed.mbt` and `ops/gather.mbt` already refuse exactly this: "an index
/// tensor holds integers. `to_int` alone truncates 3.5 to 3 and maps NaN to 0,
/// which reads a real row on an id that names no row at all." The two losses are
/// the same kind of index and had no such check.
///
/// Integral targets keep the old messages byte for byte (`target class 5 outside
/// [0, 3)`), because the range check now runs on the value itself and a whole
/// number prints the same either way.

///|
test "cross_entropy refuses a fractional target instead of taking the class below it" {
  let logits = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let fractional = @tensor.Tensor::from_data([1.5], [1])
  let msg = try {
    ignore(cross_entropy(logits, fractional))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: cross_entropy target class 1.5 is not an integer",
  )
}

///|
test "a negative fractional target is not class zero" {
  let logits = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let below = @tensor.Tensor::from_data([-0.5], [1])
  let msg = try {
    ignore(cross_entropy(logits, below))
    ""
  } catch {
    e => e.to_str()
  }
  // Before the check this returned 1.4076 -- the loss of class 0 -- without
  // raising anything at all. `-0.5` is both fractional and negative; the
  // integrality test runs first, as it does in `embed`/`gather`, so the sentence
  // names the more basic problem.
  assert_eq(
    msg, "InvalidArgument: cross_entropy target class -0.5 is not an integer",
  )
}

///|
test "nll_loss refuses the same two targets" {
  let log_probs = @tensor.Tensor::from_data([-1.0, -2.0, -3.0], [1, 3])
  let fractional = @tensor.Tensor::from_data([2.5], [1])
  let frac = try {
    ignore(nll_loss(log_probs, fractional))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    frac, "InvalidArgument: nll_loss target class 2.5 is not an integer",
  )
  let below = @tensor.Tensor::from_data([-0.25], [1])
  let neg = try {
    ignore(nll_loss(log_probs, below))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    neg, "InvalidArgument: nll_loss target class -0.25 is not an integer",
  )
}

///|
test "a NaN target names no class" {
  let logits = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let bad = @tensor.Tensor::from_data([0.0 / 0.0], [1])
  let msg = try {
    ignore(cross_entropy(logits, bad))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: cross_entropy target class NaN is not an integer",
  )
}

///|
test "whole-number targets keep the old messages and the old numbers" {
  let logits = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let as_f32 = @tensor.Tensor::from_data([1.0], [1])
  let as_i32 = @tensor.Tensor::from_data([1.0], [1], dtype=@core.DType::I32)
  let a = cross_entropy(logits, as_f32)
  let b = cross_entropy(logits, as_i32)
  assert_eq(a.data[0], b.data[0])
  // Hand-computed 3 + ln(1 + e^-1 + e^-2) - 2 = 1.4076059644443801, but the loss
  // carries the logits' dtype (f32), so the stored number is its f32 neighbour --
  // hence a tolerance, not an equality against a literal.
  let analytic = 1.4076059644443801
  let diff = if a.data[0] > analytic {
    a.data[0] - analytic
  } else {
    analytic - a.data[0]
  }
  assert_true(diff < 1.0e-6)
  let above = @tensor.Tensor::from_data([5.0], [1])
  let msg = try {
    ignore(cross_entropy(logits, above))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "IndexOutOfBounds: target class 5 outside [0, 3)")
}
