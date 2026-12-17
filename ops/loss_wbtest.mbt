///|
/// Storage is f32, so the golden numbers below are read at 1e-6 rather than by
/// equality; every one of them is a closed-form value (`ln 2`, `ln 3`, a
/// softmax entry) rather than another run of the same code.
fn loss_near(a : Double, b : Double) -> Bool {
  (a - b).abs() < 1.0e-6
}

///|
/// `nll_loss` had no test at all: it is a public entry point that the
/// transformer and classifier heads reach for, and both its average and its
/// gradient were unguarded.  The fixture is chosen so the answer is a pair of
/// logarithms that can be written down by hand.
test "nll loss averages the negative log probability of the target" {
  let log_probs = @tensor.Tensor::from_data(
    [
      -0.6931471805599453, -0.6931471805599453, -1.3862943611198906, -0.2876820724517809,
    ],
    [2, 2],
  )
  let target = @tensor.Tensor::from_data([0.0, 1.0], [2])
  let loss = nll_loss(log_probs, target)
  // Row 0 picks the first class (-ln 2) and row 1 the second (-ln 0.75).
  assert_true(
    loss_near(loss.data[0], (0.6931471805599453 + 0.2876820724517809) / 2.0),
  )
}

///|
test "nll loss puts minus one over batch on the target and zero elsewhere" {
  let log_probs = @tensor.Tensor::from_data(
    [
      -0.6931471805599453, -0.6931471805599453, -1.3862943611198906, -0.2876820724517809,
    ],
    [2, 2],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([0.0, 1.0], [2])
  let loss = nll_loss(log_probs, target)
  loss.backward()
  match log_probs.grad {
    None => fail("nll loss produced no gradient")
    Some(g) => {
      // Only the picked class is touched, and it is touched with -1/n; a dense
      // gradient here would mean the one-hot was forgotten.
      assert_true(loss_near(g[0], -0.5))
      assert_eq(g[1], 0.0)
      assert_eq(g[2], 0.0)
      assert_true(loss_near(g[3], -0.5))
    }
  }
}

///|
test "nll loss rejects log probabilities that are not a matrix" {
  let log_probs = @tensor.ones([2, 2, 2])
  let target = @tensor.ones([2])
  let rejected = try {
    ignore(nll_loss(log_probs, target))
    false
  } catch {
    @core.InvalidArgument(msg) =>
      msg == "nll_loss expects [N, C] log-probabilities"
    _ => false
  }
  assert_true(rejected)
}

///|
test "nll loss rejects a class outside the label range" {
  let log_probs = @tensor.ones([2, 2])
  let target = @tensor.Tensor::from_data([0.0, 2.0], [2])
  let rejected = try {
    ignore(nll_loss(log_probs, target))
    false
  } catch {
    @core.IndexOutOfBounds(msg) => msg == "target class 2 outside [0, 2)"
    _ => false
  }
  assert_true(rejected)
}

///|
/// Cross entropy subtracts the row maximum before exponentiating; without that
/// subtraction `exp(1000)` overflows to infinity and the loss becomes NaN.  A
/// row of 1000 and 0 has a closed-form loss of essentially zero, so the test can
/// assert the value rather than merely "not NaN".
test "cross entropy survives logits large enough to overflow the naive form" {
  let logits = @tensor.Tensor::from_data(
    [1000.0, 0.0],
    [1, 2],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([0.0], [1])
  let loss = cross_entropy(logits, target)
  assert_true(loss_near(loss.data[0], 0.0))
  loss.backward()
  match logits.grad {
    None => fail("cross entropy produced no gradient")
    Some(g) => {
      // softmax([1000, 0]) is [1, 0], so the picked class is already exactly
      // right and its gradient is zero while the other class is untouched too.
      assert_true(loss_near(g[0], 0.0))
      assert_true(loss_near(g[1], 0.0))
    }
  }
}

///|
test "cross entropy matches the log-sum-exp form on ordinary logits" {
  let logits = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0],
    [1, 3],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([2.0], [1])
  let loss = cross_entropy(logits, target)
  // ln(e + e^2 + e^3) - 3 = 0.40760596...
  assert_true(loss_near(loss.data[0], 0.4076059644443805))
}

///|
test "cross entropy gradient is the softmax minus the one-hot, over batch" {
  let logits = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0],
    [1, 3],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([2.0], [1])
  let loss = cross_entropy(logits, target)
  loss.backward()
  match logits.grad {
    None => fail("cross entropy produced no gradient")
    Some(g) => {
      assert_true(loss_near(g[0], 0.09003057317038046))
      assert_true(loss_near(g[1], 0.24472847105479764))
      assert_true(loss_near(g[2], -0.33475908258921684))
    }
  }
}

///|
test "cross entropy rejects logits that are not a matrix" {
  let logits = @tensor.ones([3])
  let target = @tensor.ones([3])
  let rejected = try {
    ignore(cross_entropy(logits, target))
    false
  } catch {
    @core.InvalidArgument(msg) => msg == "cross_entropy expects [N, C] logits"
    _ => false
  }
  assert_true(rejected)
}

///|
test "cross entropy rejects a target vector that does not match the batch" {
  let logits = @tensor.ones([2, 3])
  let target = @tensor.ones([3])
  let rejected = try {
    ignore(cross_entropy(logits, target))
    false
  } catch {
    @core.ShapeMismatch(msg) =>
      msg == "cross_entropy expects one target per sample"
    _ => false
  }
  assert_true(rejected)
}

///|
test "cross entropy rejects a class outside the label range" {
  let logits = @tensor.ones([1, 3])
  let target = @tensor.Tensor::from_data([5.0], [1])
  let rejected = try {
    ignore(cross_entropy(logits, target))
    false
  } catch {
    @core.IndexOutOfBounds(msg) => msg == "target class 5 outside [0, 3)"
    _ => false
  }
  assert_true(rejected)
}
