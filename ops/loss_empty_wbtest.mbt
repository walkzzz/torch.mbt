///|
/// The loss functions that keep a scalar are not elementwise: `bce_loss` and
/// `bce_with_logits_loss` already refuse an empty input with
/// `needs at least one element`, because there is no mean of zero terms.
///
/// `cross_entropy` and `nll_loss` did the same reduction but skipped the guard:
/// an empty batch divided zero by zero and returned a `NaN` scalar, which then
/// spreads through every parameter on the next backward pass without raising
/// anything. `nll_loss` also indexed `target.data[i]` for `i < N` without
/// checking the target length, so a stale target tensor crashed it.
///
/// All four losses now share one contract: scalar outputs refuse the empty set
/// with the shape in the message, and the target length is checked before the
/// first element is read.
fn loss_text(f : () -> @tensor.Tensor raise @core.TorchError) -> String {
  try {
    ignore(f())
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    @core.IndexOutOfBounds(m) => m
    _ => "wrong error type"
  }
}

///|
test "cross_entropy refuses an empty batch instead of returning NaN" {
  assert_eq(
    loss_text(() => cross_entropy(@tensor.zeros([0, 3]), @tensor.zeros([0]))),
    "cross_entropy needs at least one sample",
  )
  // Zero classes has no softmax to take, and it also has no `data[0]` to read.
  assert_eq(
    loss_text(() => cross_entropy(@tensor.zeros([2, 0]), @tensor.zeros([2]))),
    "cross_entropy needs at least one class",
  )
}

///|
test "nll_loss refuses an empty batch instead of returning NaN" {
  assert_eq(
    loss_text(() => nll_loss(@tensor.zeros([0, 3]), @tensor.zeros([0]))),
    "nll_loss needs at least one sample",
  )
  assert_eq(
    loss_text(() => nll_loss(@tensor.zeros([2, 0]), @tensor.zeros([2]))),
    "nll_loss needs at least one class",
  )
}

///|
/// A short target used to be read past its end; the length check is what turns
/// that crash into the same message `cross_entropy` already used.
test "nll_loss checks the target length before reading it" {
  assert_eq(
    loss_text(() => nll_loss(@tensor.zeros([2, 3]), @tensor.zeros([1]))),
    "nll_loss expects one target per sample",
  )
  assert_eq(
    loss_text(() => nll_loss(@tensor.zeros([2, 3]), @tensor.zeros([5]))),
    "nll_loss expects one target per sample",
  )
}

///|
/// The happy path is unchanged: a balanced two-class batch gives the softmax
/// cross entropy of a uniform prediction, `ln 2`, and `nll_loss` agrees with it
/// on log-probabilities.
test "the losses still agree on a non-empty batch" {
  let logits = @tensor.zeros([2, 2])
  let ce = cross_entropy(logits, @tensor.zeros([2]))
  assert_true((ce.data[0] - 0.6931471805599453).abs() < 1.0e-6)
  let logp = log_softmax(logits, dim=1)
  let nll = nll_loss(logp, @tensor.zeros([2]))
  assert_true((nll.data[0] - ce.data[0]).abs() < 1.0e-6)
}
