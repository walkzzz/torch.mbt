///|
/// `ignore_index` on the two classification losses (gap G08 of the 0.1.396
/// audit). Qwen3/minimind-style loops pad `labels` with `-100`; before this the
/// only options were to mask by hand or to raise `IndexOutOfBounds` on `-100`.
///
/// What the tests have to prove, in the order the failure hurts:
///
/// 1. a padded sample changes neither the loss nor the gradient of the row that
///    is padding (a loss that only skips the *count* still feeds a gradient);
/// 2. the mean divides by the surviving samples, not by `N`;
/// 3. the default `-100` keeps the old answers, so no existing caller moves;
/// 4. "every sample is padding" raises instead of answering `NaN`;
/// 5. `nll_loss` follows the same three rules as `cross_entropy`.

///|
test "cross_entropy: a padded row leaves the loss and the gradient alone" {
  // Row 0 is real (class 2), row 1 is padding.
  let logits = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 1.0, 1.0, 1.0],
    [2, 3],
    requires_grad=true,
  )
  let padded = @tensor.Tensor::from_data([2.0, -100.0], [2])
  let loss = cross_entropy(logits, padded, ignore_index=-100)
  // The same computation with the padded row physically removed.
  let single = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let expected = cross_entropy(single, @tensor.Tensor::from_data([2.0], [1]))
  assert_eq(loss.data[0], expected.data[0])
  loss.backward()
  let g = logits.grad.unwrap()
  // Padding row: all three entries zero.
  assert_eq([g[3], g[4], g[5]], [0.0, 0.0, 0.0])
  // Real row: (p - onehot) / 1. The class is the largest logit, so its entry is
  // negative and the two others are positive; the row sums to zero.
  assert_true(g[0] > 0.0)
  assert_true(g[1] > 0.0)
  assert_true(g[2] < 0.0)
  assert_true((g[0] + g[1] + g[2]).abs() < 1.0e-9)
}

///|
test "cross_entropy: the mean divides by the surviving samples" {
  // Both rows identical, one real one padding: the loss equals the one-sample
  // loss, which is only true if the divisor is 1 and not 2.
  let logits = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 1.0, 2.0, 3.0], [2, 3])
  let one_real = cross_entropy(
    logits,
    @tensor.Tensor::from_data([2.0, -100.0], [2]),
    ignore_index=-100,
  )
  let both_real = cross_entropy(
    logits,
    @tensor.Tensor::from_data([2.0, 2.0], [2]),
  )
  assert_eq(one_real.data[0], both_real.data[0])
  assert_true(one_real.data[0] > 0.0)
}

///|
test "cross_entropy: the default ignore_index keeps the old answer" {
  let logits = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let target = @tensor.Tensor::from_data([2.0], [1])
  let implicit = cross_entropy(logits, target)
  let explicit = cross_entropy(logits, target, ignore_index=-100)
  assert_eq(implicit.data[0], explicit.data[0])
  // -100 is outside [0, 3), so a 2-class target of -100 is still padding, never
  // "class -100".
  assert_true(implicit.data[0] > 0.40 && implicit.data[0] < 0.41)
}

///|
test "cross_entropy: every target padded raises instead of NaN" {
  let logits = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let msg = try {
    ignore(
      cross_entropy(
        logits,
        @tensor.Tensor::from_data([-100.0], [1]),
        ignore_index=-100,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: cross_entropy: every target is ignore_index; nothing to train on",
  )
}

///|
test "nll_loss: a padded row leaves the loss and the gradient alone" {
  let log_probs = @tensor.Tensor::from_data(
    [-1.0, -2.0, -3.0, -1.0, -1.0, -1.0],
    [2, 3],
    requires_grad=true,
  )
  let loss = nll_loss(
    log_probs,
    @tensor.Tensor::from_data([1.0, -100.0], [2]),
    ignore_index=-100,
  )
  // One surviving sample, class 1: loss = 2.
  assert_eq(loss.data[0], 2.0)
  loss.backward()
  let g = log_probs.grad.unwrap()
  assert_eq([g[0], g[1], g[2]], [0.0, -1.0, 0.0])
  assert_eq([g[3], g[4], g[5]], [0.0, 0.0, 0.0])
}

///|
test "nll_loss: every target padded raises instead of NaN" {
  let log_probs = @tensor.Tensor::from_data([-1.0, -2.0, -3.0], [1, 3])
  let msg = try {
    ignore(
      nll_loss(
        log_probs,
        @tensor.Tensor::from_data([-100.0], [1]),
        ignore_index=-100,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: nll_loss: every target is ignore_index; nothing to train on",
  )
}

///|
test "ignore_index can name a real class, and then that class is padding" {
  let logits = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 1.0, 1.0, 1.0], [2, 3])
  let target = @tensor.Tensor::from_data([0.0, 2.0], [2])
  // Class 0 is padding, so only row 1 counts.
  let loss = cross_entropy(logits, target, ignore_index=0)
  let single = cross_entropy(
    @tensor.Tensor::from_data([1.0, 1.0, 1.0], [1, 3]),
    @tensor.Tensor::from_data([2.0], [1]),
  )
  assert_eq(loss.data[0], single.data[0])
}
