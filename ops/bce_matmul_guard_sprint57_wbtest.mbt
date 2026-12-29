///|
/// S57: the empty end of the two binary cross entropies, `matmul`'s rank and
/// inner-dimension refusals, and the bias-free `linear`.
///
/// Both BCE forms reduce over every element, so the mean is a division by `n`. An
/// empty input would divide by zero and return NaN from a call that has no
/// meaningful answer -- and NaN then propagates through the rest of a training
/// step, turning one empty batch into a corrupted model. The refusal is the only
/// honest reply.
///
/// `matmul` gets the same treatment for a different reason: broadcasting makes a
/// rank-3 operand *look* usable, and an inner-dimension mismatch is the single most
/// common shape bug. Both messages name the shapes rather than saying "bad shapes".

///|
test "both BCE forms refuse an empty input instead of dividing by zero" {
  let empty = @tensor.zeros([0])
  let empty_target = @tensor.zeros([0])
  let prob = try {
    ignore(bce_loss(empty, empty_target))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(prob, "InvalidArgument: bce_loss needs at least one element")
  let logits = try {
    ignore(bce_with_logits_loss(empty, empty_target))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    logits, "InvalidArgument: bce_with_logits_loss needs at least one element",
  )
  // The one-element cases still produce the value the definition asks for, so the
  // guard is rejecting emptiness and not the shape `[1]`.
  let p = @tensor.Tensor::from_data([0.5], [1])
  let t = @tensor.Tensor::from_data([1.0], [1])
  let loss = bce_loss(p, t)
  assert_true((loss.data[0] - 0.69314718).abs() < 1.0e-4)
  // A logit of zero with a half target is ln 2 by construction: softplus(0) - 0.
  let z = @tensor.zeros([1])
  let half = @tensor.Tensor::from_data([0.5], [1])
  let stable = bce_with_logits_loss(z, half)
  assert_true((stable.data[0] - 0.69314718).abs() < 1.0e-6)
}

///|
test "the two BCE forms name the pair of sizes they were given" {
  let pred = @tensor.Tensor::from_data([0.5, 0.5], [2])
  let three = @tensor.Tensor::from_data([1.0, 1.0, 1.0], [3])
  let prob = try {
    ignore(bce_loss(pred, three))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    prob, "ShapeMismatch: bce_loss expects one target per prediction, got 2 and 3",
  )
  let logits = try {
    ignore(bce_with_logits_loss(pred, three))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    logits, "ShapeMismatch: bce_with_logits_loss expects one target per logit, got 2 and 3",
  )
}

///|
test "matmul refuses a rank-1 operand and a mismatched inner dimension by shape" {
  // 0.1.408 起 rank-3 是合法的（末两轴收缩、左边是批），所以这条判据下移到
  // rank < 2：一个没有"行/列"的 1 维张量仍然无矩阵可乘。
  let vector = @tensor.zeros([2])
  let square = @tensor.zeros([2, 2])
  let rank = try {
    ignore(matmul(vector, square))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(rank, "InvalidArgument: matmul needs at least rank 2, got 1 and 2")
  // [2, 3] x [2, 2]: the inner dimensions are 3 and 2. Reported as a pair, since
  // "which one is wrong" depends on which operand the caller meant to transpose.
  let left = @tensor.zeros([2, 3])
  let inner = try {
    ignore(matmul(left, square))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(inner, "ShapeMismatch: matmul inner dimensions differ: 3 vs 2")
  // With matching inner dimensions the product is the identity on zeros: zero.
  let ok = matmul(left, @tensor.zeros([3, 4]))
  assert_eq(ok.shape[0], 2)
  assert_eq(ok.shape[1], 4)
  assert_eq(ok.data[0], 0.0)
}

///|
test "linear without a bias is exactly the product, and with one it shifts" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let w = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0], [2, 2])
  let bare = linear(x, w, None)
  let product = matmul(x, w)
  assert_eq(bare.data[0], product.data[0])
  assert_eq(bare.data[3], product.data[3])
  let bias = @tensor.Tensor::from_data([10.0, 20.0], [2])
  let shifted = linear(x, w, Some(bias))
  assert_eq(shifted.data[0], 11.0)
  assert_eq(shifted.data[1], 22.0)
  assert_eq(shifted.data[2], 13.0)
  assert_eq(shifted.data[3], 24.0)
}
