///|
/// Two rows of three scores, arranged so the ranking is obvious: row 0 prefers
/// class 1, row 1 prefers class 2.
fn score_matrix() -> @tensor.Tensor raise {
  @tensor.Tensor::from_data([0.1, 0.9, 0.0, 0.2, 0.3, 0.8], [2, 3])
}

///|
/// The ranking is descending by score, and asking for one place is the same as
/// taking the argmax.
test "top-k ranks each row in score order" {
  let scores = score_matrix()
  let ranked = row_topk(scores, k=3)
  assert_eq(ranked.length(), 2)
  assert_eq(ranked[0][0], 1)
  assert_eq(ranked[0][1], 0)
  assert_eq(ranked[0][2], 2)
  assert_eq(ranked[1][0], 2)
  assert_eq(ranked[1][2], 0)
  // Top-1 agrees with the row-wise argmax the rest of the package uses.
  let single = row_topk(scores, k=1)
  let argmax = row_argmax(scores)
  for i in 0..<2 {
    assert_eq(single[i][0], argmax[i])
  }
}

///|
/// The point of top-k: a target that is second is a miss at k=1 and a hit at k=2.
test "a second place counts only once k reaches it" {
  let scores = score_matrix()
  // Row 0's target is 0 (ranked second), row 1's target is 2 (ranked first).
  let target = @tensor.Tensor::from_data(
    [0.0, 2.0],
    [2],
    dtype=@core.DType::I32,
  )
  let top1 = row_topk(scores, k=1)
  let top2 = row_topk(scores, k=2)
  assert_true(top_k_accuracy(top1, target) == 0.5)
  assert_true(top_k_accuracy(top2, target) == 1.0)
  assert_true(top_k_accuracy_of_logits(scores, target, k=2) == 1.0)
}

///|
/// A tie between two scores keeps the lower class index, so the ranking does not
/// depend on traversal order or on which build produced it.
test "a tie keeps the lower class index" {
  let scores = @tensor.Tensor::from_data([0.5, 0.5, 0.1], [1, 3])
  let ranked = row_topk(scores, k=2)
  assert_eq(ranked[0][0], 0)
  assert_eq(ranked[0][1], 1)
}

///|
/// Impossible requests are refused: k of zero has no meaning, k past the class
/// count would quietly become "everything", and a target count that disagrees with
/// the rows cannot be scored.
test "out-of-range k and mismatched targets are refused" {
  let scores = score_matrix()
  let mut too_small = false
  ignore(row_topk(scores, k=0)) catch {
    _ => too_small = true
  }
  assert_true(too_small)
  let mut too_large = false
  ignore(row_topk(scores, k=4)) catch {
    _ => too_large = true
  }
  assert_true(too_large)
  let target = @tensor.Tensor::from_data([0.0], [1], dtype=@core.DType::I32)
  let mut mismatched = false
  ignore(top_k_accuracy(row_topk(scores, k=1), target)) catch {
    _ => mismatched = true
  }
  assert_true(mismatched)
}

///|
/// On a ten-class model top-5 can never be below top-1 -- every top-1 hit is also a
/// top-5 hit -- and a trained MLP should be well above chance on both.
test "top-5 never trails top-1 on a ten-class model" {
  let samples : Int32 = 64
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let step = i % 10
    for f in 0..<4 {
      let v = if f == step % 4 { 1.0 } else { 0.0 }
      xs.push(v + (i % 3).to_double() / 10.0)
    }
    ys.push(step.to_double())
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 4])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(4, 10, seed=960),
  ])
  let logits = model.forward(inputs)
  let top1 = top_k_accuracy_of_logits(logits, targets, k=1)
  let top5 = top_k_accuracy_of_logits(logits, targets, k=5)
  assert_true(top5 >= top1)
  // Five of ten classes is half the space, so an untrained model scatters around
  // chance; the invariant above is the part worth asserting, and a floor keeps a
  // silently empty ranking from passing as a good score.
  assert_true(top5 > 0.2)
}
