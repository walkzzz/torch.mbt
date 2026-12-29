///|
/// S244 / G09: `padding_idx` -- a row that is a placeholder, not a word.
///
/// Two promises, kept in two different places:
///   1. the row starts at zero (`Embedding::new`), so a pad position adds nothing
///      to a sum over the sequence;
///   2. the row never receives a gradient (`embedding_gather`), so training
///      cannot move it away from zero.
///
/// The second one is the one that matters and the one that used to be missing:
/// `Embedding` had no way to say "row 0 is `<pad>`", so every pad position in a
/// batch scattered `d/dE` into row 0 and the table learned a vector for a token
/// that is not a token.

///|
test "s244 padding row starts at zero and the rest does not" {
  let emb = Embedding::new(4, 3, seed=7, padding_idx=0)
  assert_eq(emb.padding(), 0)
  for d in 0..<3 {
    assert_eq(emb.table().at([0, d]), 0.0)
  }
  let mut any_nonzero = false
  for d in 0..<3 {
    if emb.table().at([1, d]) != 0.0 {
      any_nonzero = true
    }
  }
  assert_true(any_nonzero)
}

///|
test "s244 the padding row takes no gradient while the others do" {
  let emb = Embedding::new(3, 2, seed=11, padding_idx=0)
  let idx = @tensor.Tensor::from_data([0.0, 1.0, 1.0], [3])
  let out = emb.apply(idx)
  @ops.sum(out).backward()
  let g = emb.table().grad.unwrap()
  // Two lookups of row 1, each contributing ones: 2.0 per element.
  assert_eq(g[2], 2.0)
  assert_eq(g[3], 2.0)
  // The two pad lookups contribute nothing, rather than 2.0.
  assert_eq(g[0], 0.0)
  assert_eq(g[1], 0.0)
}

///|
test "s244 without padding_idx every row takes its gradient" {
  let emb = Embedding::new(3, 2, seed=11)
  assert_eq(emb.padding(), -1)
  let idx = @tensor.Tensor::from_data([0.0, 1.0], [2])
  @ops.sum(emb.apply(idx)).backward()
  let g = emb.table().grad.unwrap()
  assert_eq(g[0], 1.0)
  assert_eq(g[2], 1.0)
}

///|
test "s244 a padding_idx outside the table is refused, not ignored" {
  let err = try {
    ignore(Embedding::new(3, 2, padding_idx=5))
    ""
  } catch {
    @core.IndexOutOfBounds(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("padding_idx 5"))
  // `-2` would name no row and would compare false against every index, i.e. a
  // guard that looks installed and never fires.
  let err2 = try {
    ignore(Embedding::new(3, 2, padding_idx=-2))
    ""
  } catch {
    @core.IndexOutOfBounds(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err2.contains("padding_idx -2"))
}

///|
test "s244 the gather itself keeps the promise, without nn" {
  let weight = @tensor.Tensor::from_data(
    [1.0, 1.0, 2.0, 2.0],
    [2, 2],
    requires_grad=true,
  )
  let idx = @tensor.Tensor::from_data([0.0, 1.0], [2])
  let y = @ops.embedding_gather(weight, idx, padding_idx=0)
  @ops.sum(y).backward()
  let g = weight.grad.unwrap()
  assert_eq(g[0], 0.0)
  assert_eq(g[1], 0.0)
  assert_eq(g[2], 1.0)
  assert_eq(g[3], 1.0)
}

///|
test "s244 a training step leaves the padding row at zero" {
  let emb = Embedding::new(4, 3, seed=5, padding_idx=3)
  let idx = @tensor.Tensor::from_data([3.0, 2.0], [2])
  // A plain SGD step, written out: `nn` does not depend on `optim` and this test
  // is about the gradient, not the scheduler.
  for _ in 0..<3 {
    emb.table().zero_grad()
    @ops.sum(emb.apply(idx)).backward()
    let g = emb.table().grad.unwrap()
    for i in 0..<emb.table().numel() {
      emb.table().set_at([i / 3, i % 3], emb.table().data[i] - 1.0 * g[i])
    }
  }
  // Row 3 saw three pad lookups and three steps: no gradient, so no movement.
  for d in 0..<3 {
    assert_eq(emb.table().at([3, d]), 0.0)
  }
}
