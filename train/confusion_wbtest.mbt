///|
/// A model that always predicts class 0: zero weights mean every logit is just the
/// bias, and the bias says class 0. The matrix then has a hand-checkable shape.
fn class0_model() -> @nn.Linear raise {
  let layer = @nn.Linear::new(2, 2, seed=860)
  let m : &@nn.Module = layer
  let params = m.parameters()
  // parameters() is [weight, bias]; weight first so its two-by-two block is zeroed.
  for p in params {
    for j in 0..<p.numel() {
      p.data[j] = 0.0
    }
  }
  let bias = params[1]
  bias.data[0] = 1.0
  layer
}

///|
/// Two of each class, so every prediction of class 0 is right half the time.
fn four_rows() -> (@tensor.Tensor, @tensor.Tensor) raise {
  let inputs = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    [4, 2],
  )
  let targets = @tensor.Tensor::from_data(
    [0.0, 0.0, 1.0, 1.0],
    [4],
    dtype=@core.DType::I32,
  )
  (inputs, targets)
}

///|
/// The matrix keeps the pairs: a model that never predicts class 1 shows up as a
/// dead column even though accuracy is 0.5.
test "the matrix shows a class that is never predicted" {
  let (inputs, targets) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  let table = confusion_matrix(m, inputs, targets, batch_size=4)
  assert_eq(table.classes(), 2)
  assert_eq(table.total(), 4)
  assert_eq(table.count(0, 0), 2)
  assert_eq(table.count(0, 1), 0)
  assert_eq(table.count(1, 0), 2)
  assert_eq(table.count(1, 1), 0)
  assert_true(table.accuracy() == 0.5)
  assert_true(table.recall(0) == 1.0)
  assert_true(table.recall(1) == 0.0)
  assert_true(table.precision(0) == 0.5)
  assert_true(table.f1(1) == 0.0)
  // macro F1 counts both classes equally, so the dead one costs it half the score.
  assert_true(table.macro_f1() < 0.34)
}

///|
/// A trained model agrees with `evaluate`, and the off-diagonal cells account for
/// exactly the errors accuracy says are there. Two independent counting paths -- one
/// increments a counter per hit, the other counts pairs and sums the diagonal -- so
/// agreeing is evidence that neither is off by a row.
test "the matrix agrees with evaluate" {
  let (inputs, targets) = val_dataset(48)
  let model = val_model(862)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  ignore(fit(m, optimizer, inputs, targets, epochs=40, batch_size=8, seed=1))
  m.set_training(false)
  let table = confusion_matrix(m, inputs, targets, batch_size=8)
  let report = evaluate(m, inputs, targets, batch_size=8)
  assert_eq(table.total(), 48)
  assert_true(table.accuracy() == report.accuracy())
  let errors = table.count(0, 1) + table.count(1, 0)
  assert_true(errors.to_double() == 48.0 - table.accuracy() * 48.0)
  // The split is learnable, so the trained model is mostly on the diagonal.
  assert_true(table.accuracy() > 0.8)
  assert_true(table.macro_f1() > 0.8)
}

///|
/// The table exports with a corner label and one column per class, and out-of-range
/// lookups are zero rather than a crash.
test "the matrix exports as a table" {
  let (inputs, targets) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  let table = confusion_matrix(m, inputs, targets, batch_size=4)
  let lines = table.to_csv().split("\n").collect()
  assert_eq(lines.length(), 3)
  assert_eq(lines[0].to_owned(), "truth\\predicted,0,1")
  assert_eq(lines[1].to_owned(), "0,2,0")
  assert_eq(lines[2].to_owned(), "1,2,0")
  assert_eq(table.count(-1, 0), 0)
  assert_eq(table.count(0, 5), 0)
}
