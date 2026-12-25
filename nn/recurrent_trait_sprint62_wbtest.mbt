///|
/// S62: the recurrent cells' `set_training`.
///
/// `GRUCell` and `LSTMCell` have no dropout and no running statistics, so switching
/// the training flag cannot change a number. That makes `set_training` the easiest
/// method in the package to leave untested -- and also the easiest one to break
/// silently: it is called on every layer whenever a model is switched to eval, so a
/// panic or a stray side effect there would surface only at inference time.
///
/// The two cells are pinned together because they share the trait implementation:
/// one test for a no-op that must stay a no-op.

///|
test "GRUCell's set_training leaves the forward pass alone" {
  let cell = GRUCell::new(3, 2, seed=81)
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let train_out = cell.apply(x)
  let as_module : &Module = cell
  as_module.set_training(false)
  // Same weights, same input, same numbers -- the flag reaches nothing in this cell.
  let eval_out = cell.apply(x)
  for k in 0..<2 {
    assert_eq(train_out.data[k], eval_out.data[k])
  }
  assert_eq(as_module.name(), "GRUCell(in=3, hidden=2)")
}

///|
test "LSTMCell's set_training leaves both outputs alone" {
  let cell = LSTMCell::new(2, 3, seed=83)
  let x = @tensor.Tensor::from_data([0.5, -0.5], [1, 2])
  let (h0, c0) = cell.apply(x)
  let as_module : &Module = cell
  as_module.set_training(false)
  let (h1, c1) = cell.apply(x)
  // Both the hidden state and the cell state have to be untouched, not just the one
  // the caller happens to read first.
  for k in 0..<3 {
    assert_eq(h0.data[k], h1.data[k])
    assert_eq(c0.data[k], c1.data[k])
  }
  assert_eq(as_module.name(), "LSTMCell(in=2, hidden=3)")
  // The flag is also reversible: switching back must not accumulate anything.
  as_module.set_training(true)
  let (h2, _) = cell.apply(x)
  for k in 0..<3 {
    assert_eq(h0.data[k], h2.data[k])
  }
}
