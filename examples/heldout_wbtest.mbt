///|
/// The split must be disjoint and cover the dataset, and the trained model must
/// actually generalise on the flip-noisy rule.
test "held-out split trains and generalises" {
  let r = heldout_split()
  assert_eq(r.train_samples(), 72)
  assert_eq(r.heldout_samples(), 24)
  assert_true(r.train_accuracy() >= 0.8)
  assert_true(r.heldout_accuracy() >= 0.75)
  assert_true(r.train_loss() > 0.0)
  assert_true(r.heldout_loss() > 0.0)
}

///|
/// Nothing in the path is random at run time: the same call twice gives the same
/// six numbers.
test "held-out measurement is reproducible" {
  let a = heldout_split(epochs=40)
  let b = heldout_split(epochs=40)
  assert_true(a.train_accuracy() == b.train_accuracy())
  assert_true(a.heldout_accuracy() == b.heldout_accuracy())
  assert_true(a.train_loss() == b.train_loss())
  assert_true(a.heldout_loss() == b.heldout_loss())
}
