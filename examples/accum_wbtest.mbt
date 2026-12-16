///|
/// The example has to do two things at once: land where the whole-batch step
/// lands, and learn. A driver can pass the first by doing nothing and the second
/// by ignoring the slices, so both are checked.
test "accumulated mlp matches the whole batch and still learns" {
  let run = train_accumulated_mlp(
    samples=64,
    epochs=10,
    batch_size=32,
    micro_batch=8,
  )
  assert_eq(run.batch_size(), 32)
  assert_eq(run.micro_batch(), 8)
  assert_true(run.gap() < 1.0e-6)
  assert_true(run.last_loss() < run.first_loss())
  assert_true(run.accuracy() >= 0.75)
}

///|
/// The degenerate slice size is the same computation, so it has to agree exactly
/// rather than closely -- and at the sizes this example uses, not just at the
/// sizes the unit tests use.
test "whole-size slices reproduce the plain epoch" {
  let run = train_accumulated_mlp(
    samples=48,
    epochs=2,
    batch_size=16,
    micro_batch=16,
  )
  assert_eq(run.gap(), 0.0)
  assert_eq(run.whole_loss(), run.split_loss())
}
