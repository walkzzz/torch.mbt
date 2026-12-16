///|
/// Train → export → serve.
///
/// The assertion that matters is the prediction agreement: a bundle whose weights
/// land in the wrong slot, or whose transpose is missing, still loads and still
/// returns a tensor of the right shape -- it just answers a different question.
/// Comparing the module's own output against the reloaded bundle's output is the
/// only check that covers the handoff.

///|
test "a trained model serves the same predictions from its bundle" {
  let report = train_and_export(steps=60)
  inspect(report.final_loss < report.initial_loss, content="true")
  inspect(report.max_abs_diff, content="0")
  inspect(report.weights, content="4")
  inspect(report.bundle_length > 0, content="true")
}

///|
test "serving does not depend on training length" {
  // A shorter run produces different weights, and the bundle must track them
  // rather than caching something from the longer run.
  let short = train_and_export(steps=5)
  let long = train_and_export(steps=40)
  inspect(short.max_abs_diff, content="0")
  inspect(long.max_abs_diff, content="0")
  inspect(short.final_loss != long.final_loss, content="true")
}
