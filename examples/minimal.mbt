///|
/// The three-line forward from README's quick start, in the exact form a reader
/// copies. `scripts/check_quickstart.mjs` diffs the block between the markers
/// against the fenced snippet in the README, so the documented example and the
/// compiled one cannot drift apart.
pub fn quickstart_logits() -> @tensor.Tensor raise @core.TorchError {
  // BEGIN quickstart
  let layer = @nn.Linear::new(4, 3, seed=1)
  let x = @tensor.ones([1, 4])
  let logits = layer.apply(x)
  // END quickstart
  logits
}
