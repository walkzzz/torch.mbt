///|
/// The reported crash had three entry points and only two of them were covered
/// by a direct call: `ir/exec.mbt` runs `Softmax` on whatever shape the graph
/// declared, so a graph built for a batch whose class axis collapsed used to
/// take the process down instead of returning an empty output.
///
/// `run_single` reuses the executability audit's path -- verify the graph, run
/// it, and agree on the declared, inferred and produced shape -- so the node is
/// checked the same way every other operator is.
test "ir softmax node on an empty class axis executes and stays empty" {
  let out = run_single(Softmax, @tensor.zeros([4, 0]), [4, 0], attrs=[1.0])
  assert_eq(out.numel(), 0)
  assert_eq(out.shape, [4, 0])
}
