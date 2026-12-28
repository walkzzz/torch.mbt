// S240: `prune` and `dead_node_count` used to be two verbatim copies of the
// same reachability walk. The two answers are only trustworthy together if
// they agree on every graph shape the walk can see, so this file asserts the
// cross-check `dead_node_count() == size() - prune().size()` over the cases
// the two copies could have drifted apart on: an empty graph, no outputs
// (last node is the output), outputs naming an input, duplicate outputs, a
// diamond, and a graph whose outputs leave every node dead.

///|
/// The four numbers the cross-check compares, returned instead of asserted so
/// the helper only raises what the graph operations raise:
/// (dead, size - pruned size, dead count of the pruned graph, prune idempotence delta).
fn agree_counts(
  g : Graph,
) -> (Int32, Int32, Int32, Int32) raise @core.TorchError {
  let before = g.size()
  let dead = g.dead_node_count()
  let p = g.prune()
  let again = p.prune()
  (dead, before - p.size(), p.dead_node_count(), again.size() - p.size())
}

///|
test "dead_node_count and prune agree on the empty and output-less graphs" {
  let empty = Graph::new(2)
  assert_eq(empty.size(), 0)
  assert_eq(empty.dead_node_count(), 0)
  assert_eq(agree_counts(empty), (0, 0, 0, 0))
  // No outputs set: the last node is the output, so everything before it that
  // it does not read is dead.
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let b = g.add_node(Relu, [a], [2])
  let tail = g.add_node(Relu, [0], [2])
  ignore(b)
  assert_eq(tail, 3)
  assert_eq(g.size(), 3)
  assert_eq(g.dead_node_count(), 2)
  assert_eq(agree_counts(g), (2, 2, 0, 0))
  // Outputs naming an input only: no node is reachable, every node is dead.
  let only_input = Graph::new(1)
  ignore(only_input.add_node(Relu, [0], [2]))
  ignore(only_input.add_node(Relu, [0], [2]))
  only_input.set_outputs([0])
  assert_eq(only_input.dead_node_count(), 2)
  assert_eq(agree_counts(only_input), (2, 2, 0, 0))
}

///|
test "dead_node_count and prune agree on duplicate outputs and diamonds" {
  // x -> a; a -> b, a -> c; d reads both b and c; outputs name d twice.
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let b = g.add_node(Relu, [a], [2])
  let c = g.add_node(Relu, [a], [2])
  let d = g.add_node(Add, [b, c], [2])
  g.set_outputs([d, d])
  assert_eq(g.dead_node_count(), 0)
  assert_eq(agree_counts(g), (0, 0, 0, 0))
  // The same diamond, but the output only names one arm: the other arm is dead.
  let half = Graph::new(1)
  let ha = half.add_node(Relu, [0], [2])
  let hb = half.add_node(Relu, [ha], [2])
  let hc = half.add_node(Relu, [ha], [2])
  let hd = half.add_node(Add, [hb, hc], [2])
  ignore(hd)
  half.set_outputs([hb])
  assert_eq(half.dead_node_count(), 2)
  assert_eq(half.prune().size(), 2)
  assert_eq(agree_counts(half), (2, 2, 0, 0))
}
