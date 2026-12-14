///|
/// x -> relu -> {dead relu, add(x, relu)}: one node no output depends on.
fn prune_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let dead = g.add_node(Relu, [a], [2])
  let c = g.add_node(Add, [a, 0], [2])
  ignore(dead)
  g.set_outputs([c])
  g
}

///|
test "prune drops nodes no output depends on" {
  let g = prune_graph()
  assert_true(g.size() == 3)
  assert_true(g.edge_count() == 4)
  assert_true(g.dead_node_count() == 1)
  let p = g.prune()
  assert_true(p.size() == 2)
  assert_true(p.edge_count() == 3)
  assert_true(p.input_count() == 1)
  // Ids stay contiguous from `input_count`, so the surviving add is node 2.
  assert_true(p.nodes()[0].id == 1)
  assert_true(p.nodes()[1].id == 2)
  assert_true(p.outputs().length() == 1)
  assert_true(p.outputs()[0] == 2)
}

///|
test "pruned graphs execute identically to the original" {
  let g = prune_graph()
  let p = g.prune()
  let x = @tensor.Tensor::from_data([-1.5, 2.0], [2])
  let eager = execute(g, [x])
  let slim = execute(p, [x])
  assert_true(same_values(slim[0].data, eager[0].data))
  // relu lowers the negative entry, add then restores it from the input.
  assert_true(slim[0].data[0] == -1.5)
  assert_true(slim[0].data[1] == 4.0)
}

///|
test "pruning shrinks the plan and keeps it executable" {
  let g = prune_graph()
  let p = g.prune()
  let x = @tensor.Tensor::from_data([-1.0, 3.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  assert_true(plan(g, backends).segments().length() == 2)
  let slim_plan = plan(p, backends)
  assert_true(slim_plan.segments().length() == 2)
  assert_true(slim_plan.backend_of.length() == 2)
  let run = execute_with_plan(p, [x], slim_plan)
  assert_true(same_values(run.outputs()[0].data, execute(g, [x])[0].data))
  assert_true(run.transfers() == slim_plan.boundary_copies())
}

///|
test "prune honours the implicit last-node output" {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let dead = g.add_node(Relu, [0], [2])
  let c = g.add_node(Neg, [a], [2])
  ignore(dead)
  ignore(c)
  // No `set_outputs`: the last node (`Neg`) is the output, `dead` is unreachable.
  assert_true(g.outputs().length() == 0)
  assert_true(g.dead_node_count() == 1)
  let p = g.prune()
  assert_true(p.size() == 2)
  assert_true(p.outputs().length() == 0)
  let x = @tensor.Tensor::from_data([-2.0, 0.5], [2])
  let eager = execute(g, [x])
  let slim = execute(p, [x])
  assert_true(same_values(slim[0].data, eager[0].data))
  assert_true(slim[0].data[1] == -0.5)
}

///|
test "prune leaves the source graph untouched and is idempotent" {
  let g = prune_graph()
  assert_true(g.size() == 3)
  let p = g.prune()
  assert_true(g.size() == 3)
  assert_true(g.dead_node_count() == 1)
  assert_true(p.dead_node_count() == 0)
  let again = p.prune()
  assert_true(again.size() == p.size())
  assert_true(again.edge_count() == p.edge_count())
  assert_true(again.outputs()[0] == p.outputs()[0])
}

///|
test "a graph whose output is an input prunes to no nodes" {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  ignore(a)
  g.set_outputs([0])
  assert_true(g.dead_node_count() == 1)
  let p = g.prune()
  assert_true(p.size() == 0)
  assert_true(p.outputs().length() == 1)
  assert_true(p.outputs()[0] == 0)
  // The empty graph is the identity: `execute` reads the input slot directly.
  let x = @tensor.Tensor::from_data([1.5, -2.0], [2])
  let out = execute(p, [x])
  assert_true(same_values(out[0].data, x.data))
}
