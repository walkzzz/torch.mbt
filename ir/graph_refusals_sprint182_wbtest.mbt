///|
/// S182: the graph layer is the one place where the front door is reachable
/// straight from a user's hands — `Graph::new`, `set_outputs`, `execute` and
/// `plan` are all public — and every one of their guards was uncovered. Nobody
/// had ever handed them a bad graph, so nothing would have failed if a comparison
/// had been reversed.
fn s182_graph_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.IndexOutOfBounds(m) => "IndexOutOfBounds: " + m
    _ => "other error"
  }
}

///|
fn s182_one_input_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(1)
  let y = g.add_node(Relu, [0], [2])
  g.set_outputs([y])
  g
}

///|
test "Graph::new refuses a non-positive input count" {
  assert_true(
    s182_graph_err(() => ignore(Graph::new(0))) ==
    "InvalidArgument: graph requires at least one input",
  )
  assert_true(
    s182_graph_err(() => ignore(Graph::new(-3))) ==
    "InvalidArgument: graph requires at least one input",
  )
}

///|
test "set_outputs refuses an index outside the graph" {
  let g = s182_one_input_graph()
  assert_true(
    s182_graph_err(() => ignore(g.set_outputs([99]))) ==
    "IndexOutOfBounds: graph output 99 is not defined",
  )
  assert_true(
    s182_graph_err(() => ignore(g.set_outputs([-1]))) ==
    "IndexOutOfBounds: graph output -1 is not defined",
  )
}

///|
test "execute refuses a mismatched input count" {
  let g = s182_one_input_graph()
  let x = @tensor.Tensor::from_data([1.0, -1.0], [2])
  assert_true(
    s182_graph_err(() => ignore(execute(g, []))) ==
    "InvalidArgument: graph expects 1 inputs, got 0",
  )
  assert_true(
    s182_graph_err(() => ignore(execute(g, [x, x]))) ==
    "InvalidArgument: graph expects 1 inputs, got 2",
  )
  // One input runs, so the refusals above are about the count and not the graph.
  assert_true(s182_graph_err(() => ignore(execute(g, [x]))) == "no error")
}

///|
test "plan refuses an empty backend list" {
  let g = s182_one_input_graph()
  assert_true(
    s182_graph_err(() => ignore(plan(g, []))) ==
    "InvalidArgument: planning requires at least one backend",
  )
}
