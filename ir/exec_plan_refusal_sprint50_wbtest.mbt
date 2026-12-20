///|
/// S50: the refusal surface and optional branches of planned execution.
///
/// `execute_with_plan` has checks before it runs a single node (input count,
/// full ordered segment coverage) and a few optional shapes inside the run
/// (an empty segment, a later segment reading the same earlier result twice,
/// a graph that never called `set_outputs`). Each one is a branch that a
/// healthy plan never takes, so they are pinned here with their exact
/// sentences and observable results.

///|
test "a planned run describes its counts and refuses the wrong input count" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([-1.5, 2.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let plan = plan(g, backends)
  let run = execute_with_plan(g, [x], plan)
  assert_eq(
    run.describe(),
    "PlannedRun(outputs=1, transfers=1, tensors_copied=1, copied_elements=2)",
  )
  let none = try {
    ignore(execute_with_plan(g, [], plan))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(none, "InvalidArgument: graph expects 1 inputs, got 0")
  let too_many = try {
    ignore(execute_with_plan(g, [x, x], plan))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(too_many, "InvalidArgument: graph expects 1 inputs, got 2")
}

///|
test "a partial plan and a plan with an empty segment are handled explicitly" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([-1.5, 2.0], [2])
  // Covers node 1 only: coverage stops one node short of the graph.
  let partial : ExecPlan = {
    backend_of: ["ref", "ref"],
    node_ids: [1, 2],
    segments: [{ backend: "ref", nodes: [1], }],
    boundary_copies: 0,
    total_cost: 2.0,
  }
  let partial_msg = try {
    ignore(execute_with_plan(g, [x], partial))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    partial_msg, "InvalidArgument: plan segments cover 1 nodes, graph has 2",
  )
  // The empty segment still counts as a segment for transfers, is skipped
  // without producing a record, and the second segment covers all nodes.
  let with_empty : ExecPlan = {
    backend_of: ["ref", "ref"],
    node_ids: [1, 2],
    segments: [
      { backend: "ref", nodes: [], },
      { backend: "ref", nodes: [1, 2], },
    ],
    boundary_copies: 1,
    total_cost: 2.0,
  }
  let run = execute_with_plan(g, [x], with_empty)
  assert_true(run.transfers() == 1)
  assert_eq(run.segments().length(), 1)
  assert_true(same_values(run.outputs()[0].data, execute(g, [x])[0].data))
  assert_true(run.outputs()[0].data[0] == -1.5)
  assert_true(run.outputs()[0].data[1] == 4.0)
}

///|
test "a source read twice by the next segment is copied once" {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let b = g.add_node(Add, [a, a], [2])
  ignore(g.set_outputs([b]))
  let x = @tensor.Tensor::from_data([-1.5, 2.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let p = plan(g, backends)
  assert_true(p.segments().length() == 2)
  let run = execute_with_plan(g, [x], p)
  // Both operands of add are the same relu result, but only one boundary
  // value moves: the duplicate is seen and skipped.
  assert_true(run.tensors_copied() == 1)
  assert_true(run.copied_elements() == 2)
  assert_true(run.transfers() == 1)
  assert_true(run.outputs()[0].data[0] == 0.0)
  assert_true(run.outputs()[0].data[1] == 4.0)
}

///|
test "a graph without explicit outputs returns its last value" {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let _ = g.add_node(Add, [a, 0], [2])
  // No set_outputs call: the last created node is the implicit output.
  let x = @tensor.Tensor::from_data([-1.5, 2.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let run = execute_with_plan(g, [x], plan(g, backends))
  assert_eq(run.outputs().length(), 1)
  assert_true(same_values(run.outputs()[0].data, execute(g, [x])[0].data))
  assert_true(run.outputs()[0].data[0] == -1.5)
  assert_true(run.outputs()[0].data[1] == 4.0)
}
