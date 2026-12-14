///|
/// Hand-built plan: `assignment` names one backend per node, freshly segmented.
fn make_plan(graph : Graph, assignment : Array[String]) -> ExecPlan {
  let nodes = graph.nodes()
  let ids : Array[Int32] = []
  for n in nodes {
    ids.push(n.id)
  }
  let segments : Array[Segment] = []
  for i, name in assignment {
    if i == 0 {
      segments.push({ backend: name, nodes: [nodes[i].id], })
    } else if assignment[i - 1] == name {
      segments[segments.length() - 1].nodes.push(nodes[i].id)
    } else {
      segments.push({ backend: name, nodes: [nodes[i].id], })
    }
  }
  {
    backend_of: assignment,
    node_ids: ids,
    segments,
    boundary_copies: if segments.length() > 0 {
      segments.length() - 1
    } else {
      0
    },
    total_cost: 0.0,
  }
}

///|
/// weight [2, 3] x indices [2] -> embedding [2, 3]; `wasm` does not claim it.
fn embed_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(2)
  let e = g.add_node(Embedding, [0, 1], [2, 3])
  g.set_outputs([e])
  g
}

///|
test "a planned graph audits clean" {
  let g = split_graph()
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let plan = plan(g, backends)
  let problems = plan.audit(g, backends)
  assert_true(problems.length() == 0)
  assert_true(plan.is_executable(g, backends))
}

///|
test "an assignment to an unknown backend is reported" {
  let g = split_graph()
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let backends : Array[&Backend] = [slow]
  let plan = make_plan(g, ["ghost", "ghost"])
  let problems = plan.audit(g, backends)
  assert_true(problems.length() == 2)
  assert_true(problems[0].contains("unknown backend"))
  assert_true(!plan.is_executable(g, backends))
}

///|
test "an unsupported op on the assigned backend is reported" {
  let g = embed_graph()
  let wasm : &Backend = WasmBackend::new()
  let cpu : &Backend = CpuRefBackend::new()
  // Planning pins the node to cpu-ref because wasm does not claim Embedding.
  let honest = plan(g, [wasm, cpu])
  assert_true(honest.backend_of(g.input_count()) == "cpu-ref")
  assert_true(honest.is_executable(g, [wasm, cpu]))
  let forced = make_plan(g, ["wasm"])
  let problems = forced.audit(g, [wasm, cpu])
  assert_true(problems.length() == 1)
  assert_true(problems[0].contains("does not support"))
}

///|
test "strict execution refuses a plan its backend cannot honour" {
  let g = embed_graph()
  let wasm : &Backend = WasmBackend::new()
  let cpu : &Backend = CpuRefBackend::new()
  let forced = make_plan(g, ["wasm"])
  let w = @tensor.Tensor::from_data([0.5, -0.5, 1.5, 2.5, -1.5, 0.0], [2, 3])
  let idx = @tensor.Tensor::from_data([1.0, 0.0], [2])
  // Lazy execution interprets the same nodes regardless of the assignment.
  let lax = execute_with_plan(g, [w, idx], forced)
  assert_true(lax.outputs()[0].data[0] == 2.5)
  let caught = try {
    let _ = execute_with_plan(g, [w, idx], forced, strict=true, backends=[
      wasm, cpu,
    ])
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(caught)
  // The honest plan passes the audit and runs.
  let good = plan(g, [wasm, cpu])
  let run = execute_with_plan(g, [w, idx], good, strict=true, backends=[
    wasm, cpu,
  ])
  assert_true(same_values(run.outputs()[0].data, lax.outputs()[0].data))
}

///|
test "segment and boundary bookkeeping is audited" {
  let g = split_graph()
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let backends : Array[&Backend] = [slow]
  let plan = plan(g, backends)
  // Claim one more boundary copy than there are transitions.
  let lying : ExecPlan = {
    backend_of: plan.backend_of,
    node_ids: plan.node_ids,
    segments: plan.segments(),
    boundary_copies: 3,
    total_cost: plan.total_cost(),
  }
  let problems = lying.audit(g, backends)
  assert_true(problems.length() == 1)
  assert_true(problems[0].contains("boundary copies"))
}

///|
test "strict execution demands the backend list" {
  let g = split_graph()
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let plan = plan(g, [slow])
  let caught = try {
    let _ = execute_with_plan(
      g,
      [@tensor.Tensor::from_data([1.0, 2.0], [2])],
      plan,
      strict=true,
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(caught)
}
