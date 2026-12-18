///|
/// S12: the audit is the only thing standing between a stale plan and a silent
/// run, so every disagreement it knows about gets a plan built to trigger it.
/// The expected strings are compared exactly: a weakened message ("something is
/// wrong") would still pass a `contains` check.
///
/// Node ids in `split_graph` are 1 (`Relu`) and 2 (`Add`) over one input (0).
fn audit_graph() -> Graph raise @core.TorchError {
  split_graph()
}

///|
fn audit_ref() -> &Backend {
  SplitBackend::new("ref", 1.0, relu_only=false)
}

///|
fn problems_of(plan : ExecPlan, g : Graph) -> Array[String] {
  plan.audit(g, [audit_ref()])
}

///|
test "a plan with the wrong node count is refused with the counts" {
  let g = audit_graph()
  let short : ExecPlan = {
    backend_of: ["ref"],
    node_ids: [1],
    segments: [{ backend: "ref", nodes: [1], }],
    boundary_copies: 0,
    total_cost: 0.0,
  }
  let problems = problems_of(short, g)
  assert_eq(problems.length(), 1)
  assert_eq(problems[0], "plan assigns 1 nodes, graph has 2")
}

///|
test "an assignment without a node id is refused" {
  let g = audit_graph()
  let ragged : ExecPlan = {
    backend_of: ["ref", "ref"],
    node_ids: [1],
    segments: [{ backend: "ref", nodes: [1], }],
    boundary_copies: 0,
    total_cost: 0.0,
  }
  let problems = problems_of(ragged, g)
  assert_eq(problems.length(), 1)
  assert_eq(problems[0], "plan has 1 node ids for 2 assignments")
}

///|
test "an assignment pointing at an input or past the graph is refused" {
  let g = audit_graph()
  // 0 is the graph input, 99 is past the last node: neither can be executed.
  let drifted : ExecPlan = {
    backend_of: ["ref", "ref"],
    node_ids: [0, 99],
    segments: [{ backend: "ref", nodes: [0, 99], }],
    boundary_copies: 0,
    total_cost: 0.0,
  }
  let problems = problems_of(drifted, g)
  assert_eq(problems.length(), 2)
  assert_eq(problems[0], "assignment #0 points at value 0, which is not a node")
  assert_eq(
    problems[1],
    "assignment #1 points at value 99, which is not a node",
  )
}

///|
test "a segment that reorders or drops nodes is refused twice over" {
  let g = audit_graph()
  // The segment lists node 2 where position 0 expects node 1, and stops after
  // one node, so both the order check and the coverage check must fire.
  let reordered : ExecPlan = {
    backend_of: ["ref", "ref"],
    node_ids: [1, 2],
    segments: [{ backend: "ref", nodes: [2], }],
    boundary_copies: 0,
    total_cost: 0.0,
  }
  let problems = problems_of(reordered, g)
  assert_eq(problems.length(), 2)
  assert_eq(problems[0], "segment node 2 does not match assignment position 0")
  assert_eq(problems[1], "segments cover 1 nodes, assignment has 2")
}

///|
test "an empty segment list cannot cover a non-empty assignment" {
  let g = audit_graph()
  let empty : ExecPlan = {
    backend_of: ["ref", "ref"],
    node_ids: [1, 2],
    segments: [],
    boundary_copies: 0,
    total_cost: 0.0,
  }
  let problems = problems_of(empty, g)
  // No segments means the boundary-copy rule is skipped, not failed.
  assert_eq(problems.length(), 1)
  assert_eq(problems[0], "segments cover 0 nodes, assignment has 2")
}

///|
test "an op the backend disclaims is refused even when the plan is well formed" {
  let g = argmax_graph()
  let wasm : &Backend = WasmBackend::new()
  let cpu : &Backend = CpuRefBackend::new()
  let forced = make_plan(g, ["wasm"])
  let problems = forced.audit(g, [wasm, cpu])
  assert_eq(problems.length(), 1)
  assert_eq(
    problems[0],
    "node 1 (argmax) is assigned to \"wasm\", which does not support it",
  )
  // The same graph with the pin the planner produces is clean, so the message
  // above is about the assignment and not about the operator being unusable.
  assert_true(plan(g, [wasm, cpu]).is_executable(g, [wasm, cpu]))
}
