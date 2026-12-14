///|
/// Backend used to force a segmentation: it is cheap on `relu` only.
struct SplitBackend {
  label : String
  cost : Double
  relu_only : Bool
}

///|
fn SplitBackend::new(
  label : String,
  cost : Double,
  relu_only~ : Bool,
) -> SplitBackend {
  { label, cost, relu_only, }
}

///|
pub impl Backend for SplitBackend with fn name(self) {
  self.label
}

///|
pub impl Backend for SplitBackend with fn supports_op(self, op) {
  !self.relu_only || op == Relu
}

///|
pub impl Backend for SplitBackend with fn estimate_cost(self, op, shape) {
  ignore(op)
  ignore(shape)
  self.cost
}

///|
pub impl Backend for SplitBackend with fn lower(self, graph) {
  ignore(self)
  "split(\{graph.size()})"
}

///|
/// relu(x) then add(x, relu(x)) on a single length-2 input.
fn split_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let b = g.add_node(Add, [a, 0], [2])
  g.set_outputs([b])
  g
}

///|
fn same_values(a : Array[Double], b : Array[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i, v in a {
    if v != b[i] {
      return false
    }
  }
  true
}

///|
test "planned execution matches eager execution and reproduces the plan" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([-1.5, 2.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let plan = plan(g, backends)
  assert_true(plan.segments().length() == 2)
  let run = execute_with_plan(g, [x], plan)
  assert_true(run.transfers() == plan.boundary_copies())
  // Only the relu result crosses: the input is already on every backend.
  assert_true(run.tensors_copied() == 1)
  let eager = execute(g, [x])
  assert_true(same_values(run.outputs()[0].data, eager[0].data))
  // add(relu(x), x): the negative entry keeps its value, the positive one doubles.
  assert_true(run.outputs()[0].data[0] == -1.5)
  assert_true(run.outputs()[0].data[1] == 4.0)
}

///|
test "single-backend plans transfer nothing" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([-1.0, 3.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let backends : Array[&Backend] = [slow]
  let plan = plan(g, backends)
  assert_true(plan.segments().length() == 1)
  let run = execute_with_plan(g, [x], plan)
  assert_true(run.transfers() == 0)
  assert_true(run.tensors_copied() == 0)
  assert_true(run.outputs()[0].data[1] == 6.0)
}

///|
test "planned execution honours the requested precision" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([0.1, 1.0 / 3.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let plan = plan(g, backends)
  let run = execute_with_plan(g, [x], plan, dtype=@core.F16)
  let eager = execute(g, [x], dtype=@core.F16)
  assert_true(same_values(run.outputs()[0].data, eager[0].data))
  assert_true(run.outputs()[0].dtype == @core.F16)
  // Rounding happened: 0.1 is not representable in F16.
  assert_true(run.outputs()[0].data[0] != 0.1)
}

///|
test "plans that do not match the graph are rejected" {
  let g = split_graph()
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let backends : Array[&Backend] = [slow]
  let other = Graph::new(1)
  let _ = other.add_node(Relu, [0], [2])
  let small = plan(other, backends)
  let too_small = try {
    let _ = execute_with_plan(
      g,
      [@tensor.Tensor::from_data([0.0, 0.0], [2])],
      small,
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(too_small)
  // A hand-built plan whose segments skip a node is rejected before running.
  let gap : ExecPlan = {
    backend_of: ["ref", "ref"],
    segments: [{ backend: "ref", nodes: [1], }, { backend: "ref", nodes: [3], }],
    boundary_copies: 1,
    total_cost: 2.0,
  }
  let skipped = try {
    let _ = execute_with_plan(
      g,
      [@tensor.Tensor::from_data([0.0, 0.0], [2])],
      gap,
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(skipped)
}
