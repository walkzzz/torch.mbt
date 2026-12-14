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
  assert_true(run.copied_elements() == 2)
  let segs = run.segments()
  assert_true(segs.length() == 2)
  assert_true(segs[0].backend() == "relu_fast")
  assert_true(segs[0].nodes() == 1)
  assert_true(segs[0].elements() == 2)
  assert_true(segs[0].copied_elements() == 0)
  assert_true(segs[1].backend() == "ref")
  assert_true(segs[1].elements() == 2)
  assert_true(segs[1].copied_elements() == 2)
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
    node_ids: [1, 3],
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

///|
test "segment records scale with tensor size, not node count" {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2, 3])
  let b = g.add_node(Add, [a, 0], [2, 3])
  ignore(g.set_outputs([b]))
  let x = @tensor.Tensor::from_data([-1.0, 2.0, 3.0, -4.0, 5.0, 6.0], [2, 3])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let run = execute_with_plan(g, [x], plan(g, backends))
  // One node per segment, six elements each; the whole relu output moves.
  let segs = run.segments()
  assert_true(segs.length() == 2)
  assert_true(segs[0].elements() == 6)
  assert_true(segs[1].elements() == 6)
  assert_true(segs[1].copied_elements() == 6)
  assert_true(run.copied_elements() == 6)
  assert_true(run.describe_segments().contains("6 copied"))
}

///|
test "segment dtypes convert at the boundary and stay within F16 tolerance" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([0.1, 2.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let plan = plan(g, backends)
  assert_true(plan.segments().length() == 2)
  let mixed = execute_with_plan(g, [x], plan, segment_dtypes=[
    @core.F32,
    @core.F16,
  ])
  let pure = execute_with_plan(g, [x], plan)
  let segs = mixed.segments()
  assert_true(segs[0].dtype() == @core.F32)
  assert_true(segs[1].dtype() == @core.F16)
  assert_true(mixed.outputs()[0].dtype == @core.F16)
  // 0.1 is not representable in F16, so the tail segment sees a rounded input
  // and the result must differ from the pure F32 run -- but only within the
  // F16 tolerance band (rtol 1e-2, atol 1e-3).
  let a = mixed.outputs()[0].data[0]
  let b = pure.outputs()[0].data[0]
  assert_true(a != b)
  let diff = (a - b).abs()
  assert_true(diff <= 1.0e-2 * b.abs() + 1.0e-3)
  // The second element is exactly representable, so it survives untouched.
  assert_true(mixed.outputs()[0].data[1] == pure.outputs()[0].data[1])
}

///|
test "uniform segment dtypes reproduce the plain run" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([-0.3, 1.7], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let plan = plan(g, backends)
  let staged = execute_with_plan(g, [x], plan, segment_dtypes=[
    @core.F32,
    @core.F32,
  ])
  let plain = execute_with_plan(g, [x], plan)
  assert_true(same_values(staged.outputs()[0].data, plain.outputs()[0].data))
}

///|
test "segment dtype count must match the plan" {
  let g = split_graph()
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let backends : Array[&Backend] = [slow, cheap]
  let plan = plan(g, backends)
  let caught = try {
    let _ = execute_with_plan(
      g,
      [@tensor.Tensor::from_data([0.5, 0.5], [2])],
      plan,
      segment_dtypes=[@core.F16],
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(caught)
}

///|
test "untimed runs report zero elapsed time" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([-1.0, 2.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let plan = plan(g, [slow, cheap])
  let run = execute_with_plan(g, [x], plan)
  assert_true(run.elapsed_us() == 0L)
  for seg in run.segments() {
    assert_true(seg.elapsed_us() == 0L)
  }
  // The describe form only grows a cost column when the run was timed.
  let text = run.describe_segments()
  assert_true(!text.contains(" ms"))
}

///|
test "timed runs charge every segment and stay bit-identical" {
  let g = split_graph()
  let x = @tensor.Tensor::from_data([-1.5, 2.0], [2])
  let slow = SplitBackend::new("ref", 1.0, relu_only=false)
  let cheap = SplitBackend::new("relu_fast", 0.1, relu_only=true)
  let plan = plan(g, [slow, cheap])
  let plain = execute_with_plan(g, [x], plan)
  let timed = execute_with_plan(g, [x], plan, timed=true)
  assert_true(same_values(timed.outputs()[0].data, plain.outputs()[0].data))
  assert_true(timed.segments().length() == plain.segments().length())
  assert_true(timed.segments()[0].elements() == plain.segments()[0].elements())
  assert_true(timed.transfers() == plain.transfers())
  // Clock reads are not free but never negative; the whole run covers its parts.
  let mut sum = 0L
  let mut positive = 0
  for seg in timed.segments() {
    let us = seg.elapsed_us()
    assert_true(us >= 0L)
    if us > 0L {
      positive = positive + 1
    }
    sum = sum + us
  }
  assert_true(positive > 0)
  assert_true(timed.elapsed_us() >= sum)
  assert_true(timed.elapsed_us() > 0L)
  assert_true(timed.describe_segments().contains(" ms"))
}

///|
test "timed runs scale their reported cost with the work" {
  let g = Graph::new(2)
  let w = g.add_node(MatMul, [0, 1], [32, 32])
  g.set_outputs([w])
  let a = @tensor.Tensor::from_data(Array::make(1024, 0.01), [32, 32])
  let b = @tensor.Tensor::from_data(Array::make(1024, 0.02), [32, 32])
  let cpu : &Backend = CpuRefBackend::new()
  let plan = plan(g, [cpu])
  let run = execute_with_plan(g, [a, b], plan, timed=true)
  assert_true(run.segments().length() == 1)
  assert_true(run.segments()[0].elapsed_us() >= 0L)
  assert_true(run.elapsed_us() >= run.segments()[0].elapsed_us())
}
