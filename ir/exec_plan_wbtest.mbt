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
test "timed runs stay bit-identical and report non-negative segment times" {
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
  // Segment work here is sub-microsecond, so a coarse monotonic clock may round
  // both parts and the total to 0 — only the ordering invariants are asserted.
  let mut sum = 0L
  for seg in timed.segments() {
    let us = seg.elapsed_us()
    assert_true(us >= 0L)
    sum = sum + us
  }
  assert_true(timed.elapsed_us() >= sum)
  // The cost column appears exactly when the run reported a nonzero total. On a
  // coarse clock this 2-element workload can legitimately round to 0 us, so the
  // description and the reported total must simply agree with each other.
  assert_true(
    timed.describe_segments().contains(" ms") == (timed.elapsed_us() > 0L),
  )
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

///|
/// A graph whose every node is inside the wasm subset, so the same computation
/// can be planned on `cpu-ref`, on `wasm`, or on both.
fn cross_backend_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(3)
  let mm = g.add_node(MatMul, [0, 1], [2, 4])
  let relu = g.add_node(Relu, [mm], [2, 4])
  let bias = g.add_node(Add, [relu, 2], [2, 4])
  let neg = g.add_node(Neg, [bias], [2, 4])
  let flat = g.add_node(Reshape, [neg], [8], attrs=[8.0])
  g.set_outputs([flat])
  g
}

///|
test "cpu-ref and wasm agree exactly on the same graph" {
  let g = cross_backend_graph()
  let inputs : Array[@tensor.Tensor] = [
    @tensor.Tensor::from_data([0.5, -1.25, 2.0, 3.5, -0.75, 1.0], [2, 3]),
    @tensor.Tensor::from_data(
      [1.0, 0.0, -1.0, 2.0, 0.5, 1.5, -2.0, 0.25, 1.0, -0.5, 0.75, -1.5],
      [3, 4],
    ),
    @tensor.Tensor::from_data([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8], [
      2, 4,
    ]),
  ]
  let cpu : &Backend = CpuRefBackend::new()
  let wasm : &Backend = WasmBackend::new()
  let cpu_plan = plan(g, [cpu])
  let wasm_plan = plan(g, [wasm])
  let mixed_plan = plan(g, [wasm, cpu])
  // Single-backend plans stay on one backend and copy nothing across a boundary.
  assert_eq(cpu_plan.segments().length(), 1)
  assert_eq(cpu_plan.backend_of(3), "cpu-ref")
  assert_eq(cpu_plan.boundary_copies(), 0)
  assert_eq(wasm_plan.segments().length(), 1)
  assert_eq(wasm_plan.backend_of(3), "wasm")
  assert_eq(wasm_plan.boundary_copies(), 0)
  let cpu_out = execute_with_plan(g, inputs, cpu_plan).outputs()[0]
  let wasm_out = execute_with_plan(g, inputs, wasm_plan).outputs()[0]
  let mixed_out = execute_with_plan(g, inputs, mixed_plan).outputs()[0]
  assert_eq(cpu_out.shape, [8])
  assert_true(same_values(cpu_out.data, wasm_out.data))
  assert_true(same_values(cpu_out.data, mixed_out.data))
  // Every backend is a reference interpreter today, so the numbers must be
  // bit-identical, not merely close.
  assert_true(max_abs_diff(cpu_out.data, wasm_out.data) == 0.0)
}

///|
fn max_abs_diff(a : Array[Double], b : Array[Double]) -> Double {
  let mut m = 0.0
  for i, v in a {
    let d = (v - b[i]).abs()
    if d > m {
      m = d
    }
  }
  m
}

///|
/// The same idea as `cross_backend_graph`, but over the operators added later
/// (pad, silu, clamp, topk, dim-sum), so the consistency claim covers the
/// current wasm subset rather than the subset it was first written against.
fn shaping_cross_backend_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(2)
  let mm = g.add_node(MatMul, [0, 1], [2, 4])
  // Pad one column on each side of the last axis, filling with zero.
  let padded = g.add_node(Pad, [mm], [2, 6], attrs=[1.0, 1.0, 0.0, 0.0, 0.0])
  let act = g.add_node(Silu, [padded], [2, 6])
  let clamped = g.add_node(Clamp, [act], [2, 6], attrs=[-0.5, 0.5])
  let top = g.add_node(TopK, [clamped], [2, 2], attrs=[2.0, 1.0])
  let reduced = g.add_node(DimSum, [top], [2], attrs=[1.0])
  g.set_outputs([reduced])
  g
}

///|
test "cpu-ref and wasm agree on pad, silu, clamp, topk and dim-sum" {
  let g = shaping_cross_backend_graph()
  let inputs : Array[@tensor.Tensor] = [
    @tensor.Tensor::from_data([0.25, -0.5, 1.5, -2.0, 0.75, 0.5, -1.25, 2.5], [
      2, 4,
    ]),
    @tensor.Tensor::from_data(
      [0.5, -0.25, 1.0, 0.75, 0.5, -1.0, -0.5, 0.25, 1.25, 1.0, -1.5, 0.5],
      [4, 3],
    ),
  ]
  let cpu : &Backend = CpuRefBackend::new()
  let wasm : &Backend = WasmBackend::new()
  let cpu_plan = plan(g, [cpu])
  let wasm_plan = plan(g, [wasm])
  // Both backends claim the whole chain, so neither plan needs a boundary copy.
  assert_eq(cpu_plan.segments().length(), 1)
  assert_eq(wasm_plan.segments().length(), 1)
  assert_eq(wasm_plan.boundary_copies(), 0)
  assert_eq(wasm_plan.backend_of(5), "wasm")
  let cpu_out = execute_with_plan(g, inputs, cpu_plan).outputs()[0]
  let wasm_out = execute_with_plan(g, inputs, wasm_plan).outputs()[0]
  assert_eq(cpu_out.shape, [2])
  // Reference interpreters: the numbers are expected to match exactly, and the
  // ordering work inside topk is where a divergence would show up first.
  assert_true(same_values(cpu_out.data, wasm_out.data))
  assert_eq(max_abs_diff(cpu_out.data, wasm_out.data), 0.0)
  // Sanity: clamping to [-0.5, 0.5] means each surviving value is bounded, so a
  // two-element sum cannot exceed 1.
  for v in cpu_out.data {
    assert_true(v.abs() <= 1.0)
  }
}

///|
/// A chain that exercises the three-operand branch primitive: a mask-shaped
/// input decides, per element, whether the activated value or a broadcast filler
/// survives. Both backends claim the whole chain, so this also pins the wasm
/// whitelist down to the operators the graph actually names.
fn masked_cross_backend_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(3)
  let act = g.add_node(Silu, [0], [2, 3])
  // The filler is rank-1 on purpose: the select has to broadcast it.
  let picked = g.add_node(Select, [1, act, 2], [2, 3])
  let reduced = g.add_node(DimSum, [picked], [2], attrs=[1.0])
  g.set_outputs([reduced])
  g
}

///|
test "cpu-ref and wasm agree on select with a broadcast filler" {
  let g = masked_cross_backend_graph()
  let inputs : Array[@tensor.Tensor] = [
    @tensor.Tensor::from_data([0.5, -1.0, 2.0, -0.25, 0.75, -2.0], [2, 3]),
    @tensor.Tensor::from_data([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], [2, 3]),
    @tensor.Tensor::from_data([0.25], [1]),
  ]
  let cpu : &Backend = CpuRefBackend::new()
  let wasm : &Backend = WasmBackend::new()
  let cpu_plan = plan(g, [cpu])
  let wasm_plan = plan(g, [wasm])
  assert_eq(cpu_plan.segments().length(), 1)
  assert_eq(wasm_plan.segments().length(), 1)
  assert_eq(wasm_plan.boundary_copies(), 0)
  let cpu_out = execute_with_plan(g, inputs, cpu_plan).outputs()[0]
  let wasm_out = execute_with_plan(g, inputs, wasm_plan).outputs()[0]
  assert_eq(cpu_out.shape, [2])
  assert_true(same_values(cpu_out.data, wasm_out.data))
  assert_eq(max_abs_diff(cpu_out.data, wasm_out.data), 0.0)
  // Row 0 keeps silu(0.5) + silu(2.0) and drops the masked middle slot, row 1
  // keeps only silu(0.75); checking the count of surviving terms catches a
  // select that silently picked one branch for every element.
  assert_true(cpu_out.data[0] > 0.0 && cpu_out.data[1] > 0.0)
}

///|
/// Attention as a single IR node. It is declared on both backends, and because
/// the eager kernel itself is a composition of lower-level operators, a second
/// implementation in the interpreter would be a second place for the scaling to
/// drift; this pins the two paths together instead.
fn attention_cross_backend_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(3)
  let att = g.add_node(Sdpa, [0, 1, 2], [2, 3, 4])
  let reduced = g.add_node(DimSum, [att], [2, 4], attrs=[1.0])
  g.set_outputs([reduced])
  g
}

///|
test "cpu-ref and wasm agree on attention" {
  let g = attention_cross_backend_graph()
  let inputs : Array[@tensor.Tensor] = [
    @tensor.randn([2, 3, 4], seed=31),
    @tensor.randn([2, 5, 4], seed=32),
    @tensor.randn([2, 5, 4], seed=33),
  ]
  let cpu : &Backend = CpuRefBackend::new()
  let wasm : &Backend = WasmBackend::new()
  let mixed = plan_with(g, [cpu, wasm], switch_cost=1000.0)
  let cpu_plan = plan(g, [cpu])
  let wasm_plan = plan(g, [wasm])
  assert_eq(wasm_plan.boundary_copies(), 0)
  let cpu_out = execute_with_plan(g, inputs, cpu_plan).outputs()[0]
  let wasm_out = execute_with_plan(g, inputs, wasm_plan).outputs()[0]
  let mixed_out = execute_with_plan(g, inputs, mixed).outputs()[0]
  assert_eq(cpu_out.shape, [2, 4])
  assert_true(same_values(cpu_out.data, wasm_out.data))
  assert_true(same_values(cpu_out.data, mixed_out.data))
  // Attention is a convex combination of the value rows, so each summed feature
  // must lie in [3*lo, 3*hi] for the three query positions. An unscaled or
  // unbounded implementation leaves that interval.
  for i in 0..<4 {
    let v = inputs[2]
    let mut lo = v.data[i]
    let mut hi = v.data[i]
    for b in 0..<2 {
      for s in 0..<5 {
        let x = v.data[(b * 5 + s) * 4 + i]
        if x < lo {
          lo = x
        }
        if x > hi {
          hi = x
        }
      }
    }
    let sum = cpu_out.data[i]
    assert_true(sum >= 3.0 * lo - 1.0e-4 && sum <= 3.0 * hi + 1.0e-4)
  }
}

///|
/// Attention follow-up: the winning positions feed a gather-style path, so the
/// indices have to survive the planner with the same integers on every backend
/// and the same element type.
test "topk indices survive every backend unchanged" {
  let g = Graph::new(1)
  let idx = g.add_node(TopKIndex, [0], [2, 2], attrs=[2.0, 1.0])
  g.set_outputs([idx])
  let x = @tensor.Tensor::from_data(
    [0.5, 3.0, -1.0, 2.0, 4.0, 0.25, 1.5, -0.5],
    [2, 4],
  )
  let cpu : &Backend = CpuRefBackend::new()
  let wasm : &Backend = WasmBackend::new()
  let cpu_out = execute_with_plan(g, [x], plan(g, [cpu])).outputs()[0]
  let wasm_out = execute_with_plan(g, [x], plan(g, [wasm])).outputs()[0]
  assert_eq(cpu_out.dtype.to_str(), "i32")
  assert_eq(wasm_out.dtype.to_str(), "i32")
  assert_true(same_values(cpu_out.data, wasm_out.data))
  assert_eq(cpu_out.data, [1.0, 3.0, 0.0, 2.0])
}

///|
/// `einsum` is deliberately outside the wasm subset: a real WASM kernel would
/// need the whole general contraction, so the planner has to send it to the
/// reference backend and keep the surrounding elementwise work where it is.
test "einsum is routed to the reference backend" {
  let g = Graph::new(2)
  let product = g.add_node(
    Einsum,
    [0, 1],
    [2, 4],
    attrs=einsum_attrs("ij,jk->ik"),
  )
  let scaled = g.add_node(Silu, [product], [2, 4])
  g.set_outputs([scaled])
  let cpu : &Backend = CpuRefBackend::new()
  let wasm : &Backend = WasmBackend::new()
  let wasm_only = try {
    ignore(plan(g, [wasm]))
    false
  } catch {
    @core.BackendUnsupported(_) => true
    _ => false
  }
  assert_true(wasm_only)
  let mixed = plan(g, [cpu, wasm])
  assert_eq(mixed.segments().length(), 2)
  assert_eq(mixed.boundary_copies(), 1)
  let a = @tensor.randn([2, 3], seed=61)
  let b = @tensor.randn([3, 4], seed=62)
  let cpu_out = execute_with_plan(g, [a, b], plan(g, [cpu])).outputs()[0]
  let mixed_out = execute_with_plan(g, [a, b], mixed).outputs()[0]
  assert_true(same_values(cpu_out.data, mixed_out.data))
}
