///|
/// One small CNN, run through two execution plans, compared value by value.
///
/// The acceptance criteria ask for CPU/WASM cross-backend consistency, and the
/// interesting case is not an all-elementwise graph -- those never leave one
/// backend -- but one containing operators the wasm subset excludes. `conv2d`
/// and `max_pool2d` are excluded on purpose, so the planner has to split this
/// graph, pay boundary copies, and still produce the same numbers as a
/// single-backend run.
///
/// The test asserts three things that fail independently: the mixed plan really
/// did split (otherwise the comparison proves nothing), wasm alone really is
/// refused (otherwise the exclusion table is a lie), and the two runs agree bit
/// for bit rather than to a tolerance.
pub struct ParityReport {
  /// Number of contiguous backend segments in the mixed plan.
  segments : Int32
  /// Values handed from one backend to the next.
  boundary_copies : Int32
  /// Backend name per node, in topological order, comma separated.
  backends : String
  /// Largest absolute difference between the mixed plan and the cpu-ref plan.
  max_abs_diff : Double
  /// Whether planning the same graph against wasm alone raises.
  wasm_only_rejected : Bool
  output_shape : Array[Int32]
}

///|
pub fn ParityReport::segments(self : ParityReport) -> Int32 {
  self.segments
}

///|
pub fn ParityReport::boundary_copies(self : ParityReport) -> Int32 {
  self.boundary_copies
}

///|
pub fn ParityReport::backends(self : ParityReport) -> String {
  self.backends
}

///|
pub fn ParityReport::max_abs_diff(self : ParityReport) -> Double {
  self.max_abs_diff
}

///|
pub fn ParityReport::wasm_only_rejected(self : ParityReport) -> Bool {
  self.wasm_only_rejected
}

///|
pub fn ParityReport::output_shape(self : ParityReport) -> Array[Int32] {
  self.output_shape
}

///|
/// Builds the graph. Weights are graph inputs rather than constants so the graph
/// can be re-run after any training step without being rebuilt -- the same
/// arrangement a deployment uses.
fn parity_graph() -> @ir.Graph raise @core.TorchError {
  let g = @ir.Graph::new(5)
  let conv = g.add_node(@ir.Conv2d, [0, 1, 2], [1, 4, 6, 6], attrs=[1.0, 0.0])
  let relu = g.add_node(@ir.Relu, [conv], [1, 4, 6, 6])
  let pool = g.add_node(@ir.MaxPool2d, [relu], [1, 4, 3, 3], attrs=[2.0, 2.0])
  let flat = g.add_node(@ir.Reshape, [pool], [1, 36], attrs=[1.0, 36.0])
  let logits = g.add_node(@ir.Linear, [flat, 3, 4], [1, 10])
  let probs = g.add_node(@ir.Softmax, [logits], [1, 10], attrs=[1.0])
  ignore(g.set_outputs([probs]))
  g
}

///|
/// Inputs in graph order: image, conv weight `[out, in, kh, kw]`, conv bias,
/// linear weight `[in, out]`, linear bias.
fn parity_inputs(seed : Int32) -> Array[@tensor.Tensor] raise @core.TorchError {
  [
    @tensor.randn([1, 1, 8, 8], seed~),
    @tensor.randn([4, 1, 3, 3], seed=seed + 1),
    @tensor.zeros([4]),
    @tensor.randn([36, 10], seed=seed + 2),
    @tensor.zeros([10]),
  ]
}

///|
pub fn cnn_backend_parity(
  seed~ : Int32 = 91,
) -> ParityReport raise @core.TorchError {
  let g = parity_graph()
  let inputs = parity_inputs(seed)
  let cpu : &@ir.Backend = @ir.CpuRefBackend::new()
  let wasm : &@ir.Backend = @ir.WasmBackend::new()
  let mixed = @ir.plan(g, [wasm, cpu])
  let reference = @ir.plan(g, [cpu])
  let mixed_out = @ir.execute_with_plan(g, inputs, mixed).outputs()[0]
  let reference_out = @ir.execute_with_plan(g, inputs, reference).outputs()[0]
  let mut max_abs_diff = 0.0
  for i, v in reference_out.data {
    let d = (v - mixed_out.data[i]).abs()
    if d > max_abs_diff {
      max_abs_diff = d
    }
  }
  let parts : Array[String] = []
  for id in g.topological_order() {
    parts.push(mixed.backend_of(id))
  }
  let wasm_only_rejected = try {
    ignore(@ir.plan(g, [wasm]))
    false
  } catch {
    @core.BackendUnsupported(_) => true
    _ => false
  }
  {
    segments: mixed.segments().length(),
    boundary_copies: mixed.boundary_copies(),
    backends: parts.join(","),
    max_abs_diff,
    wasm_only_rejected,
    output_shape: mixed_out.shape,
  }
}

///|
test "the mixed plan splits, refuses wasm alone, and still matches bit for bit" {
  let report = cnn_backend_parity()
  assert_eq(report.output_shape, [1, 10])
  // The point of the exercise: conv2d and max_pool2d are outside the wasm claim,
  // so the plan must have at least two segments and pay for the handover.
  assert_true(report.segments >= 2)
  assert_true(report.boundary_copies >= 1)
  assert_true(report.backends.contains("cpu-ref"))
  assert_true(report.backends.contains("wasm"))
  assert_true(report.wasm_only_rejected)
  assert_true(report.max_abs_diff == 0.0)
}

///|
test "parity holds for a second seed, so it is not one lucky draw" {
  let first = cnn_backend_parity(seed=101)
  let second = cnn_backend_parity(seed=202)
  assert_true(first.max_abs_diff == 0.0)
  assert_true(second.max_abs_diff == 0.0)
}
