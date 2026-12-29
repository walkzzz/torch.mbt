///|
/// A hardware target that can inspect a graph and produce a lowered program.
///
/// Backends never see vendor-private operators: the only vocabulary they receive
/// is `OpKind`. `lower` returns a textual program until codegen backends exist.
pub(open) trait Backend {
  fn name(Self) -> String
  fn supports_op(Self, OpKind) -> Bool
  fn estimate_cost(Self, OpKind, Array[Int32]) -> Double
  fn lower(Self, Graph) -> String raise @core.TorchError
}

///|
/// Reference backend: every operator is supported and evaluated in the host
/// precision. This is the correctness oracle for cross-backend tests.
pub struct CpuRefBackend {
  placeholder : Unit
}

///|
pub fn CpuRefBackend::new() -> CpuRefBackend {
  { placeholder: (), }
}

///|
pub impl Backend for CpuRefBackend with fn name(self) {
  ignore(self)
  "cpu-ref"
}

///|
pub impl Backend for CpuRefBackend with fn supports_op(self, op) {
  ignore(self)
  ignore(op)
  true
}

///|
pub impl Backend for CpuRefBackend with fn estimate_cost(self, op, shape) {
  ignore(self)
  cost_of(op, shape, 1.0, 4.0)
}

///|
pub impl Backend for CpuRefBackend with fn lower(self, graph) {
  ignore(self)
  render_program("cpu-ref", graph)
}

///|
/// WebAssembly subset backend used to exercise backend selection and fallback.
///
/// The claim is "what an f32 wasm build could lower without new machinery", and
/// it is written as a reason table rather than a bare match on purpose: a
/// missing operator and a deliberately excluded one look identical from outside,
/// so every exclusion has to say why. `unsupported_reason` is that table, and
/// `supports_op` is derived from it, which keeps the two from drifting.
pub struct WasmBackend {
  placeholder : Unit
}

///|
pub fn WasmBackend::new() -> WasmBackend {
  { placeholder: (), }
}

///|
pub impl Backend for WasmBackend with fn name(self) {
  ignore(self)
  "wasm"
}

///|
/// The operators this backend does not claim, and why.
///
/// Operators that only move or gather data (`transpose`, `permute`, `narrow`,
/// `concat`, `stack`, `embedding`) belong to the subset even though they look
/// heavy: they do no arithmetic, so an f32 simulation of them is exact. Softmax
/// is exp/sum/div, and layer normalisation is a mean, a variance, an rsqrt and an
/// affine map over the last axis — every part already claimed separately, so both
/// belonged in the subset and their absence was an oversight. What stays out is
/// what a real port would need a new kernel for.
pub fn WasmBackend::unsupported_reason(
  self : WasmBackend,
  op : OpKind,
) -> String {
  ignore(self)
  match op {
    ArgMax =>
      "argmax is a serial scan with no portable SIMD form; the planner pins it to cpu-ref"
    Conv2d | MaxPool2d | AvgPool2d =>
      "windowed loops are the expensive part of a real port: no lowered wasm kernel yet"
    BatchNorm =>
      "normalises across the batch axis and carries running statistics; neither is a per-row composition"
    CrossEntropy =>
      "the fused log-softmax + nll kernel does not exist; the composition is expressible as primitives"
    Einsum =>
      "a general contraction would need the whole einsum machinery inside the backend"
    Sort | Argsort =>
      "a stable comparator pass along an axis is not an elementwise or contraction kernel; no lowered wasm sort yet"
    _ => ""
  }
}

///|
pub impl Backend for WasmBackend with fn supports_op(self, op) {
  self.unsupported_reason(op) == ""
}

///|
pub impl Backend for WasmBackend with fn estimate_cost(self, op, shape) {
  ignore(self)
  // SIMD elementwise math is cheap on wasm, matmul is not.
  cost_of(op, shape, 0.5, 6.0)
}

///|
pub impl Backend for WasmBackend with fn lower(self, graph) {
  ignore(self)
  render_program("wasm", graph)
}

///|
/// `per_element` scales with the number of output elements, `heavy` replaces the
/// factor for compute-bound operators.
fn cost_of(
  op : OpKind,
  shape : Array[Int32],
  per_element : Double,
  heavy : Double,
) -> Double {
  let mut n = 1
  for d in shape {
    n = n * d
  }
  let factor = if op.is_compute_heavy() { heavy } else { per_element }
  // Reshape and transpose are metadata-only in the reference runtime.
  let metadata_only = match op {
    Reshape | Transpose | Permute => true
    _ => false
  }
  if metadata_only {
    0.0
  } else {
    n.max(1).to_double() * factor
  }
}

///|
fn render_program(backend : String, graph : Graph) -> String {
  let buf = StringBuilder()
  buf.write_string("# lowered for \{backend}: \{graph.size()} nodes\n")
  for n in graph.nodes() {
    buf.write_string("\{n.op.to_str()} -> \{@core.shape_to_str(n.shape)}\n")
  }
  buf.to_string()
}
