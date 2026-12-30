///|
/// What the wasm backend claims, checked against the whole operator vocabulary.
///
/// The subset used to be a bare `match` inside `supports_op`, which meant an
/// operator nobody thought about silently became "unsupported" with no stated
/// reason. These tests hold the line in two directions: every operator is either
/// claimed or carries a reason, and the operators that were added to the claim
/// actually produce single-segment plans.

///|
/// Every `OpKind`, in declaration order. Adding an operator means adding it here
/// as well — the same convention `op_coverage_wbtest.mbt` uses for execution.
fn every_op() -> Array[OpKind] {
  [
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    MatMul,
    Relu,
    Sigmoid,
    Tanh,
    Softmax,
    Sum,
    Max,
    Min,
    ArgMax,
    DimMean,
    DimSum,
    Reshape,
    Transpose,
    Conv2d,
    MaxPool2d,
    LayerNorm,
    BatchNorm,
    Linear,
    CrossEntropy,
    Embedding,
    Clamp,
    Permute,
    Narrow,
    Stack,
    AvgPool2d,
    Silu,
    Pad,
    Concat,
    TopK,
    Select,
    Sdpa,
    TopKIndex,
    Einsum,
    Gather,
    TakeRows,
    Exp,
    Log,
    Abs,
    Sqrt,
    MaskedFill,
    Repeat,
    Gelu,
    LeakyRelu,
    LogSoftmax,
    Tril,
    IndexAdd,
    IndexSelect,
    Sort,
    Argsort,
    EqualMask,
    Less,
    Greater,
    LessEqual,
    GreaterEqual,
    Cumsum,
    OneHot,
  ]
}

///|
test "every operator is either claimed or carries a reason" {
  let wasm = WasmBackend::new()
  let mut claimed = 0
  let mut excluded = 0
  for op in every_op() {
    let reason = wasm.unsupported_reason(op)
    if (wasm : &Backend).supports_op(op) {
      claimed = claimed + 1
      // A claimed operator must not also carry an exclusion reason.
      assert_true(reason == "")
    } else {
      excluded = excluded + 1
      // An excluded operator must say why, and the note has to be readable
      // rather than an empty placeholder.
      assert_true(reason.length() > 20)
    }
  }
  assert_eq(claimed + excluded, every_op().length())
  assert_eq(claimed, 52)
  assert_eq(excluded, 9)
}

///|
test "the operators that only move data are claimed" {
  // These do no arithmetic, so simulating them in f32 is exact; leaving them out
  // forced needless segment boundaries in any graph that reshaped its tensors.
  let wasm = WasmBackend::new()
  for
    op in [
      Transpose,
      Narrow,
      Concat,
      Stack,
      Embedding,
      Gather,
      TakeRows,
      Softmax,
      LayerNorm,
    ] {
    assert_true((wasm : &Backend).supports_op(op))
  }
}

///|
/// A graph shaped like the inside of a transformer: matmul, transpose, softmax,
/// a narrowed slice and a concatenation of two views.
fn movement_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(2)
  let mm = g.add_node(MatMul, [0, 1], [2, 4])
  let t = g.add_node(Transpose, [mm], [4, 2], attrs=[0.0, 1.0])
  let sm = g.add_node(Softmax, [t], [4, 2])
  let nr = g.add_node(Narrow, [sm], [4, 1], attrs=[1.0, 0.0, 1.0])
  let cc = g.add_node(Concat, [nr, nr], [4, 2], attrs=[1.0])
  let st = g.add_node(Stack, [cc, cc], [2, 4, 2], attrs=[0.0])
  g.set_outputs([st])
  g
}

///|
test "a movement-heavy graph stays on one wasm segment" {
  let g = movement_graph()
  let wasm : &Backend = WasmBackend::new()
  let cpu : &Backend = CpuRefBackend::new()
  // wasm-only must be feasible at all: before the subset grew, planning this
  // graph against wasm alone raised BackendUnsupported.
  let wasm_plan = plan(g, [wasm])
  assert_eq(wasm_plan.segments().length(), 1)
  assert_eq(wasm_plan.boundary_copies(), 0)
  // The DP is still free to move work to cpu-ref when its cost model prefers it,
  // but that choice is not forced by a missing operator any more.
  let mixed = plan(g, [wasm, cpu])
  assert_true(mixed.is_executable(g, [wasm, cpu]))
  let x = @tensor.randn([2, 3], seed=71)
  let w = @tensor.randn([3, 4], seed=72)
  let wasm_out = execute_with_plan(g, [x, w], wasm_plan).outputs()[0]
  let cpu_out = execute_with_plan(g, [x, w], plan(g, [cpu])).outputs()[0]
  assert_eq(wasm_out.shape, [2, 4, 2])
  // Both backends interpret the same kernels, so the claim is bit-exactness.
  for i, v in cpu_out.data {
    assert_true(v == wasm_out.data[i])
  }
}

///|
test "an embedding gather is claimed too" {
  let g = Graph::new(2)
  let id = g.add_node(Embedding, [0, 1], [2, 3])
  g.set_outputs([id])
  let wasm : &Backend = WasmBackend::new()
  let plan_wasm = plan(g, [wasm])
  assert_eq(plan_wasm.segments().length(), 1)
  let table = @tensor.Tensor::from_data(
    [0.5, 1.0, -0.5, 2.0, -1.0, 0.25, 0.0, 0.75, 1.5, -2.0, 0.125, 1.0],
    [4, 3],
  )
  let idx = @tensor.Tensor::from_data([3, 0], [2], dtype=@core.I32)
  let out = execute_with_plan(g, [table, idx], plan_wasm).outputs()[0]
  assert_eq(out.shape, [2, 3])
  assert_true(out.data[0] == -2.0)
  assert_true(out.data[3] == 0.5)
}

///|
test "the excluded operators still split, with the stated reason reachable" {
  // The converse direction: a reason is not decoration — the ops that carry one
  // must still be routed to the reference backend.
  let g = Graph::new(3)
  let conv = g.add_node(Conv2d, [0, 1, 2], [1, 3, 5, 5], attrs=[1.0, 1.0])
  let relu = g.add_node(Relu, [conv], [1, 3, 5, 5])
  g.set_outputs([relu])
  let wasm = WasmBackend::new()
  let cpu : &Backend = CpuRefBackend::new()
  let p = plan(g, [(wasm : &Backend), cpu])
  assert_eq(p.backend_of(conv), "cpu-ref")
  assert_eq(p.backend_of(relu), "wasm")
  assert_true(wasm.unsupported_reason(Conv2d).contains("windowed"))
}

///|
/// A layer norm inside a wasm graph: the normalisation is a mean, a variance, an
/// rsqrt and an affine map, all of which the subset claims one by one, so a model
/// that normalises its activations no longer falls back for that node.
test "normalisation stays on the wasm segment" {
  let g = Graph::new(3)
  let ln = g.add_node(LayerNorm, [0, 1, 2], [2, 4], attrs=[1.0e-5])
  let sm = g.add_node(Softmax, [ln], [2, 4])
  g.set_outputs([sm])
  let wasm : &Backend = WasmBackend::new()
  let cpu : &Backend = CpuRefBackend::new()
  let wasm_plan = plan(g, [wasm])
  assert_eq(wasm_plan.segments().length(), 1)
  assert_eq(wasm_plan.boundary_copies(), 0)
  let x = @tensor.randn([2, 4], seed=81)
  let gamma = @tensor.Tensor::from_data([1.0, 0.5, 2.0, -1.0], [4])
  let beta = @tensor.Tensor::from_data([0.1, -0.2, 0.0, 0.3], [4])
  let wasm_out = execute_with_plan(g, [x, gamma, beta], wasm_plan).outputs()[0]
  let cpu_out = execute_with_plan(g, [x, gamma, beta], plan(g, [cpu])).outputs()[0]
  assert_eq(wasm_out.shape, [2, 4])
  for i, v in cpu_out.data {
    assert_true(v == wasm_out.data[i])
  }
}
