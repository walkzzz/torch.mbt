///|
/// Backend that supports nothing, used to test planner failure.
struct NoBackend {
  placeholder : Unit
}

///|
fn NoBackend::new() -> NoBackend {
  { placeholder: (), }
}

///|
impl Backend for NoBackend with fn name(self) {
  ignore(self.placeholder)
  "none"
}

///|
impl Backend for NoBackend with fn supports_op(self, op) {
  ignore(self)
  ignore(op)
  false
}

///|
impl Backend for NoBackend with fn estimate_cost(self, op, shape) {
  ignore(self)
  ignore(op)
  ignore(shape)
  0.0
}

///|
impl Backend for NoBackend with fn lower(self, graph) {
  ignore(self)
  ignore(graph)
  raise @core.BackendUnsupported("nothing supported")
}

///|
fn allclose(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  rtol : Double,
  atol : Double,
) -> Bool {
  if a.shape != b.shape {
    return false
  }
  let tol = @core.Tolerance::new(rtol, atol)
  for i in 0..<a.data.length() {
    if !tol.allows(b.data[i], a.data[i]) {
      return false
    }
  }
  true
}

///|
/// Minimal MLP graph: matmul -> add -> relu -> matmul -> add.
fn mlp_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(5)
  let h = g.add_node(MatMul, [0, 1], [2, 4])
  let h2 = g.add_node(Add, [h, 2], [2, 4])
  let a = g.add_node(Relu, [h2], [2, 4])
  let o = g.add_node(MatMul, [a, 3], [2, 2])
  let y = g.add_node(Add, [o, 4], [2, 2])
  g.set_outputs([y])
  g
}

///|
test "ir executes an mlp like eager ops" {
  let g = mlp_graph()
  assert_eq(g.size(), 5)
  let x = @tensor.randn([2, 3], seed=21)
  let w1 = @tensor.randn([3, 4], seed=22)
  let b1 = @tensor.randn([4], seed=23)
  let w2 = @tensor.randn([4, 2], seed=24)
  let b2 = @tensor.randn([2], seed=25)
  let outs = execute(g, [x, w1, b1, w2, b2])
  assert_eq(outs.length(), 1)
  let eager = @ops.add(
    @ops.matmul(@ops.relu(@ops.add(@ops.matmul(x, w1), b1)), w2),
    b2,
  )
  assert_true(allclose(outs[0], eager, 1.0e-6, 1.0e-7))
}

///|
test "backend selection splits conv from elementwise" {
  let g = Graph::new(6)
  let conv = g.add_node(Conv2d, [0, 1, 2], [1, 3, 5, 5], attrs=[1.0, 1.0])
  let relu = g.add_node(Relu, [conv], [1, 3, 5, 5])
  let pooled = g.add_node(MaxPool2d, [relu], [1, 3, 2, 2], attrs=[2.0, 2.0])
  let flat = g.add_node(Reshape, [pooled], [1, 12], attrs=[1.0, 12.0])
  g.set_outputs([flat])
  let backends : Array[&Backend] = [CpuRefBackend::new(), WasmBackend::new()]
  let p = plan(g, backends)
  // Conv2d and MaxPool2d are not in the wasm subset; relu is.
  assert_eq(p.backend_of(conv), "cpu-ref")
  assert_eq(p.backend_of(relu), "wasm")
  assert_true(p.segments().length() >= 2)
  assert_true(p.boundary_copies() >= 1)
  let text = p.describe()
  assert_true(text.contains("boundary_copies"))
}

///|
test "planner rejects graphs no backend can run" {
  let g = Graph::new(1)
  let y = g.add_node(Neg, [0], [2])
  g.set_outputs([y])
  let backends : Array[&Backend] = [NoBackend::new()]
  let mut failed = false
  ignore(plan(g, backends)) catch {
    _ => failed = true
  }
  assert_true(failed)
}

///|
test "f16 and f32 executions agree within tolerance" {
  let g = mlp_graph()
  let x32 = @tensor.randn([2, 3], dtype=@core.DType::F32, seed=31)
  let w1 = @tensor.randn([3, 4], dtype=@core.DType::F32, seed=32)
  let b1 = @tensor.randn([4], dtype=@core.DType::F32, seed=33)
  let w2 = @tensor.randn([4, 2], dtype=@core.DType::F32, seed=34)
  let b2 = @tensor.randn([2], dtype=@core.DType::F32, seed=35)
  let hi = execute(g, [x32, w1, b1, w2, b2], dtype=@core.DType::F32)
  let lo = execute(g, [x32, w1, b1, w2, b2], dtype=@core.DType::F16)
  // Requirement matrix: F16 rtol 1e-2, atol 1e-3, read from `core`.
  let tol = @core.DType::F16.tolerance()
  assert_true(allclose(lo[0], hi[0], tol.rtol(), tol.atol()))
}

///|
test "graph rejects malformed nodes" {
  let g = Graph::new(2)
  let mut arity_failed = false
  ignore(g.add_node(MatMul, [0], [2, 2])) catch {
    _ => arity_failed = true
  }
  assert_true(arity_failed)
  let mut shape_failed = false
  ignore(g.add_node(Neg, [0], [-1])) catch {
    _ => shape_failed = true
  }
  assert_true(shape_failed)
}

///|
/// `Linear` used to declare arity 2 while `execute` read a third operand for the
/// bias, so any `Linear` node built through `add_node` indexed out of bounds.
/// This pins the three-operand form and the arithmetic it produces.
test "linear node executes with its bias" {
  let g = Graph::new(3)
  let y = g.add_node(Linear, [0, 1, 2], [1, 2])
  g.set_outputs([y])
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])
  let w = @tensor.Tensor::from_data([1.0, 4.0, 2.0, 5.0, 3.0, 6.0], [3, 2])
  let b = @tensor.Tensor::from_data([0.5, -0.5], [2])
  let out = execute(g, [x, w, b])
  assert_true((out[0].data[0] - 14.5).abs() < 1.0e-9)
  assert_true((out[0].data[1] - 31.5).abs() < 1.0e-9)
  // The declared shape must survive inference.
  let inferred = g.verify([[1, 3], [3, 2], [2]])
  assert_true(shapes_equal(inferred[y], [1, 2]))
}

///|
test "bf16 execution stays inside the wider band" {
  let g = mlp_graph()
  let x32 = @tensor.randn([2, 3], dtype=@core.DType::F32, seed=31)
  let w1 = @tensor.randn([3, 4], dtype=@core.DType::F32, seed=32)
  let b1 = @tensor.randn([4], dtype=@core.DType::F32, seed=33)
  let w2 = @tensor.randn([4, 2], dtype=@core.DType::F32, seed=34)
  let b2 = @tensor.randn([2], dtype=@core.DType::F32, seed=35)
  let inputs = [x32, w1, b1, w2, b2]
  let hi = execute(g, inputs, dtype=@core.DType::F32)
  let f16 = execute(g, inputs, dtype=@core.DType::F16)
  let bf16 = execute(g, inputs, dtype=@core.DType::BF16)
  let tol = @core.DType::BF16.tolerance()
  assert_true(allclose(bf16[0], hi[0], tol.rtol(), tol.atol()))
  // BF16 keeps 8 mantissa bits and F16 keeps 11, so the same graph must drift
  // further at BF16 — otherwise the dtype is not actually being applied.
  let bf16_err = @core.max_relative_error(hi[0].data, bf16[0].data)
  let f16_err = @core.max_relative_error(hi[0].data, f16[0].data)
  assert_true(bf16_err >= f16_err)
  assert_true(bf16[0].dtype == @core.DType::BF16)
}
