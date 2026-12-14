///|
fn graph_close(a : @tensor.Tensor, b : @tensor.Tensor, tol : Double) -> Bool {
  if a.data.length() != b.data.length() {
    return false
  }
  for i, v in a.data {
    if (v - b.data[i]).abs() > tol {
      return false
    }
  }
  true
}

///|
fn graph_bias(layer : @nn.Linear) -> @tensor.Tensor raise @core.TorchError {
  match layer.bias_tensor() {
    Some(b) => b
    None => raise @core.InvalidArgument("demo linear layer has no bias")
  }
}

///|
test "graph mlp inference reproduces the eager model" {
  let batch = 8
  let in_features = 16
  let hidden = 32
  let out_features = 4
  let (first, second) = make_layers(in_features, hidden, out_features, 7)
  let x = @tensor.randn([batch, in_features], seed=9)
  let model = @nn.Sequential::new([first, @nn.ReLU::new(), second])
  let eager = model.apply(x)
  let w1 = first.weight().transpose(0, 1)
  let w2 = second.weight().transpose(0, 1)
  let g = mlp_graph(batch, in_features, hidden, out_features)
  let inferred = g.verify(
    mlp_graph_input_shapes(batch, in_features, hidden, out_features),
  )
  // `verify` returns one shape per value slot (inputs included); the run below is
  // what pins the output shape.
  ignore(inferred)
  let out = @ir.execute(g, [x, w1, graph_bias(first), w2, graph_bias(second)])[0]
  assert_true(out.shape[0] == batch && out.shape[1] == out_features)
  // Both paths run the same kernels on the same values, so this is exact.
  assert_true(graph_close(out, eager, 1.0e-12))
}

///|
test "planned mlp execution matches eager across backend boundaries" {
  let batch = 4
  let in_features = 8
  let hidden = 12
  let out_features = 3
  let (first, second) = make_layers(in_features, hidden, out_features, 11)
  let x = @tensor.randn([batch, in_features], seed=13)
  let model = @nn.Sequential::new([first, @nn.ReLU::new(), second])
  let eager = model.apply(x)
  let inputs : Array[@tensor.Tensor] = [
    x,
    first.weight().transpose(0, 1),
    graph_bias(first),
    second.weight().transpose(0, 1),
    graph_bias(second),
  ]
  let g = mlp_graph(batch, in_features, hidden, out_features)
  let wasm : &@ir.Backend = @ir.WasmBackend::new()
  let cpu : &@ir.Backend = @ir.CpuRefBackend::new()
  let p = @ir.plan(g, [wasm, cpu])
  // The affine layers are outside the wasm subset, ReLU is inside it.
  assert_true(p.segments().length() == 3)
  let run = @ir.execute_with_plan(g, inputs, p)
  assert_true(run.outputs().length() == 1)
  assert_true(run.transfers() == p.boundary_copies())
  assert_true(graph_close(run.outputs()[0], eager, 1.0e-12))
}

///|
test "f16 graph inference stays inside the documented tolerance" {
  let batch = 4
  let in_features = 6
  let hidden = 5
  let out_features = 2
  let (first, second) = make_layers(in_features, hidden, out_features, 3)
  let x = @tensor.randn([batch, in_features], seed=5)
  let inputs : Array[@tensor.Tensor] = [
    x,
    first.weight().transpose(0, 1),
    graph_bias(first),
    second.weight().transpose(0, 1),
    graph_bias(second),
  ]
  let g = mlp_graph(batch, in_features, hidden, out_features)
  let f32_out = @ir.execute(g, inputs)[0]
  let f16_out = @ir.execute(g, inputs, dtype=@core.F16)[0]
  // F16 tolerance is 1e-2 absolute on the document's matrix.
  assert_true(graph_close(f16_out, f32_out, 1.0e-2))
}
