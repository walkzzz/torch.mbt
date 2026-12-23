///|
/// S66: the same empty batch, one layer out. The IR executes attention through the
/// eager kernel, so the crash was reachable from a graph too — a graph document is
/// the form a caller ships, and a shape that works in eager but aborts the
/// interpreter is the worst kind of divergence between the two paths.
///
/// Shape inference has to accept the zero batch here, and execution has to hand
/// back `[0, T, D]` rather than an empty `outputs()` list or a dead process.

///|
test "an attention graph over an empty batch executes to an empty tensor" {
  let g = Graph::new(3)
  let att = g.add_node(Sdpa, [0, 1, 2], [2, 3, 4])
  g.set_outputs([att])
  let inputs : Array[@tensor.Tensor] = [
    @tensor.zeros([0, 2, 3]),
    @tensor.zeros([0, 4, 3]),
    @tensor.zeros([0, 4, 3]),
  ]
  let cpu : &Backend = CpuRefBackend::new()
  let p = plan(g, [cpu])
  let out = execute_with_plan(g, inputs, p).outputs()[0]
  assert_eq(out.shape, [0, 2, 3])
  assert_eq(out.numel(), 0)
}

///|
test "the declared empty shape survives serialization" {
  let g = Graph::new(3)
  let att = g.add_node(Sdpa, [0, 1, 2], [0, 2, 3])
  g.set_outputs([att])
  let back = graph_from_json_string(
    g.to_json_string(input_shapes=[[0, 2, 3], [0, 4, 3], [0, 4, 3]]),
  )
  assert_eq(back.node(att).shape, [0, 2, 3])
}
