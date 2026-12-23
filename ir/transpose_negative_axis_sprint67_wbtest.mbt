///|
/// S67: the graph has always read a negative axis from the right -- `dim_of` in
/// `ir/shape_infer.mbt` adds the rank to it before the range check -- so
/// `Transpose` with `d0 = -1` was declared with the right shape and then handed
/// the raw `-1` to the eager kernel, which refused it. Declaration succeeded and
/// execution raised: the worst split, because the failing call is the one the
/// caller does not write.
///
/// Three halves of the same statement:
///
///   - inference really does resolve the axis, which the declaration guard shows
///     by rejecting a document that declares `[2, 3]` for a `[-1, 0]` transpose
///     of `[2, 3]`;
///   - execution now agrees with inference instead of raising;
///   - the negative attribute survives a document round trip and still runs.

///|
test "inference resolves a negative transpose axis, and the declaration must match" {
  // A document that declares `[2, 3]` for a `[-1, 0]` transpose of `[2, 3]` is
  // refused on the way back in: inference says the result is `[3, 2]`, so the
  // declared shape can only be a mistake. This is the proof that the axis was
  // resolved during inference and not simply passed along.
  let wrong = Graph::new(1)
  let mistyped = wrong.add_node(Transpose, [0], [2, 3], attrs=[-1.0, 0.0])
  wrong.set_outputs([mistyped])
  let refused = try {
    ignore(graph_from_json_string(wrong.to_json_string(input_shapes=[[2, 3]])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(refused.has_prefix("ShapeMismatch"))
  // The honest declaration goes through, and execution agrees with eager.
  let g = Graph::new(1)
  let node = g.add_node(Transpose, [0], [3, 2], attrs=[-1.0, 0.0])
  g.set_outputs([node])
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let cpu : &Backend = CpuRefBackend::new()
  let p = plan(g, [cpu])
  let out = execute_with_plan(g, [x], p).outputs()[0]
  assert_eq(out.shape, [3, 2])
  let eager = x.transpose(-1, 0)
  for i in 0..<6 {
    assert_eq(out.data[i], eager.data[i])
  }
}

///|
test "a negative transpose axis survives the document round trip and still runs" {
  let g = Graph::new(1)
  let node = g.add_node(Transpose, [0], [3, 2], attrs=[-2.0, -1.0])
  g.set_outputs([node])
  let back = graph_from_json_string(g.to_json_string(input_shapes=[[2, 3]]))
  assert_eq(back.node(node).shape, [3, 2])
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let cpu : &Backend = CpuRefBackend::new()
  let p = plan(back, [cpu])
  let out = execute_with_plan(back, [x], p).outputs()[0]
  assert_eq(out.shape, [3, 2])
  let eager = x.transpose(0, 1)
  for i in 0..<6 {
    assert_eq(out.data[i], eager.data[i])
  }
}
