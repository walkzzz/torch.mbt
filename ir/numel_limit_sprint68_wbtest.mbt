///|
/// S68: the graph declares the same shapes the tensors hold, so it has to refuse
/// the same sizes -- at declaration, where the caller is, not at execution.
///
/// `Graph::add_node` already refuses a negative axis in a node shape; a product
/// that does not fit was accepted, and the document then described a node with
/// billions of elements. Execution would eventually raise from the tensor
/// constructor, but a document is a thing people ship and store: it should not be
/// loadable if none of its nodes can exist.
///
/// The S67 rule applies unchanged here: whatever the eager side refuses, the
/// graph refuses too, with the same sentence.

///|
test "a node shape that cannot be indexed is refused at declaration" {
  let refused = try {
    ignore(Graph::new(1).add_node(Transpose, [0], [65536, 65536]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    refused, "InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // A negative axis is still the first thing refused, as before.
  let negative = try {
    ignore(Graph::new(1).add_node(Transpose, [0], [2, -1]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(negative, "InvalidArgument: negative dimension in node shape")
}

///|
test "a document carrying an unrepresentable node shape will not load" {
  let text = "{\"format\":\"mtorch-graph/1\",\"inputs\":[[65536,1]],\"nodes\":[{\"op\":\"transpose\",\"inputs\":[0],\"shape\":[65536,65536],\"attrs\":[0,1]}],\"outputs\":[1]}"
  let refused = try {
    ignore(graph_from_json_string(text))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    refused, "InvalidArgument: shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
}

///|
test "a legal graph still builds and runs" {
  let g = Graph::new(1)
  let node = g.add_node(Transpose, [0], [3, 2])
  g.set_outputs([node])
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let cpu : &Backend = CpuRefBackend::new()
  let p = plan(g, [cpu])
  let out = execute_with_plan(g, [x], p).outputs()[0]
  assert_eq(out.shape, [3, 2])
  assert_eq(out.data[0], 1.0)
}
