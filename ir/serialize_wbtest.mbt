///|
/// Persistence tests.
///
/// A round trip is only worth anything if the reloaded graph still computes the
/// same tensor, so every happy-path test here executes both copies and compares
/// bit for bit. The rejection tests matter just as much: a document that no
/// longer matches the operator set must fail to load instead of loading into a
/// graph that runs with the wrong meaning.

///|
fn values_equal(a : @tensor.Tensor, b : @tensor.Tensor) -> Bool {
  if a.shape.length() != b.shape.length() {
    return false
  }
  for i, d in a.shape {
    if d != b.shape[i] {
      return false
    }
  }
  let da = a.data
  let db = b.data
  if da.length() != db.length() {
    return false
  }
  for i, v in da {
    if v != db[i] {
      return false
    }
  }
  true
}

///|
fn two_layer_graph() -> Graph raise @core.TorchError {
  // relu(x @ w1) @ w2: three external inputs, shapes pinned so verification has
  // something to check.
  let g = Graph::new(3)
  let h = g.add_node(MatMul, [0, 1], [2, 3])
  let r = g.add_node(Relu, [h], [2, 3])
  let o = g.add_node(MatMul, [r, 2], [2, 1])
  g.set_outputs([o])
  g
}

///|
test "graph round trip executes bit for bit" {
  let g = two_layer_graph()
  let shapes : Array[Array[Int32]] = [[2, 4], [4, 3], [3, 1]]
  let text = g.to_json_string(input_shapes=shapes)
  let back = graph_from_json_string(text)
  inspect(back.describe() == g.describe(), content="true")
  inspect(back.size(), content="3")
  let x = @tensor.Tensor::from_data(
    [1.0, -2.0, 0.5, 3.0, -0.25, 0.75, 1.5, -1.0],
    [2, 4],
  )
  let w1 = @tensor.Tensor::from_data(
    [0.1, -0.2, 0.3, 0.4, 0.5, -0.6, -0.7, 0.8, 0.9, -1.0, 0.2, 0.3],
    [4, 3],
  )
  let w2 = @tensor.Tensor::from_data([0.5, -0.25, 0.75], [3, 1])
  let left = execute(g, [x, w1, w2])
  let right = execute(back, [x, w1, w2])
  inspect(values_equal(left[0], right[0]), content="true")
}

///|
test "serialised document is tagged and self describing" {
  let g = two_layer_graph()
  let text = g.to_json_string(input_shapes=[[2, 4], [4, 3], [3, 1]])
  inspect(text.contains("mtorch-graph/2"), content="true")
  inspect(text.contains("\"inputs\""), content="true")
  inspect(text.contains("\"relu\""), content="true")
}

///|
test "shape inference rejects a document whose shapes drifted" {
  // A relu cannot widen 3 columns to 4; the document is internally inconsistent
  // even though every field is well typed.
  let text = "{\"format\":\"mtorch-graph/1\",\"inputs\":[[2,3]],\"nodes\":[{\"op\":\"relu\",\"inputs\":[0],\"shape\":[2,4],\"attrs\":[]}],\"outputs\":[1]}"
  let mut failed = false
  ignore(graph_from_json_string(text)) catch {
    _ => failed = true
  }
  inspect(failed, content="true")
}

///|
test "unknown operator and bad tag are refused" {
  let unknown = "{\"format\":\"mtorch-graph/1\",\"inputs\":[[2,3]],\"nodes\":[{\"op\":\"frobnicate\",\"inputs\":[0],\"shape\":[2,3],\"attrs\":[]}],\"outputs\":[1]}"
  let mut caught_unknown = false
  ignore(graph_from_json_string(unknown)) catch {
    _ => caught_unknown = true
  }
  inspect(caught_unknown, content="true")
  let old = "{\"format\":\"mtorch-graph/0\",\"inputs\":[[2,3]],\"nodes\":[],\"outputs\":[]}"
  let mut caught_tag = false
  ignore(graph_from_json_string(old)) catch {
    _ => caught_tag = true
  }
  inspect(caught_tag, content="true")
}

///|
test "arity mismatch and missing fields are refused" {
  // Binary operator with one operand: the load path must not build a node that
  // `execute` would later index past.
  let short = "{\"format\":\"mtorch-graph/1\",\"inputs\":[[2,3]],\"nodes\":[{\"op\":\"add\",\"inputs\":[0],\"shape\":[2,3],\"attrs\":[]}],\"outputs\":[1]}"
  let mut caught_arity = false
  ignore(graph_from_json_string(short)) catch {
    _ => caught_arity = true
  }
  inspect(caught_arity, content="true")
  let no_nodes = "{\"format\":\"mtorch-graph/1\",\"inputs\":[[2,3]]}"
  let mut caught_missing = false
  ignore(graph_from_json_string(no_nodes)) catch {
    _ => caught_missing = true
  }
  inspect(caught_missing, content="true")
}

///|
test "attrs survive the round trip" {
  let g = Graph::new(1)
  let id = g.add_node(Clamp, [0], [4], attrs=[-0.5, 0.5])
  g.set_outputs([id])
  let back = graph_from_json_string(g.to_json_string(input_shapes=[[4]]))
  let x = @tensor.Tensor::from_data([-1.0, -0.2, 0.3, 2.0], [4])
  let a = execute(g, [x])
  let clamped = execute(back, [x])
  inspect(values_equal(a[0], clamped[0]), content="true")
  inspect(back.node(1).attrs.length(), content="2")
  // Ids below the input count name graph inputs, not nodes.
  let mut caught = false
  ignore(back.node(0)) catch {
    _ => caught = true
  }
  inspect(caught, content="true")
}

///|
test "names introduced after the format still parse" {
  // The operator spelling is the document's ABI: an operator that exists but is
  // missing from the reader would make every saved graph containing it
  // unloadable, which is why `parse` is exercised for a recently added name.
  let g = Graph::new(3)
  let att = g.add_node(Sdpa, [0, 1, 2], [2, 3, 4])
  g.set_outputs([att])
  let text = g.to_json_string(input_shapes=[[2, 3, 4], [2, 5, 4], [2, 5, 4]])
  inspect(text.contains("scaled_dot_product_attention"), content="true")
  let back = graph_from_json_string(text)
  inspect(back.size(), content="1")
  let q = @tensor.randn([2, 3, 4], seed=41)
  let k = @tensor.randn([2, 5, 4], seed=42)
  let v = @tensor.randn([2, 5, 4], seed=43)
  let left = execute(g, [q, k, v])[0]
  let right = execute(back, [q, k, v])[0]
  inspect(values_equal(left, right), content="true")
}

///|
test "symbolic attributes travel as text" {
  // `einsum` used to smuggle its spec through the numeric attribute array as
  // character codes. Version 2 gives the node a text field, so the document now
  // reads the way a person would write it and nothing has to be decoded to see
  // which contraction a saved model performs.
  let g = Graph::new(2)
  let node = g.add_node(Einsum, [0, 1], [2, 4], text="ij,jk->ik")
  g.set_outputs([node])
  let text = g.to_json_string(input_shapes=[[2, 3], [3, 4]])
  inspect(text.contains("\"text\":\"ij,jk->ik\""), content="true")
  let back = graph_from_json_string(text)
  inspect(back.node(2).text(), content="ij,jk->ik")
  inspect(back.node(2).attrs.length(), content="0")
  let a = @tensor.randn([2, 3], seed=61)
  let b = @tensor.randn([3, 4], seed=62)
  inspect(
    values_equal(execute(g, [a, b])[0], execute(back, [a, b])[0]),
    content="true",
  )
}

///|
test "version 1 documents keep loading" {
  // Saved models are the reason the format has a version at all: a reader that
  // dropped version 1 would strand every graph exported before this change.
  let doc = "{\"format\":\"mtorch-graph/1\",\"inputs\":[[2,3],[3,4]],\"nodes\":[{\"op\":\"einsum\",\"inputs\":[0,1],\"shape\":[2,4],\"attrs\":[2,105,106,2,106,107,2,105,107]}],\"outputs\":[2]}"
  let back = graph_from_json_string(doc)
  inspect(back.node(2).text().length(), content="0")
  inspect(back.node(2).attrs.length(), content="9")
  let a = @tensor.randn([2, 3], seed=63)
  let b = @tensor.randn([3, 4], seed=64)
  inspect(
    values_equal(execute(back, [a, b])[0], @ops.einsum("ij,jk->ik", a, b)),
    content="true",
  )
}

///|
test "a malformed text field is refused" {
  let doc = "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]],\"nodes\":[{\"op\":\"relu\",\"inputs\":[0],\"shape\":[2,3],\"attrs\":[],\"text\":7}],\"outputs\":[1]}"
  let mut caught = false
  ignore(graph_from_json_string(doc)) catch {
    @core.IoError(_) => caught = true
    _ => ()
  }
  inspect(caught, content="true")
}

///|
test "take_rows round trips through the document format" {
  // The row list is a graph *input*, not an attribute, so the round trip has to
  // keep two operands in order; swapping them would index the index.
  let g = Graph::new(2)
  let node = g.add_node(TakeRows, [0, 1], [2, 3])
  g.set_outputs([node])
  let text = g.to_json_string(input_shapes=[[4, 3], [2]])
  inspect(text.contains("take_rows"), content="true")
  let back = graph_from_json_string(text)
  let table = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    [4, 3],
  )
  let rows = @tensor.Tensor::from_data([3.0, 1.0], [2], dtype=@core.I32)
  let left = execute(g, [table, rows])[0]
  let right = execute(back, [table, rows])[0]
  inspect(values_equal(left, right), content="true")
  inspect(right.get2(0, 0) == 10.0, content="true")
}
