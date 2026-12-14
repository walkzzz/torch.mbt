///|
fn embed_dims_are(shape : Array[Int32], want : Array[Int32]) -> Bool {
  if shape.length() != want.length() {
    return false
  }
  for i, d in shape {
    if d != want[i] {
      return false
    }
  }
  true
}

///|
fn embed_shape_is(t : @tensor.Tensor, want : Array[Int32]) -> Bool {
  embed_dims_are(t.shape, want)
}

///|
test "embedding gathers rows in the graph interpreter" {
  // weight rows: [0, 1], [2, 3], [4, 5], [6, 7]
  let w = @tensor.Tensor::from_data([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [
    4, 2,
  ])
  let idx = @tensor.Tensor::from_data([2.0, 0.0], [2])
  let g = Graph::new(2)
  let node = g.add_node(Embedding, [0, 1], [2, 2])
  g.set_outputs([node])
  let inferred = g.verify([[4, 2], [2]])
  assert_true(embed_dims_are(inferred[node], [2, 2]))
  let out = execute(g, [w, idx])[0]
  assert_true(embed_shape_is(out, [2, 2]))
  assert_true(out.data[0] == 4.0 && out.data[1] == 5.0)
  assert_true(out.data[2] == 0.0 && out.data[3] == 1.0)
  let eager = @ops.embedding_gather(w, idx)
  assert_true(out.data[0] == eager.data[0] && out.data[3] == eager.data[3])
}

///|
test "rank-2 indices produce a rank-3 embedding tensor" {
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  let idx = @tensor.Tensor::from_data([0.0, 2.0, 1.0, 1.0], [2, 2])
  let g = Graph::new(2)
  let node = g.add_node(Embedding, [0, 1], [2, 2, 2])
  g.set_outputs([node])
  let inferred = g.verify([[3, 2], [2, 2]])
  assert_true(embed_dims_are(inferred[node], [2, 2, 2]))
  let out = execute(g, [w, idx])[0]
  assert_true(embed_shape_is(out, [2, 2, 2]))
  // (1, 1) selects row 1 -> [3, 4]
  assert_true(out.data[6] == 3.0 && out.data[7] == 4.0)
}

///|
test "embedding index outside the vocabulary is rejected at execution" {
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let idx = @tensor.Tensor::from_data([0.0, 5.0], [2])
  let g = Graph::new(2)
  let node = g.add_node(Embedding, [0, 1], [2, 2])
  g.set_outputs([node])
  let caught = try {
    ignore(execute(g, [w, idx]))
    false
  } catch {
    @core.IndexOutOfBounds(_) => true
    _ => false
  }
  assert_true(caught)
}

///|
test "embedding shape claim missing the feature axis is caught by verify" {
  let g = Graph::new(2)
  // [2] indices with dim 2 must yield [2, 2], not [2].
  let node = g.add_node(Embedding, [0, 1], [2])
  ignore(g.set_outputs([node]))
  let caught = try {
    ignore(g.verify([[4, 2], [2]]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(caught)
}

///|
test "repeated indices accumulate gradient on the weight" {
  let w = @tensor.Tensor::from_data(
    [1.0, 1.0, 1.0, 1.0],
    [2, 2],
    requires_grad=true,
  )
  let idx = @tensor.Tensor::from_data([1.0, 1.0, 0.0], [3])
  let out = @ops.embedding_gather(w, idx)
  // Summing the output gives every selected element weight 1 per occurrence.
  let loss = @ops.sum(out)
  loss.backward()
  let gw = w.grad_tensor()
  match gw {
    Some(g) => {
      assert_true(g.data[0] == 1.0 && g.data[1] == 1.0)
      assert_true(g.data[2] == 2.0 && g.data[3] == 2.0)
    }
    None => assert_true(false, msg="embedding weight has no gradient")
  }
}
