///|
fn view_same(a : Array[Double], b : Array[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i, v in a {
    if v != b[i] {
      return false
    }
  }
  true
}

///|
fn view_shape(t : @tensor.Tensor) -> Array[Int32] {
  t.shape
}

///|
test "reshape then transpose matches the eager chain" {
  // [2, 3] -> reshape [3, 2] -> transpose(0, 1) -> [2, 3] -> add with itself.
  let g = Graph::new(1)
  let flat = g.add_node(Reshape, [0], [3, 2], attrs=[3.0, 2.0])
  let flipped = g.add_node(Transpose, [flat], [2, 3], attrs=[0.0, 1.0])
  let doubled = g.add_node(Add, [flipped, flipped], [2, 3])
  g.set_outputs([doubled])
  // Declared shapes must survive verification before anything runs.
  let inferred = g.verify([[2, 3]])
  assert_true(inferred[flat].length() == 2)
  assert_true(inferred[flat][0] == 3)
  assert_true(inferred[doubled].length() == 2)
  assert_true(inferred[doubled][0] == 2 && inferred[doubled][1] == 3)
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let out = execute(g, [x])[0]
  let eager = @ops.add(
    x.reshape([3, 2]).transpose(0, 1),
    x.reshape([3, 2]).transpose(0, 1),
  )
  assert_true(view_same(out.data, eager.data))
  assert_true(view_shape(out)[0] == 2 && view_shape(out)[1] == 3)
  // reshape [2, 3] -> [3, 2] keeps row-major order, transposing swaps it back.
  assert_true(out.data[0] == 2.0)
  assert_true(out.data[5] == 12.0)
}

///|
test "rank-3 transpose swaps the requested axes" {
  let g = Graph::new(1)
  // [2, 3, 4] with dims (0, 2) -> [4, 3, 2].
  let swapped = g.add_node(Transpose, [0], [4, 3, 2], attrs=[0.0, 2.0])
  g.set_outputs([swapped])
  let inferred = g.verify([[2, 3, 4]])
  assert_true(inferred[swapped].length() == 3)
  assert_true(inferred[swapped][0] == 4)
  assert_true(inferred[swapped][1] == 3)
  assert_true(inferred[swapped][2] == 2)
  let data : Array[Double] = []
  for i in 0..<24 {
    data.push(i.to_double())
  }
  let x = @tensor.Tensor::from_data(data, [2, 3, 4])
  let out = execute(g, [x])[0]
  let eager = x.transpose(0, 2)
  assert_true(view_same(out.data, eager.data))
  // Element (0, 0, 0) of the source becomes (0, 0, 0); (1, 2, 3) -> (3, 2, 1).
  assert_true(out.data[0] == 0.0)
  let idx = (3 * 3 + 2) * 2 + 1
  assert_true(out.data[idx] == 23.0)
}

///|
test "reshape that changes the element count is rejected by verify" {
  let g = Graph::new(1)
  // 6 elements declared as 3 x 3 = 9: the declared shape is a lie.
  let bad = g.add_node(Reshape, [0], [3, 3], attrs=[3.0, 3.0])
  ignore(g.set_outputs([bad]))
  let caught = try {
    ignore(g.verify([[2, 3]]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(caught)
  // The same graph with a truthful declaration executes fine.
  let ok = Graph::new(1)
  let good = ok.add_node(Reshape, [0], [6], attrs=[6.0])
  ignore(ok.set_outputs([good]))
  let inferred = ok.verify([[2, 3]])
  assert_true(inferred[good].length() == 1 && inferred[good][0] == 6)
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  assert_true(execute(ok, [x])[0].data.length() == 6)
}

///|
test "views survive the low-precision path" {
  let g = Graph::new(1)
  let flat = g.add_node(Reshape, [0], [4], attrs=[4.0])
  let col = g.add_node(Reshape, [flat], [4, 1], attrs=[4.0, 1.0])
  g.set_outputs([col])
  let x = @tensor.Tensor::from_data([0.1, 1.0 / 3.0, -2.5, 1.0e-3], [2, 2])
  let f16 = execute(g, [x], dtype=@core.F16)[0]
  let f32 = execute(g, [x])[0]
  assert_true(f16.dtype == @core.F16)
  assert_true(f32.dtype == @core.F32)
  // Views do not reorder data, so the rounded values must line up element-wise.
  assert_true(f16.data.length() == 4 && f32.data.length() == 4)
  assert_true(f16.data[1] != f32.data[1])
  assert_true(f16.data[0] == @core.F16.cast_value(0.1))
}
