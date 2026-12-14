///|
fn reduce_same(a : Array[Double], b : Array[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i, v in a {
    if (v - b[i]).abs() > 1.0e-12 {
      return false
    }
  }
  true
}

///|
fn reduce_shape_is(t : @tensor.Tensor, want : Array[Int32]) -> Bool {
  if t.shape.length() != want.length() {
    return false
  }
  for i, d in t.shape {
    if d != want[i] {
      return false
    }
  }
  true
}

///|
test "dim sum drops or keeps the axis like the eager operator" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let g = Graph::new(1)
  let plain = g.add_node(DimSum, [0], [2], attrs=[1.0, 0.0])
  g.set_outputs([plain])
  let verified = g.verify([[2, 3]])
  assert_true(verified[plain].length() == 1 && verified[plain][0] == 2)
  let dropped = execute(g, [x])[0]
  assert_true(reduce_shape_is(dropped, [2]))
  assert_true(reduce_same(dropped.data, @ops.sum_dim(x, 1).data))
  let g2 = Graph::new(1)
  let kept2 = g2.add_node(DimSum, [0], [2, 1], attrs=[1.0, 1.0])
  g2.set_outputs([kept2])
  let verified2 = g2.verify([[2, 3]])
  assert_true(verified2[kept2].length() == 2)
  assert_true(verified2[kept2][1] == 1)
  let with_axis = execute(g2, [x])[0]
  assert_true(reduce_shape_is(with_axis, [2, 1]))
  assert_true(
    reduce_same(with_axis.data, @ops.sum_dim(x, 1, keepdim=true).data),
  )
  // Sums: rows 1+2+3 = 6 and 4+5+6 = 15.
  assert_true(dropped.data[0] == 6.0 && dropped.data[1] == 15.0)
}

///|
test "dim mean on rank 3 matches eager for every axis" {
  let data : Array[Double] = []
  for i in 0..<8 {
    data.push(i.to_double())
  }
  let x = @tensor.Tensor::from_data(data, [2, 2, 2])
  for dim in 0..<3 {
    let g = Graph::new(1)
    let dropped = g.add_node(DimMean, [0], [], attrs=[dim.to_double(), 0.0])
    ignore(dropped)
    // Declared shape must be computed rather than guessed: infer first.
    let shapes = g.infer_shapes([[2, 2, 2]])
    let want = shapes[dropped]
    let g2 = Graph::new(1)
    let node = g2.add_node(DimMean, [0], want, attrs=[dim.to_double(), 0.0])
    g2.set_outputs([node])
    let out = execute(g2, [x])[0]
    let eager = @ops.mean_dim(x, dim)
    assert_true(reduce_shape_is(out, want))
    assert_true(reduce_same(out.data, eager.data))
    // keepdim turns the dropped axis into 1 without changing the values.
    let g3 = Graph::new(1)
    let kept = g3.add_node(DimMean, [0], [0, 0, 0], attrs=[dim.to_double(), 1.0])
    let kept_shape = g3.infer_shapes([[2, 2, 2]])[kept]
    let g4 = Graph::new(1)
    let kept_node = g4.add_node(DimMean, [0], kept_shape, attrs=[
      dim.to_double(),
      1.0,
    ])
    g4.set_outputs([kept_node])
    let kept_out = execute(g4, [x])[0]
    assert_true(kept_shape.length() == 3)
    assert_true(kept_shape[dim] == 1)
    assert_true(reduce_same(kept_out.data, out.data))
  }
}

///|
test "negative dim agrees between IR and eager" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let g = Graph::new(1)
  let node = g.add_node(DimSum, [0], [2], attrs=[-1.0, 0.0])
  g.set_outputs([node])
  let out = execute(g, [x])[0]
  assert_true(reduce_same(out.data, @ops.sum_dim(x, -1).data))
  assert_true(out.data[0] == 6.0 && out.data[1] == 15.0)
}

///|
test "dim sum declared with the wrong keepdim shape is caught by verify" {
  let g = Graph::new(1)
  // Reducing dim 1 of [2, 3] with keepdim=false yields [2], not [3].
  let node = g.add_node(DimSum, [0], [3], attrs=[1.0, 0.0])
  ignore(g.set_outputs([node]))
  let caught = try {
    ignore(g.verify([[2, 3]]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(caught)
}
