///|
/// S30: the sentences shape inference uses to refuse a graph.
///
/// Shape inference is where a graph either means something or does not, and it
/// runs on the load path -- so its refusals are the reader's error messages, not
/// an internal assertion. Two kinds sit side by side and are deliberately
/// different exceptions: `InvalidArgument` when the graph is malformed in a way
/// no shape could fix (an operator handed the wrong rank of operand, a `permute`
/// listing the wrong number of axes), and `ShapeMismatch` when the operands are
/// individually fine but do not fit together (a `concat` whose non-axis dims
/// disagree, a pooling window wider than the input).
///
/// The numbers in the sentence are part of the contract: "concat axis 1 differs:
/// 3 vs 4" says which axis and both widths, while "concat failed" would leave
/// the reader to bisect a graph by hand.

///|
fn sprint30_error(
  op : OpKind,
  shapes : Array[Array[Int32]],
  attrs : Array[Double],
) -> String {
  try {
    ignore(op.infer_shape(shapes, attrs))
    ""
  } catch {
    e => e.to_str()
  }
}

///|
test "an operator handed the wrong rank of operand is an argument problem" {
  // gather wants the index to have the data's rank; it is a property of the
  // operands as written, so no shape could make it right.
  assert_eq(
    sprint30_error(Gather, [[2, 3], [4]], []),
    "InvalidArgument: gather index rank 1 must equal data rank 2",
  )
  assert_eq(
    sprint30_error(Gather, [[2, 3], [2, 3, 4]], []),
    "InvalidArgument: gather index rank 3 must equal data rank 2",
  )
  // take_rows replaces the leading axis, so a scalar data tensor has none.
  assert_eq(
    sprint30_error(TakeRows, [[], [3]], []),
    "InvalidArgument: take_rows needs at least one axis",
  )
  assert_eq(
    sprint30_error(TakeRows, [[2, 3], [2, 2]], []),
    "InvalidArgument: take_rows expects a rank-1 index tensor, got rank 2",
  )
  // topk reads the last axis, so a rank-0 operand has nothing to read.
  assert_eq(
    sprint30_error(TopK, [[]], [2.0]),
    "InvalidArgument: topk needs at least one axis",
  )
}

///|
test "an embedding table must be two-dimensional" {
  assert_eq(
    sprint30_error(Embedding, [[10, 4, 2], [5]], []),
    "InvalidArgument: embedding weight must be [num_embeddings, dim], got rank 3",
  )
  // The shape that is right: the index shape with the embedding width appended.
  assert_eq(Embedding.infer_shape([[10, 4], [5]], []), [5, 4])
}

///|
test "permute names the axis it could not find, as written" {
  assert_eq(
    sprint30_error(Permute, [[2, 3, 4]], [0.0, 1.0]),
    "InvalidArgument: permute expects 3 dims, got 2",
  )
  // The message echoes the number the document held, not the wrapped one: a
  // reader looking at "-9" in the file needs to see -9 in the error.
  assert_eq(
    sprint30_error(Permute, [[2, 3, 4]], [0.0, 1.0, 3.0]),
    "InvalidArgument: permute dim 3 out of range for rank 3",
  )
  assert_eq(
    sprint30_error(Permute, [[2, 3, 4]], [0.0, 1.0, -9.0]),
    "InvalidArgument: permute dim -9 out of range for rank 3",
  )
  // Negative indices count from the end, so -1 is the last axis and legal.
  assert_eq(Permute.infer_shape([[2, 3, 4]], [0.0, -1.0, 1.0]), [2, 4, 3])
}

///|
test "a pooling window is checked against the numbers in the attributes" {
  // kernel 0 is not a window size; the guard fires before any geometry.
  assert_eq(
    sprint30_error(MaxPool2d, [[1, 1, 4, 4]], [0.0]),
    "InvalidArgument: max_pool2d kernel and stride must be >= 1",
  )
  assert_eq(
    sprint30_error(AvgPool2d, [[1, 1, 4, 4]], [0.0]),
    "InvalidArgument: avg_pool2d kernel and stride must be >= 1",
  )
  // Now the geometry: a 3x3 window over a 2x2 image is a shape problem, and the
  // sentence is the same one the operator-level test pins.
  assert_eq(
    sprint30_error(AvgPool2d, [[1, 1, 2, 2]], [3.0]),
    "ShapeMismatch: avg_pool2d window larger than input",
  )
  assert_eq(
    sprint30_error(MaxPool2d, [[1, 1, 2, 2]], [3.0]),
    "ShapeMismatch: max_pool2d window larger than input",
  )
  // A stride wider than the window still produces one output cell, so it is not
  // the same refusal: 4x4 with kernel 2, stride 3 leaves 1x1.
  assert_eq(MaxPool2d.infer_shape([[1, 1, 4, 4]], [2.0, 3.0]), [1, 1, 1, 1])
}

///|
test "concat names the axis that differs and both widths" {
  // Axis 0 is the concatenation axis here, so axis 1 has to agree.
  assert_eq(
    sprint30_error(Concat, [[2, 3], [2, 4]], [0.0]),
    "ShapeMismatch: concat axis 1 differs: 3 vs 4",
  )
  assert_eq(
    sprint30_error(Concat, [[2, 3], [2, 5]], [0.0]),
    "ShapeMismatch: concat axis 1 differs: 3 vs 5",
  )
  // Different ranks are caught first and get their own sentence.
  assert_eq(
    sprint30_error(Concat, [[2, 3], [2, 3, 1]], [0.0]),
    "ShapeMismatch: concat requires equal ranks, got 2 and 3",
  )
  assert_eq(Concat.infer_shape([[2, 3], [2, 4]], [1.0]), [2, 7])
}

///|
test "a graph that reads a value before it exists is refused at inference" {
  // Node 0 claims to read value 5, which is neither the single graph input nor
  // any node defined so far. `add_node` refuses first -- the check that guards
  // inference is therefore a second line of defence, recorded as unreachable in
  // `docs/limits.md` -- and the sentence names the offending index.
  let g = Graph::new(1)
  let err = try {
    ignore(g.add_node(Add, [0, 5], [2, 3]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "IndexOutOfBounds: node input 5 is not yet defined")
  // The same graph with the operand spelled correctly infers, and the values
  // list is the inputs followed by one shape per node.
  let h = Graph::new(1)
  let n = h.add_node(Relu, [0], [2, 3])
  assert_eq(n, 1)
  assert_eq(h.infer_shapes([[2, 3]]), [[2, 3], [2, 3]])
}
