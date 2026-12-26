///|
test "shape inference matches a declared MLP graph" {
  // inputs: x [32, 784], w1 [784, 128], b1 [128], w2 [128, 10], b2 [10]
  let g = Graph::new(5)
  let h = g.add_node(Linear, [0, 1, 2], [32, 128])
  let a = g.add_node(Relu, [h], [32, 128])
  let o = g.add_node(Linear, [a, 3, 4], [32, 10])
  g.set_outputs([o])
  let shapes = [[32, 784], [784, 128], [128], [128, 10], [10]]
  let inferred = g.verify(shapes)
  assert_true(shapes_equal(inferred[o], [32, 10]))
  assert_true(shapes_equal(inferred[h], [32, 128]))
}

///|
test "verify rejects a wrong declared shape" {
  let g = Graph::new(1)
  // Declares [32, 10] where a [16, 10] result is implied.
  let h = g.add_node(Relu, [0], [32, 10])
  g.set_outputs([h])
  let caught = try {
    let _ = g.verify([[16, 10]])
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(caught)
}

///|
test "conv and pool shapes follow the floor rule" {
  let g = Graph::new(3)
  // 3x32x32 input, 8 filters 3x3, pad 1, stride 1 -> 8x32x32
  let c = g.add_node(Conv2d, [0, 1, 2], [1, 8, 32, 32], attrs=[1.0, 1.0])
  // 2x2 pool with stride 2 -> 8x16x16
  let p = g.add_node(MaxPool2d, [c], [1, 8, 16, 16], attrs=[2.0, 2.0])
  g.set_outputs([p])
  let inferred = g.verify([[1, 3, 32, 32], [8, 3, 3, 3], [8]])
  assert_true(shapes_equal(inferred[c], [1, 8, 32, 32]))
  assert_true(shapes_equal(inferred[p], [1, 8, 16, 16]))
  // A kernel larger than the padded input must be reported, not wrapped.
  // S207：这条拒绝改成与 `ops/conv.mbt` 同一句（`InvalidArgument`），推断侧此前报
  // `ShapeMismatch: conv2d window larger than padded input`——两边类型与文案都不同。
  let bad = Graph::new(3)
  ignore(bad.add_node(Conv2d, [0, 1, 2], [1, 8, 1, 1], attrs=[1.0, 0.0]))
  let caught = try {
    let _ = bad.infer_shapes([[1, 3, 2, 2], [8, 3, 3, 3], [8]])
    false
  } catch {
    @core.InvalidArgument(_) => true
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(caught)
}

///|
test "broadcast, reduction and layout shapes" {
  // [32, 10] + [10] -> [32, 10]
  let g = Graph::new(2)
  let s = g.add_node(Add, [0, 1], [32, 10])
  // mean over dim 1 -> [32]
  let m = g.add_node(DimMean, [s], [32], attrs=[1.0, 0.0])
  // sum -> scalar
  let t = g.add_node(Sum, [m], [])
  g.set_outputs([t])
  let inferred = g.verify([[32, 10], [10]])
  assert_true(shapes_equal(inferred[s], [32, 10]))
  assert_true(shapes_equal(inferred[m], [32]))
  assert_true(inferred[t].length() == 0)
  // Incompatible trailing dimensions must raise.
  let bad = Graph::new(2)
  ignore(bad.add_node(Add, [0, 1], [32, 10]))
  let caught = try {
    let _ = bad.infer_shapes([[32, 10], [9]])
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(caught)
}

///|
test "reshape, transpose and softmax keep the declared ranks" {
  let g = Graph::new(1)
  let r = g.add_node(Reshape, [0], [4, 6], attrs=[4.0, 6.0])
  let tr = g.add_node(Transpose, [r], [6, 4], attrs=[0.0, 1.0])
  let sm = g.add_node(Softmax, [tr], [6, 4], attrs=[1.0])
  g.set_outputs([sm])
  let inferred = g.verify([[24]])
  assert_true(shapes_equal(inferred[r], [4, 6]))
  assert_true(shapes_equal(inferred[tr], [6, 4]))
  assert_true(shapes_equal(inferred[sm], [6, 4]))
  // Softmax over an out-of-range dimension is rejected by `dim_of`.
  let bad = Graph::new(1)
  ignore(bad.add_node(DimMean, [0], [4], attrs=[5.0, 0.0]))
  let caught = try {
    let _ = bad.infer_shapes([[4, 6]])
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(caught)
}
