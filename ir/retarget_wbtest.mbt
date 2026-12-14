///|
fn retarget_close(a : @tensor.Tensor, b : @tensor.Tensor, tol : Double) -> Bool {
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
/// `x [batch, 2] -> linear(x, w, b) -> neg`; weights are graph inputs 1 and 2.
fn retarget_graph(batch : Int32) -> Graph raise @core.TorchError {
  let g = Graph::new(3)
  let linear = g.add_node(Linear, [0, 1, 2], [batch, 3])
  let neg = g.add_node(Neg, [linear], [batch, 3])
  ignore(g.set_outputs([neg]))
  g
}

///|
test "retarget rebuilds declared shapes for a new batch" {
  let g = retarget_graph(1)
  let wide = g.retarget([[4, 2], [2, 3], [3]])
  // The declared shapes now match a four-row batch and verify accepts them.
  ignore(wide.verify([[4, 2], [2, 3], [3]]))
  assert_true(wide.nodes()[0].shape[0] == 4)
  // The original graph is unchanged.
  assert_true(g.nodes()[0].shape[0] == 1)
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [
    4, 2,
  ])
  let w = @tensor.Tensor::from_data([1.0, 0.0, -1.0, 0.5, 2.0, 0.0], [2, 3])
  let b = @tensor.Tensor::from_data([0.0, 1.0, -1.0], [3])
  let out = execute(wide, [x, w, b])[0]
  let expected = @ops.neg(@ops.linear(x, w, Some(b)))
  assert_true(out.shape[0] == 4 && out.shape[1] == 3)
  assert_true(retarget_close(out, expected, 1.0e-6))
}

///|
test "retarget rejects inputs that no longer fit the operators" {
  let g = retarget_graph(2)
  // Linear wants [batch, in] against a [in, out] weight: 5 features cannot feed
  // a two-row weight.
  let caught = try {
    ignore(g.retarget([[2, 5], [2, 3], [3]]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(caught)
  // A wrong number of input shapes is an argument error, not a shape error.
  let arity = try {
    ignore(g.retarget([[2, 2]]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(arity)
}

///|
test "retarget keeps baked reshape targets and rejects numel changes" {
  let g = Graph::new(1)
  // [batch, 2, 2] flattened to 4 elements: only a batch of 1 fits.
  let flat = g.add_node(Reshape, [0], [4], attrs=[4.0])
  ignore(g.set_outputs([flat]))
  let same = g.retarget([[1, 2, 2]])
  assert_true(same.nodes()[0].shape[0] == 4)
  // A batch of 2 would need 8 elements, which the baked target cannot express.
  let caught = try {
    ignore(g.retarget([[2, 2, 2]]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(caught)
}

///|
test "retargeted graph executes on a plan like the original" {
  let g = retarget_graph(1)
  let wide = g.retarget([[3, 2], [2, 3], [3]])
  let wasm : &Backend = WasmBackend::new()
  let cpu : &Backend = CpuRefBackend::new()
  let p = plan(wide, [wasm, cpu])
  assert_true(p.segments().length() == 2)
  let x = @tensor.Tensor::from_data([1.0, -1.0, 0.5, 2.0, -2.0, 3.0], [3, 2])
  let w = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [2, 3])
  let b = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [3])
  let eager = @ops.neg(@ops.linear(x, w, Some(b)))
  let run = execute_with_plan(wide, [x, w, b], p)
  assert_true(retarget_close(run.outputs()[0], eager, 1.0e-6))
  assert_true(run.transfers() == p.boundary_copies())
}
