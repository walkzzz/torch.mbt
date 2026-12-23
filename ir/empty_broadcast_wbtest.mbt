///|
/// `ir/shape_infer.mbt` carries its own copy of the broadcast rule, because the
/// IR has to infer shapes without allocating tensors. Two copies of one rule
/// drift: the zero-dimension fix landed in `@core.broadcast_shape` first, so
/// this file pins the two together over a table that includes the empty cases.
///
/// It also runs the graph, so a node whose inferred shape disagrees with what
/// `execute` produces fails here instead of at a call site.
fn shape_str(shape : Array[Int32]) -> String {
  @core.shape_to_str(shape)
}

///|
test "ir broadcast agrees with core broadcast on zero dimensions" {
  let pairs : Array[(Array[Int32], Array[Int32])] = [
    ([2, 0], [1]),
    ([1], [2, 0]),
    ([0, 3], [3]),
    ([2, 0], [2, 1]),
    ([0, 0], [1, 1]),
    ([2, 3], [3]),
    ([2, 1], [1, 3]),
  ]
  for pair in pairs {
    let via_core = @core.broadcast_shape(pair.0, pair.1)
    let via_ir = Add.infer_shape([pair.0, pair.1], [])
    assert_eq(
      "\{shape_str(pair.0)} + \{shape_str(pair.1)} =\{shape_str(via_ir)}",
      "\{shape_str(pair.0)} + \{shape_str(pair.1)} =\{shape_str(via_core)}",
    )
  }
}

///|
test "an Add node over an empty operand executes to an empty tensor" {
  let out = run_multi(Add, [@tensor.zeros([0, 3]), @tensor.ones([3])], [0, 3])
  assert_eq(out.numel(), 0)
}

///|
test "a LayerNorm node over an empty batch executes to an empty tensor" {
  // `LayerNorm` takes input, gamma and beta; `run_multi` builds the node and
  // checks the declared shape against both inference and execution.
  let out = run_multi(
    LayerNorm,
    [@tensor.zeros([0, 3]), @tensor.ones([3]), @tensor.zeros([3])],
    [0, 3],
  )
  assert_eq(out.numel(), 0)
}
