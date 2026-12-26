///|
/// S185: the shape-inference layer repeats the same window arithmetic that `ops/`
/// does, and it had copied the same second guard: `if oh < 1 || ow < 1` right after
/// `if k > x[2] || k > x[3]`, with the same sentence. That pair is arithmetically
/// dead (the first guard leaves `x[2] - k >= 0` and `stride >= 1`, so `oh >= 1`).
///
/// S182 deleted the copies in `ops/conv.mbt` and `ops/pool.mbt`; this is the half it
/// did not go looking for. The tests below pin the sentences that are still live, so
/// a reintroduced copy would have to contradict them.
fn s185_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.ShapeMismatch(m) => "ShapeMismatch: " + m
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.IndexOutOfBounds(m) => "IndexOutOfBounds: " + m
    _ => "other error"
  }
}

///|
test "shape inference refuses a convolution window larger than its padded input" {
  // attrs = [stride, padding]; no padding, so a 3x3 kernel over a 2x2 image is empty.
  let big = Graph::new(3)
  let y = big.add_node(Conv2d, [0, 1, 2], [1, 1, 1, 1])
  big.set_outputs([y])
  assert_true(
    s185_err(() => ignore(big.verify([[1, 1, 2, 2], [1, 1, 3, 3], [1]]))) ==
    "InvalidArgument: conv2d kernel larger than padded input",
  )
  // A kernel that fits verifies, so the refusal above is about the window and not
  // about the graph being malformed.
  let fits = Graph::new(3)
  let z = fits.add_node(Conv2d, [0, 1, 2], [1, 1, 2, 2])
  fits.set_outputs([z])
  assert_true(
    s185_err(() => ignore(fits.verify([[1, 1, 4, 4], [1, 1, 3, 3], [1]]))) ==
    "no error",
  )
}

///|
test "shape inference refuses a pooling window larger than the input" {
  let g = Graph::new(1)
  let mp = g.add_node(MaxPool2d, [0], [1, 1, 1, 1], attrs=[3.0])
  g.set_outputs([mp])
  assert_true(
    s185_err(() => ignore(g.verify([[1, 1, 2, 2]]))) ==
    "ShapeMismatch: max_pool2d window larger than input",
  )
  let g2 = Graph::new(1)
  let ap = g2.add_node(AvgPool2d, [0], [1, 1, 1, 1], attrs=[3.0])
  g2.set_outputs([ap])
  assert_true(
    s185_err(() => ignore(g2.verify([[1, 1, 2, 2]]))) ==
    "ShapeMismatch: avg_pool2d window larger than input",
  )
}

///|
/// `Graph::infer_shapes` also guards the same condition (`node N reads value M
/// before it is defined`), but `add_node` refuses those references while the node is
/// being appended, so inference never sees one. The guard stays as an index-safety
/// boundary; what is reachable is the constructor's sentence, pinned here.
test "a node that reads a value not yet defined is refused when it is appended" {
  let g = Graph::new(1)
  ignore(g.add_node(Relu, [0], [2]))
  // Value 9 does not exist: only the graph input (0) and node 1 are defined.
  assert_true(
    s185_err(() => ignore(g.add_node(Relu, [9], [2]))) ==
    "IndexOutOfBounds: node input 9 is not yet defined",
  )
  // Pointing at a defined value keeps the graph verifiable.
  let g2 = Graph::new(1)
  let a = g2.add_node(Relu, [0], [2])
  let b = g2.add_node(Relu, [0], [2])
  g2.set_outputs([a, b])
  assert_true(s185_err(() => ignore(g2.verify([[2]]))) == "no error")
}
