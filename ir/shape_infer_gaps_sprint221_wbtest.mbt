///|
/// S221: three guards in `ir/shape_infer.mbt` survived a mutation sweep because
/// every existing case made them invisible, not because they were equivalent.
///
/// - `if k == d { push 2 }` (stack) was only ever exercised at `[2, 2] + [2, 2]`,
///   a square shape: swapping the branch still produces `[2, 2, 2]`.
/// - `if k != d && index[k] > data[k]` (gather) was only widened along the
///   gathered axis, so the `k != d` filter never mattered.
/// - `total = total * d` (conv2d) was only given sizes whose product stays under
///   the cap, so the running product could be turned into a division unnoticed.
///
/// Each case below picks an input where the wrong answer differs from the right
/// one in something the caller can see: a dimension, an exception, a sentence.
fn s221_err(f : () -> Unit raise @core.TorchError) -> String {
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
fn s221_stack_shape(dim : Double) -> String raise @core.TorchError {
  let g = Graph::new(2)
  let s = g.add_node(Stack, [0, 1], [2, 3, 2], attrs=[dim])
  g.set_outputs([s])
  let shapes = g.infer_shapes([[2, 3], [2, 3]])
  @core.shape_to_str(shapes[2])
}

///|
/// The new axis lands at `dim`; the operand dimensions keep their own order and
/// values. A square operand would let "insert the 2 somewhere" pass, so the
/// operand here is `[2, 3]` and the three insert positions give two distinct
/// answers (`[2, 2, 3]` at 0, `[2, 3, 2]` at 2).
test "stack inserts the new axis at dim and keeps the operand dims in order" {
  assert_eq(s221_stack_shape(0.0), "[2, 2, 3]")
  assert_eq(s221_stack_shape(1.0), "[2, 2, 3]")
  assert_eq(s221_stack_shape(2.0), "[2, 3, 2]")
}

///|
/// `gather` takes the index tensor's shape, so the index may be wider than the
/// data **along the gathered axis only**. On every other axis a wider index
/// would claim rows the data does not have, and the rule says so by name.
test "gather refuses a wider index on every axis but the gathered one" {
  let wider_d = Graph::new(2)
  let ok = wider_d.add_node(Gather, [0, 1], [2, 5], attrs=[1.0])
  wider_d.set_outputs([ok])
  assert_eq(
    s221_err(() => ignore(wider_d.infer_shapes([[2, 3], [2, 5]]))),
    "no error",
  )
  let wider_other = Graph::new(2)
  let bad = wider_other.add_node(Gather, [0, 1], [3, 2], attrs=[1.0])
  wider_other.set_outputs([bad])
  assert_eq(
    s221_err(() => ignore(wider_other.infer_shapes([[2, 3], [3, 2]]))),
    "ShapeMismatch: gather index axis 0 is 3, wider than the data's 2",
  )
}

///|
/// The axis guard is `d < 0 || d >= rank`, so `d == rank` is the interesting
/// value: `>` instead of `>=` would let it through and the next line would index
/// `shape[rank]` -- an out-of-bounds read instead of a sentence naming the axis.
/// A far-out axis (`7` on rank 2) is refused either way, which is why this case
/// has to sit exactly on the boundary.
test "an axis equal to the rank is refused by name, not by an index fault" {
  let g = Graph::new(1)
  let t = g.add_node(Transpose, [0], [2, 2], attrs=[0.0, 2.0])
  g.set_outputs([t])
  assert_eq(
    s221_err(() => ignore(g.infer_shapes([[2, 2]]))),
    "InvalidArgument: dimension 2 out of range for rank 2",
  )
  // The other end of the same guard: `-rank` normalises to 0 and stays legal.
  let ok = Graph::new(1)
  let u = ok.add_node(Transpose, [0], [2, 2], attrs=[-2.0, 1.0])
  ok.set_outputs([u])
  assert_eq(s221_err(() => ignore(ok.infer_shapes([[2, 2]]))), "no error")
}

///|
/// The conv2d cap is about the number of output elements, not about any single
/// dimension: `2 * 2 * 32768 * 32768 = 2^32` exceeds the 2147483647 cap while
/// every factor is orders of magnitude below it. A running product is the only
/// thing that can notice, so this is the case that pins it.
test "conv2d refuses an output size that only the running product can see" {
  // attrs = [stride, padding]; conv2d takes input, weight and bias.
  let g = Graph::new(3)
  let c = g.add_node(Conv2d, [0, 1, 2], [1, 1, 1, 1], attrs=[1.0, 0.0])
  g.set_outputs([c])
  assert_eq(
    s221_err(() => {
      ignore(g.infer_shapes([[2, 1, 32768, 32768], [2, 1, 1, 1], [2]]))
    }),
    "InvalidArgument: conv2d output needs 4294967296 elements, above the 2147483647 limit",
  )
  // A product that fits still infers, so the refusal above is about the cap and
  // not about the graph being malformed.
  let fits = Graph::new(3)
  let k = fits.add_node(Conv2d, [0, 1, 2], [1, 1, 2, 2], attrs=[1.0, 0.0])
  fits.set_outputs([k])
  assert_eq(
    s221_err(() => ignore(fits.infer_shapes([[1, 1, 4, 4], [1, 1, 3, 3], [1]]))),
    "no error",
  )
}
