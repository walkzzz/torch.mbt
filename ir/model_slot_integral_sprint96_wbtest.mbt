///|
/// A two-slot bundle whose two inputs have the *same* shape. A fractional slot
/// that truncates therefore lands on a legal input and loads without any shape
/// complaint -- that is what makes the truncation silent rather than merely
/// mislabelled.
fn equal_shape_bundle_text() -> String raise @core.TorchError {
  let g = Graph::new(2)
  let o = g.add_node(Add, [0, 1], [2, 2])
  g.set_outputs([o])
  let w = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0], [2, 2])
  let shapes : Array[Array[Int32]] = [[2, 2], [2, 2]]
  Model::new(g, input_shapes=shapes, weight_slots=[0], weights=[w]).to_json_string()
}

///|
/// S96: the bundle reader took a weight entry's `slot` with a bare
/// `Double::to_int()`, which truncates. `"slot":0.5` and `"slot":-0.5` both
/// arrived as slot 0, so a document that named a slot this bundle does not have
/// restored successfully and ran with the weight bound to an input the file
/// never mentioned -- exactly the "a weight in the wrong slot would otherwise
/// load silently and produce plausible garbage" that `Model::new` exists to
/// prevent. `ir/serialize.mbt` has judged integers by `n != n.floor()` since the
/// graph document grew integer fields; the bundle reader had no such gate, so
/// the same rule stopped at one of the two readers.
test "a fractional weight slot is refused instead of silently truncated" {
  let text = equal_shape_bundle_text()
  assert_true(text.contains("\"slot\":0"))
  let half = text.replace(old="\"slot\":0", new="\"slot\":0.5")
  assert_true(half.contains("\"slot\":0.5"))
  assert_eq(
    io_text(() => ignore(model_from_json_string(half))),
    "model weight entry slot 0.5 is not an integer",
  )
  // A negative fraction is the sharper case: `Model::new` refuses a negative
  // slot outright, but truncation turned -0.5 into 0 before that check ran.
  let negative = text.replace(old="\"slot\":0", new="\"slot\":-0.5")
  assert_true(negative.contains("\"slot\":-0.5"))
  assert_eq(
    io_text(() => ignore(model_from_json_string(negative))),
    "model weight entry slot -0.5 is not an integer",
  )
}
