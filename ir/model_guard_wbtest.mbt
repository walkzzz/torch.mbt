///|
/// `Model::new` is the gate between a bundle on disk and a graph that runs. Its
/// whole argument for being strict (see the docstring in `model.mbt`) is that a
/// weight in the wrong slot "would otherwise load silently and produce plausible
/// garbage" -- so each refusal has to name the slot and the shapes involved, or
/// the reader cannot tell which of the two files is wrong.
fn invalid_msg(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
}

///|
fn shape_from(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
/// A two-input graph computing `add`, so slot 0 and slot 1 both exist.
fn add_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(2)
  let o = g.add_node(Add, [0, 1], [2, 2])
  g.set_outputs([o])
  g
}

///|
test "a bundle must supply one weight per slot and one shape per input" {
  let g = add_graph()
  let w = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0], [2, 2])
  let shapes : Array[Array[Int32]] = [[2, 2], [2, 2]]
  assert_eq(
    invalid_msg(() => {
      ignore(
        Model::new(g, input_shapes=shapes, weight_slots=[0], weights=[w, w]),
      )
    }),
    "model takes 1 weight slots but 2 weights",
  )
  let one_shape : Array[Array[Int32]] = [[2, 2]]
  assert_eq(
    invalid_msg(() => {
      ignore(
        Model::new(g, input_shapes=one_shape, weight_slots=[0], weights=[w]),
      )
    }),
    "model graph has 2 inputs, got 1 shapes",
  )
}

///|
test "a slot outside the graph is named, including a negative one" {
  let g = add_graph()
  let w = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0], [2, 2])
  let shapes : Array[Array[Int32]] = [[2, 2], [2, 2]]
  assert_eq(
    invalid_msg(() => {
      ignore(Model::new(g, input_shapes=shapes, weight_slots=[5], weights=[w]))
    }),
    "weight slot 5 is not a graph input",
  )
  // A negative slot is refused rather than wrapping to the last input.
  assert_eq(
    invalid_msg(() => {
      ignore(Model::new(g, input_shapes=shapes, weight_slots=[-1], weights=[w]))
    }),
    "weight slot -1 is not a graph input",
  )
}

///|
test "rank and dimension mismatches are reported separately" {
  let g = add_graph()
  let shapes : Array[Array[Int32]] = [[2, 2], [2, 2]]
  let flat = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0], [4])
  assert_eq(
    shape_from(() => {
      ignore(
        Model::new(g, input_shapes=shapes, weight_slots=[1], weights=[flat]),
      )
    }),
    "weight for slot 1 has rank 1, input shape is [2, 2]",
  )
  let wide = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [3, 2])
  assert_eq(
    shape_from(() => {
      ignore(
        Model::new(g, input_shapes=shapes, weight_slots=[1], weights=[wide]),
      )
    }),
    "weight for slot 1 has shape [3, 2], input shape is [2, 2]",
  )
}

///|
test "the accessors hand back the graph and the weights that were passed" {
  let g = add_graph()
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let shapes : Array[Array[Int32]] = [[2, 2], [2, 2]]
  let model = Model::new(g, input_shapes=shapes, weight_slots=[1], weights=[w])
  // The graph is the same object the caller built, not a copy: a re-run sees the
  // nodes added after construction.
  assert_eq(model.graph().size(), g.size())
  assert_eq(model.weight_count(), 1)
  assert_eq(model.weights()[0].data, [1.0, 2.0, 3.0, 4.0])
  assert_eq(model.data_input_count(), 1)
}

///|
test "forward fills the data slots in ascending order and skips the weight slot" {
  let g = add_graph()
  // Slot 0 is data, slot 1 is the weight: the addition is x + w, so the result
  // must equal x + w elementwise, not w + w.
  let w = @tensor.Tensor::from_data([10.0, 20.0, 30.0, 40.0], [2, 2])
  let shapes : Array[Array[Int32]] = [[2, 2], [2, 2]]
  let model = Model::new(g, input_shapes=shapes, weight_slots=[1], weights=[w])
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let out = model.forward([x])[0]
  assert_eq(out.data, [11.0, 22.0, 33.0, 44.0])
}
