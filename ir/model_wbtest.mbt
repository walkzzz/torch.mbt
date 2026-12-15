///|
/// Model bundle tests.
///
/// The point of a bundle is that a reader who never built the model can run it,
/// so the tests reconstruct from the document alone, forward the same input, and
/// compare bit for bit. The rejection cases guard the split between weights and
/// data inputs: a bundle that binds the wrong slot, or a weight whose shape no
/// longer fits, has to fail loudly.

///|
fn bundle_model() -> Model raise @core.TorchError {
  // y = relu(x @ w1) @ w2, weights in slots 1 and 2.
  let shapes : Array[Array[Int32]] = [[2, 4], [4, 3], [3, 1]]
  let g = Graph::new(3)
  let h = g.add_node(MatMul, [0, 1], [2, 3])
  let r = g.add_node(Relu, [h], [2, 3])
  let o = g.add_node(MatMul, [r, 2], [2, 1])
  g.set_outputs([o])
  let w1 = @tensor.Tensor::from_data(
    [0.1, -0.2, 0.3, 0.4, 0.5, -0.6, -0.7, 0.8, 0.9, -1.0, 0.2, 0.3],
    [4, 3],
  )
  let w2 = @tensor.Tensor::from_data([0.5, -0.25, 0.75], [3, 1])
  Model::new(g, input_shapes=shapes, weight_slots=[1, 2], weights=[w1, w2])
}

///|
fn sample_batch() -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data([1.0, -2.0, 0.5, 3.0, -0.25, 0.75, 1.5, -1.0], [
    2, 4,
  ])
}

///|
test "bundle round trip runs without the builder" {
  let model = bundle_model()
  inspect(model.data_input_count(), content="1")
  inspect(model.weight_count(), content="2")
  let text = model.to_json_string()
  let loaded = model_from_json_string(text)
  inspect(loaded.data_input_count(), content="1")
  inspect(loaded.weight_count(), content="2")
  let a = model.forward([sample_batch()])
  let b = loaded.forward([sample_batch()])
  inspect(values_equal(a[0], b[0]), content="true")
}

///|
test "bundle document is tagged and embeds the graph" {
  let text = bundle_model().to_json_string()
  inspect(text.contains("mtorch-model/1"), content="true")
  inspect(text.contains("mtorch-graph/1"), content="true")
  inspect(text.contains("\"slot\""), content="true")
}

///|
test "weights are bound by slot, not by position" {
  let shapes : Array[Array[Int32]] = [[2, 3], [3, 4]]
  let g = Graph::new(2)
  let o = g.add_node(MatMul, [0, 1], [2, 4])
  g.set_outputs([o])
  // Slot 0 is the weight here, slot 1 is the data input: a bundle that assumed
  // "data first" would multiply the wrong operands.
  let w = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [2, 3])
  let model = Model::new(g, input_shapes=shapes, weight_slots=[0], weights=[w])
  inspect(model.data_input_count(), content="1")
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    [3, 4],
  )
  let out = model.forward([x])[0]
  // The weight selects rows 0 and 1 of the batch, so the first cell is x[0,0].
  inspect(out.shape.length(), content="2")
  inspect(out.data[0], content="1")
  inspect(out.data[4], content="5")
}

///|
test "a weight that no longer fits is refused at load" {
  // Shrink the declared graph input for slot 1: the stored weight is [4, 3].
  let text = bundle_model().to_json_string()
  let tampered = text.replace(
    old="\"inputs\":[[2,4],[4,3],[3,1]]",
    new="\"inputs\":[[2,4],[5,3],[3,1]]",
  )
  inspect(tampered.contains("[5,3]"), content="true")
  let mut caught = false
  ignore(model_from_json_string(tampered)) catch {
    _ => caught = true
  }
  inspect(caught, content="true")
}

///|
test "duplicate slots and bad tags are refused" {
  let shapes : Array[Array[Int32]] = [[2, 2], [2, 2]]
  let g = Graph::new(2)
  let o = g.add_node(Add, [0, 1], [2, 2])
  g.set_outputs([o])
  let w = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0], [2, 2])
  let mut duplicate = false
  ignore(
    Model::new(g, input_shapes=shapes, weight_slots=[1, 1], weights=[w, w]),
  ) catch {
    _ => duplicate = true
  }
  inspect(duplicate, content="true")
  let w2 = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0], [2, 2])
  let good = Model::new(g, input_shapes=shapes, weight_slots=[1], weights=[w2])
  let text = good.to_json_string()
  let old = text.replace(old="mtorch-model/1", new="mtorch-model/0")
  let mut caught_tag = false
  ignore(model_from_json_string(old)) catch {
    _ => caught_tag = true
  }
  inspect(caught_tag, content="true")
}

///|
test "forward rejects the wrong number of data inputs" {
  let model = bundle_model()
  let mut caught = false
  ignore(model.forward([])) catch {
    _ => caught = true
  }
  inspect(caught, content="true")
}
