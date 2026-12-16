///|
/// Train with the eager API, then ship the result as a bundle and serve it back.
///
/// Every other example stops at "the loss went down". A deployment has one more
/// step that nothing in the earlier tests covered: the trained weights have to
/// leave the module that owns them, survive a round trip through a document, and
/// still predict the same numbers. That is what this does, and it is the
/// smallest test that would catch a weight landing in the wrong slot -- the loss
/// curve would look fine, only the served predictions would differ.
///
/// The parameter layout differs between the two paths on purpose. `nn.Linear`
/// stores `[out, in]` while the IR `Linear` node follows `ops.linear`
/// (`matmul(x, w)`), so the export transposes. That mismatch is exactly the kind
/// of thing a bundle has to get right once, at the boundary.
pub struct ExportReport {
  initial_loss : Double
  final_loss : Double
  /// Largest absolute difference between the module's predictions and the
  /// reloaded bundle's predictions on the same input.
  max_abs_diff : Double
  bundle_length : Int32
  weights : Int32
}

///|
pub fn train_and_export(
  steps~ : Int32 = 60,
  lr~ : Double = 0.05,
  seed~ : Int32 = 7,
) -> ExportReport raise @core.TorchError {
  let batch = 4
  let in_features = 4
  let hidden = 8
  let out_features = 2
  let x = @tensor.randn([batch, in_features], seed~)
  let y = @tensor.randn([batch, out_features], seed=seed + 1)
  let first = @nn.Linear::new(in_features, hidden, seed=seed + 2)
  let second = @nn.Linear::new(hidden, out_features, seed=seed + 3)
  let model = @nn.Sequential::new([
    (first : &@nn.Module),
    (@nn.ReLU::new() : &@nn.Module),
    (second : &@nn.Module),
  ])
  let opt = @optim.Adam::new(model.params(), lr~)
  let mut initial = 0.0
  let mut last = 0.0
  for step in 0..<steps {
    let loss = @ops.mse_loss(model.apply(x), y)
    if step == 0 {
      initial = loss.data[0]
    }
    last = loss.data[0]
    opt.zero_grad()
    loss.backward()
    opt.step()
  }
  // Export: the graph wants [in, out] weights, the module stores [out, in].
  let graph = mlp_graph(batch, in_features, hidden, out_features)
  let shapes = mlp_graph_input_shapes(batch, in_features, hidden, out_features)
  let w1 = first.weight().transpose(0, 1)
  let b1 = match first.bias_tensor() {
    Some(t) => t
    None => @tensor.zeros([hidden])
  }
  let w2 = second.weight().transpose(0, 1)
  let b2 = match second.bias_tensor() {
    Some(t) => t
    None => @tensor.zeros([out_features])
  }
  let bundle = @ir.Model::new(
    graph,
    input_shapes=shapes,
    weight_slots=[1, 2, 3, 4],
    weights=[w1, b1, w2, b2],
  )
  let text = bundle.to_json_string()
  // Serve: nothing below this line touches the module or its parameters.
  let served = @ir.model_from_json_string(text)
  let eager = model.apply(x)
  let reloaded = served.forward([x])[0]
  let mut worst = 0.0
  for i, v in eager.data {
    let diff = if v > reloaded.data[i] {
      v - reloaded.data[i]
    } else {
      reloaded.data[i] - v
    }
    if diff > worst {
      worst = diff
    }
  }
  {
    initial_loss: initial,
    final_loss: last,
    max_abs_diff: worst,
    bundle_length: text.length(),
    weights: served.weight_count(),
  }
}
