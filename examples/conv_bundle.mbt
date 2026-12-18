///|
/// Deploy a convolutional classifier the same way `export.mbt` deploys an MLP:
/// train with the eager API, ship the weights as a bundle, serve from the bundle
/// alone, and compare the answers bit for bit.
///
/// The MLP case was easy because both sides agree on the direction of a matrix.
/// A conv net adds two shapes that a bundle can get wrong silently:
///
/// - the kernel. `nn.Conv2d` stores `[out, in, k, k]`, which is exactly what
///   `ops.conv2d` expects, so this one needs *no* transpose -- unlike `Linear`,
///   which does. Having both in one deployment path is the point: the rule is
///   per-operator, not global.
/// - the spatial flattening. `max_pool2d` over a padded `6x6` gives `3x3`, and
///   the `Linear` layer only lines up if the pool output is flattened in the
///   same order the graph's `Reshape` declares.
///
/// Both mistakes produce a bundle that loads, runs, and returns the right shape.
/// Only comparing against the eager model catches them.
pub struct ConvExportReport {
  initial_loss : Double
  final_loss : Double
  /// Largest absolute difference between the eager conv net and the reloaded
  /// `max_pool2d` bundle, over three probes.
  max_abs_diff : Double
  /// Same, for the `avg_pool2d` bundle. Pooling is the one place where the two
  /// pools could be swapped without changing any shape.
  avg_max_abs_diff : Double
  weights : Int32
  bundle_length : Int32
}

///|
/// Shapes for `conv_max_graph` / `conv_avg_graph`: `x`, `conv.w`, `conv.b`, `fc.w`,
/// `fc.b`. The image is `1x1x6x6`, one channel, so the batch axis is fixed at 1
/// and nothing here is a broadcast.
pub fn conv_graph_input_shapes() -> Array[Array[Int32]] {
  [[1, 1, 6, 6], [2, 1, 3, 3], [2], [18, 3], [3]]
}

///|
/// `conv2d(k=3, s=1, p=1) -> relu -> max_pool2d(2) -> reshape -> linear`.
pub fn conv_max_graph() -> @ir.Graph raise @core.TorchError {
  let g = @ir.Graph::new(5)
  // attrs: stride, padding. Both are explicit so the bundle does not depend on
  // whatever default the executor happens to carry.
  let conv = g.add_node(@ir.Conv2d, [0, 1, 2], [1, 2, 6, 6], attrs=[1.0, 1.0])
  let act = g.add_node(@ir.Relu, [conv], [1, 2, 6, 6])
  // attrs: kernel, stride (0 means "kernel").
  let pool = g.add_node(@ir.MaxPool2d, [act], [1, 2, 3, 3], attrs=[2.0, 0.0])
  let flat = g.add_node(@ir.Reshape, [pool], [1, 18], attrs=[1.0, 18.0])
  let fc = g.add_node(@ir.Linear, [flat, 3, 4], [1, 3])
  ignore(g.set_outputs([fc]))
  g
}

///|
/// The same graph with `avg_pool2d` in place of `max_pool2d`. Same shapes, same
/// weights, different arithmetic -- which is what makes it a useful second probe.
pub fn conv_avg_graph() -> @ir.Graph raise @core.TorchError {
  let g = @ir.Graph::new(5)
  let conv = g.add_node(@ir.Conv2d, [0, 1, 2], [1, 2, 6, 6], attrs=[1.0, 1.0])
  let act = g.add_node(@ir.Relu, [conv], [1, 2, 6, 6])
  let pool = g.add_node(@ir.AvgPool2d, [act], [1, 2, 3, 3], attrs=[2.0, 0.0])
  let flat = g.add_node(@ir.Reshape, [pool], [1, 18], attrs=[1.0, 18.0])
  let fc = g.add_node(@ir.Linear, [flat, 3, 4], [1, 3])
  ignore(g.set_outputs([fc]))
  g
}

///|
fn worst_gap(a : @tensor.Tensor, b : @tensor.Tensor) -> Double {
  let mut worst = 0.0
  for i, v in a.data {
    let diff = if v > b.data[i] { v - b.data[i] } else { b.data[i] - v }
    if diff > worst {
      worst = diff
    }
  }
  worst
}

///|
fn eager_conv_logits(
  conv : @nn.Conv2d,
  fc : @nn.Linear,
  x : @tensor.Tensor,
  avg : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  let act = @ops.relu(conv.apply(x))
  let pooled = if avg {
    @ops.avg_pool2d(act, 2)
  } else {
    @ops.max_pool2d(act, 2)
  }
  fc.apply(pooled.flatten_from(1))
}

///|
pub fn train_conv_and_export(
  steps~ : Int32 = 40,
  lr~ : Double = 0.03,
  seed~ : Int32 = 61,
) -> ConvExportReport raise @core.TorchError {
  let conv = @nn.Conv2d::new(1, 2, 3, padding=1, seed~)
  let fc = @nn.Linear::new(18, 3, seed=seed + 1)
  let x = @tensor.randn([1, 1, 6, 6], seed=seed + 2)
  let y = @tensor.randn([1, 3], seed=seed + 3)
  // Biases are materialised once and reused for both training and export, so the
  // document cannot drift from the module that trained.
  let conv_b = match conv.bias_tensor() {
    Some(b) => b
    None => @tensor.zeros([2])
  }
  let fc_b = match fc.bias_tensor() {
    Some(b) => b
    None => @tensor.zeros([3])
  }
  let params : Array[@tensor.Tensor] = [
    conv.weight(),
    fc.weight(),
    conv_b,
    fc_b,
  ]
  let opt = @optim.Adam::new(params, lr~)
  let mut initial = 0.0
  let mut last = 0.0
  for step in 0..<steps {
    let loss = @ops.mse_loss(eager_conv_logits(conv, fc, x, false), y)
    if step == 0 {
      initial = loss.data[0]
    }
    last = loss.data[0]
    opt.zero_grad()
    loss.backward()
    opt.step()
  }
  // Only `Linear` is transposed here. The kernel and the bias cross the boundary
  // as they are.
  let fc_w = fc.weight().transpose(0, 1)
  let weights : Array[@tensor.Tensor] = [conv.weight(), conv_b, fc_w, fc_b]
  let shapes = conv_graph_input_shapes()
  let max_bundle = @ir.Model::new(
    conv_max_graph(),
    input_shapes=shapes,
    weight_slots=[1, 2, 3, 4],
    weights~,
  )
  let max_text = max_bundle.to_json_string()
  let avg_bundle = @ir.Model::new(
    conv_avg_graph(),
    input_shapes=shapes,
    weight_slots=[1, 2, 3, 4],
    weights~,
  )
  let avg_text = avg_bundle.to_json_string()
  // Serve: from here on only the documents are used.
  let served_max = @ir.model_from_json_string(max_text)
  let served_avg = @ir.model_from_json_string(avg_text)
  let mut worst = 0.0
  let mut worst_avg = 0.0
  for probe in 0..<3 {
    let px = @tensor.randn([1, 1, 6, 6], seed=seed + 10 + probe)
    let eager_max = eager_conv_logits(conv, fc, px, false)
    let eager_avg = eager_conv_logits(conv, fc, px, true)
    let gap = worst_gap(eager_max, served_max.forward([px])[0])
    let gap_avg = worst_gap(eager_avg, served_avg.forward([px])[0])
    if gap > worst {
      worst = gap
    }
    if gap_avg > worst_avg {
      worst_avg = gap_avg
    }
  }
  {
    initial_loss: initial,
    final_loss: last,
    max_abs_diff: worst,
    avg_max_abs_diff: worst_avg,
    weights: served_max.weight_count(),
    bundle_length: max_text.length() + avg_text.length(),
  }
}
