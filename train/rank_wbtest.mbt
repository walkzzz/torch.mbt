///|
/// Eight 1x4x4 images, two classes separated by the sign of the patch mean.
fn cnn_batch() -> (@tensor.Tensor, @tensor.Tensor) raise {
  let values : Array[Double] = []
  let labels : Array[Double] = []
  for i in 0..<8 {
    let base = if i % 2 == 0 { 0.6 } else { -0.6 }
    for j in 0..<16 {
      let wobble = (j % 3).to_double() * 0.02
      values.push(base + wobble)
    }
    labels.push(if base > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(values, [8, 1, 4, 4])
  let targets = @tensor.Tensor::from_data(labels, [8], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
fn cnn_model(seed : Int32) -> @nn.Sequential raise {
  @nn.Sequential::new([
    @nn.Conv2d::new(1, 2, 3, seed~),
    @nn.ReLU::new(),
    @nn.Flatten::new(),
    @nn.Linear::new(8, 2, seed=seed + 1),
  ])
}

///|
/// A convolutional stack is a model like any other: only the leading axis is the
/// batch, so `fit` drives `[N, C, H, W]` once the head flattens to `[N, classes]`.
test "fit drives a four-dimensional batch" {
  let (inputs, targets) = cnn_batch()
  let model = cnn_model(830)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let history = fit(
    m,
    optimizer,
    inputs,
    targets,
    epochs=30,
    batch_size=4,
    seed=1,
  )
  let first = history.loss_at(0)
  let last = history.loss_at(29)
  assert_true(last < first)
  // Thirty epochs take it from ~0.67 to ~0.12 while the classes separate cleanly;
  // the threshold leaves room for the initialisation to move without hiding a stall.
  assert_true(last < 0.2)
  match history.metric_at(29) {
    Some(accuracy) => assert_true(accuracy == 1.0)
    None => fail("every epoch records an accuracy")
  }
}

///|
/// `evaluate` measures the same rank-4 batch, and still refuses an input with no
/// leading batch axis.
test "evaluate measures a four-dimensional batch" {
  let (inputs, targets) = cnn_batch()
  let model = cnn_model(832)
  let m : &@nn.Module = model
  let report = evaluate(m, inputs, targets, batch_size=4)
  assert_eq(report.samples(), 8)
  assert_true(report.loss() > 0.0)
  let flat = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let rejected = try {
    ignore(evaluate(m, flat, targets, batch_size=4))
    false
  } catch {
    _ => true
  }
  assert_true(rejected)
}
