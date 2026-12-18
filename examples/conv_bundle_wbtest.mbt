///|
/// Train → export → serve, for a conv net.
///
/// The MLP already proved that a `Linear` weight survives the handoff when it is
/// transposed at the boundary. These tests cover the two shapes the MLP did not
/// have: a 4-D kernel that must *not* be transposed, and pooling whose output
/// order has to match the graph's flattening.

///|
test "a trained conv net serves the same logits as its bundle" {
  let report = train_conv_and_export(steps=40)
  inspect(report.final_loss < report.initial_loss, content="true")
  // Bit for bit: the bundle carries the same f32 values, and the executor runs
  // the same kernels on them.
  inspect(report.max_abs_diff, content="0")
  inspect(report.weights, content="4")
  inspect(report.bundle_length > 0, content="true")
}

///|
test "max and avg pooling are not interchangeable in the bundle" {
  // Same weights, same shapes, different pool. If the bundle lost the op kind --
  // or the export picked one pool and used it for both documents -- the average
  // path would agree with the eager model exactly as well as the max path, which
  // it does here only because each document declares its own op.
  let report = train_conv_and_export(steps=40)
  inspect(report.avg_max_abs_diff, content="0")
  // And the two pools really do disagree on this data, so agreeing with both is
  // a meaningful statement rather than a tautology.
  let conv = @nn.Conv2d::new(1, 2, 3, padding=1, seed=61)
  let fc = @nn.Linear::new(18, 3, seed=62)
  let x = @tensor.randn([1, 1, 6, 6], seed=71)
  let act = @ops.relu(conv.apply(x))
  let a = fc.apply(@ops.max_pool2d(act, 2).flatten_from(1))
  let b = fc.apply(@ops.avg_pool2d(act, 2).flatten_from(1))
  let mut worst = 0.0
  for i, v in a.data {
    let diff = (v - b.data[i]).abs()
    if diff > worst {
      worst = diff
    }
  }
  inspect(worst > 0.0, content="true")
}

///|
test "serving does not depend on the training run that produced the bundle" {
  let short = train_conv_and_export(steps=4)
  let long = train_conv_and_export(steps=30)
  inspect(short.max_abs_diff, content="0")
  inspect(long.max_abs_diff, content="0")
  inspect(short.final_loss != long.final_loss, content="true")
}
