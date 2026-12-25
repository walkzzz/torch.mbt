///|
/// S64: the cross-entropy accumulation driver and the `on_nonfinite` policy.
///
/// `train_epoch` (per-batch) and `train_epoch_mse_accum` (accumulated, MSE) both
/// had their three policies pinned by `nonfinite_policy_sprint74_wbtest.mbt`. The
/// cross-entropy accumulator `train_epoch_accum` is the fourth driver and the
/// only one left without a test of the `SkipBatch` / `ZeroGrads` arms: the
/// default `Step` arm is all a normal epoch takes, so the other two lines sit in
/// the report as "covered by nobody" and could drift without a symptom.
///
/// The overflow is the one from the S74 tests: `1e39` saturates to `inf` in f32
/// storage, the logits are `inf`, `softmax` turns that into `NaN` and the
/// gradient is `NaN` rather than `inf` -- the policy has to catch both. The
/// decision is taken once per *logical* batch, after the last slice, so a skipped
/// batch still counts its slices and not its batch.
///
/// The four columns below are the claim:
///
/// | `on_nonfinite` | step taken | weights | `skipped()` | `batches()` |
/// |---|---|---|---|---|
/// | `Step` (default) | yes | poisoned (`NaN`) | 0 | 1 |
/// | `SkipBatch` | no | untouched | 1 | 0 |
/// | `ZeroGrads` | yes | untouched by the gradient | 0 | 1 |

///|
/// A `1 -> 2` layer with both weights exactly `1.0`, so `1e39` gives `inf` logits
/// (one class would make `cross_entropy` identically zero and nothing overflows).
fn overflow_accum_layer(seed : Int32) -> @nn.Linear raise @core.TorchError {
  let layer = @nn.Linear::new(1, 2, bias=false, seed~)
  layer.weight().data[0] = 1.0
  layer.weight().data[1] = 1.0
  layer
}

///|
test "accumulated cross-entropy drops a whole logical batch on SkipBatch" {
  let layer = overflow_accum_layer(64)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let inputs = @tensor.Tensor::from_data([1.0e39, 1.0e39], [2, 1])
  let targets = @tensor.Tensor::from_data([0, 1], [2], dtype=@core.DType::I32)
  let report = train_epoch_accum(
    layer,
    opt,
    inputs,
    targets,
    batch_size=2,
    micro_batch=1,
    on_nonfinite=NonfiniteGrad::SkipBatch,
  )
  // No step means the logical batch does not count -- but its two slices were
  // still forwarded, so the slice count says so.
  assert_eq(report.skipped(), 1)
  assert_eq(report.batches(), 0)
  assert_eq(report.slices(), 2)
  assert_eq(report.samples(), 0)
  assert_eq(report.loss(), 0.0)
  // The weights are bit-identical to where they started.
  assert_eq(layer.weight().data[0], 1.0)
  assert_eq(layer.weight().data[1], 1.0)
  // And the count survives the hand-off to the per-batch report shape.
  assert_eq(report.to_epoch_report().skipped(), 1)
}

///|
test "accumulated cross-entropy keeps the batch but zeroes the gradient on ZeroGrads" {
  let layer = overflow_accum_layer(65)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let inputs = @tensor.Tensor::from_data([1.0e39, 1.0e39], [2, 1])
  let targets = @tensor.Tensor::from_data([0, 1], [2], dtype=@core.DType::I32)
  let report = train_epoch_accum(
    layer,
    opt,
    inputs,
    targets,
    batch_size=2,
    micro_batch=1,
    on_nonfinite=NonfiniteGrad::ZeroGrads,
  )
  // The step happened and the batch counts: its loss was real, only its
  // gradient was not usable.
  assert_eq(report.skipped(), 0)
  assert_eq(report.batches(), 1)
  assert_eq(report.slices(), 2)
  assert_eq(report.samples(), 2)
  // A zero gradient leaves both weights where they were.
  assert_eq(layer.weight().data[0], 1.0)
  assert_eq(layer.weight().data[1], 1.0)
}

///|
test "accumulated cross-entropy steps into NaN by default, and counts zero skips on a clean epoch" {
  let layer = overflow_accum_layer(66)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let inputs = @tensor.Tensor::from_data([1.0e39, 1.0e39], [2, 1])
  let targets = @tensor.Tensor::from_data([0, 1], [2], dtype=@core.DType::I32)
  let report = train_epoch_accum(
    layer,
    opt,
    inputs,
    targets,
    batch_size=2,
    micro_batch=1,
  )
  assert_eq(report.skipped(), 0)
  assert_eq(report.batches(), 1)
  // `1 - 0.5 * NaN` is `NaN`: the default keeps the old behaviour and the
  // weight is gone (written as `w != w`, the repository's NaN test).
  assert_true(layer.weight().data[0] != layer.weight().data[0])
  assert_true(layer.weight().data[1] != layer.weight().data[1])
}

///|
test "a clean accumulated epoch reports zero skipped" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(64)
  let net : &@nn.Module = model
  let opt = @optim.SGD::new(net.parameters(), 0.2)
  let report = train_epoch_accum(
    net,
    opt,
    inputs,
    targets,
    batch_size=5,
    micro_batch=2,
    seed=64,
    on_nonfinite=NonfiniteGrad::SkipBatch,
  )
  assert_eq(report.skipped(), 0)
  assert_eq(report.batches(), 2)
  assert_eq(report.to_epoch_report().skipped(), 0)
}
