///|
/// S66: the last two cells of the `on_nonfinite` table -- the per-batch
/// cross-entropy driver `train_epoch`.
///
/// The policy is decided in four drivers (per-batch cross-entropy `train_epoch`,
/// per-batch MSE `train_epoch_mse`, accumulated cross-entropy `train_epoch_accum`,
/// accumulated MSE `train_epoch_mse_accum`), three answers each, so twelve cells.
/// By 0.1.286 ten were pinned: S74 covered `train_epoch`'s `SkipBatch`,
/// `train_epoch_mse`'s three arms and `train_epoch_mse_accum`'s `SkipBatch`; S64
/// covered the cross-entropy accumulator's three arms; S65 covered the MSE
/// accumulator's remaining two. Left over are `train_epoch`'s default `Step` and
/// `ZeroGrads` arms -- both one line in the same `match`, neither entered by a
/// clean epoch.
///
/// Construction is the S64 one: `1e39` saturates to `inf` in f32 storage, the
/// logits are `inf`, `softmax` turns that into `NaN`, and the gradient is `NaN`
/// rather than `inf`. A `1 -> 2` layer with both weights `1.0`, batch of two.
///
/// | `on_nonfinite` | step taken | weights | `skipped()` | `batches()` |
/// |---|---|---|---|---|
/// | `Step` (default) | yes | `NaN` | 0 | 1 |
/// | `ZeroGrads` | yes | untouched (`1.0`) | 0 | 1 |

///|
test "per-batch cross-entropy steps into NaN by default" {
  let layer = overflow_accum_layer(66)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let inputs = @tensor.Tensor::from_data([1.0e39, 1.0e39], [2, 1])
  let targets = @tensor.Tensor::from_data([0, 1], [2], dtype=@core.DType::I32)
  let report = train_epoch(layer, opt, inputs, targets, batch_size=2)
  assert_eq(report.skipped(), 0)
  assert_eq(report.batches(), 1)
  assert_eq(report.samples(), 2)
  // `1 - 0.5 * NaN` is `NaN`: the default keeps the old behaviour, and the
  // weight is gone (written as `w != w`, the repository's NaN test).
  assert_true(layer.weight().data[0] != layer.weight().data[0])
  assert_true(layer.weight().data[1] != layer.weight().data[1])
}

///|
test "per-batch cross-entropy keeps the batch but zeroes the gradient on ZeroGrads" {
  let layer = overflow_accum_layer(67)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let inputs = @tensor.Tensor::from_data([1.0e39, 1.0e39], [2, 1])
  let targets = @tensor.Tensor::from_data([0, 1], [2], dtype=@core.DType::I32)
  let report = train_epoch(
    layer,
    opt,
    inputs,
    targets,
    batch_size=2,
    on_nonfinite=NonfiniteGrad::ZeroGrads,
  )
  // The step happened and the batch counts: its loss was real, only its
  // gradient was not usable.
  assert_eq(report.skipped(), 0)
  assert_eq(report.batches(), 1)
  assert_eq(report.samples(), 2)
  // A zero gradient moves nothing.
  assert_eq(layer.weight().data[0], 1.0)
  assert_eq(layer.weight().data[1], 1.0)
}

///|
test "ZeroGrads is a no-op on a finite per-batch cross-entropy epoch" {
  let (inputs, targets) = accum_dataset()
  let stepped = accum_model(68)
  let zeroed = accum_model(68)
  let stepped_mod : &@nn.Module = stepped
  let zeroed_mod : &@nn.Module = zeroed
  let opt_a = @optim.SGD::new(stepped_mod.parameters(), 0.1)
  let opt_b = @optim.SGD::new(zeroed_mod.parameters(), 0.1)
  let a = train_epoch(
    stepped_mod,
    opt_a,
    inputs,
    targets,
    batch_size=5,
    seed=68,
  )
  let b = train_epoch(
    zeroed_mod,
    opt_b,
    inputs,
    targets,
    batch_size=5,
    seed=68,
    on_nonfinite=NonfiniteGrad::ZeroGrads,
  )
  assert_eq(a.skipped(), 0)
  assert_eq(b.skipped(), 0)
  assert_eq(a.batches(), b.batches())
  assert_eq(a.samples(), b.samples())
  assert_eq(a.loss(), b.loss())
  // Same seed, same data, same steps: the parameters must be bit-identical.
  assert_eq(
    accum_param_gap(stepped_mod.parameters(), zeroed_mod.parameters()),
    0.0,
  )
}
