///|
/// S233: `evaluate` 的三道守卫，文案在仓库里**只出现在源码里**，一条用例都没有。
///
/// `train/evaluate.mbt`
///
/// ```text
/// :54  if inputs.rank() < 2 { "evaluate expects an [N, ...] input, got rank {rank}" }
/// :60  if targets.numel() != samples { "evaluate needs one target per row: {...} vs {...}" }
/// :65  if batch_size <= 0 { "evaluate batch_size must be positive, got {batch_size}" }
/// ```
///
/// `git grep "evaluate batch_size must be positive"` 只匹配到 `train/evaluate.mbt:67` 这一行，
/// 也就是说这句话从来没有被任何用例比过。`:65` 的 `<=` 改成 `<` 后仍然存活，因为
/// `batch_size = 0` 会落进 `epoch_batches` 的同名守卫，报的是**另一层**的文案
/// （`"epoch_batches: batch_size must be positive"`）—— 拒绝发生了，但把参数指错了层。
///
/// 同句守卫在别的入口**都有**判据：`confusion_matrix` 的 `batch_size` 由
/// `train/confusion_guard_sprint44_wbtest.mbt:78/:87` 压着 `0` 与 `-2`，
/// `train/accum.mbt` 与 `train/accum_validated.mbt` 各有一条（`accum_batch_size_sprint169:30`、
/// `accum_validated_batch_sprint190:42`）。四个入口、同一句话，独独 `evaluate` 空着。
///
/// 这是 S232 那条「同句守卫有几个入口」的第二个实例，换的是 `batch_size` 而不是 `every`。

///|
fn s233_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    e => e.to_str()
  }
}

///|
test "evaluate refuses a rank-one input with its own message" {
  let model = class0_model()
  let m : &@nn.Module = model
  let flat = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let labels = @tensor.Tensor::from_data(
    [0.0, 1.0],
    [2],
    dtype=@core.DType::I32,
  )
  assert_eq(
    s233_err(() => ignore(evaluate(m, flat, labels))),
    "InvalidArgument: evaluate expects an [N, ...] input, got rank 1",
  )
}

///|
test "evaluate refuses a target count that does not match the rows" {
  let (inputs, _) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  let short = @tensor.Tensor::from_data(
    [0.0, 1.0, 0.0],
    [3],
    dtype=@core.DType::I32,
  )
  assert_eq(
    s233_err(() => ignore(evaluate(m, inputs, short))),
    "ShapeMismatch: evaluate needs one target per row: 3 vs 4",
  )
}

///|
test "evaluate refuses a zero batch size at its own layer, and still measures when valid" {
  let (inputs, targets) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  // `batch_size = 0` 在下层的 `epoch_batches` 里也会被拒，但那条文案说的是 epoch_batches。
  // 这里钉的是 `evaluate` 自己那一层：参数诊断必须指向调用者写的那个入口。
  assert_eq(
    s233_err(() => ignore(evaluate(m, inputs, targets, batch_size=0))),
    "InvalidArgument: evaluate batch_size must be positive, got 0",
  )
  assert_eq(
    s233_err(() => ignore(evaluate(m, inputs, targets, batch_size=-4))),
    "InvalidArgument: evaluate batch_size must be positive, got -4",
  )
  // 正面对照：同一对 inputs/targets 在合法参数下必须真的量出 4 个样本，
  // 否则上面两条只是在压「这个函数什么都拒绝」。
  let report = evaluate(m, inputs, targets, batch_size=4)
  assert_eq(report.samples(), 4)
  assert_eq(report.batches(), 1)
  assert_eq(
    s233_err(() => ignore(evaluate(m, inputs, targets, batch_size=4))),
    "no error",
  )
}
