///|
/// S233: `fit_regression_validated` 上的三处判据缺口，以及一处**判不了**的诚实记录。
///
/// `train/regress_validated.mbt`
///
/// ```text
/// :168  if every <= 1 { "… needs every > 1 to leave a training split, got {every}" }
/// :186  for i in 0..<samples { if i % every == 0 { val_rows.push(i) } else { train_rows.push(i) } }
/// :222  seed=base + index
/// ```
///
/// 前两条在本文件被钉住：
///
/// - `:168` 弱化成 `< 0` 之后 `every = 1` 不在这里被拒，而是落进 `:193` 的
///   `"split left 0 training and 8 validation rows"` —— 拒绝发生了，参数却指错了层
///   （与同一轮 `evaluate` 的 `batch_size`、上一轮 `fit_validated` 的 `every` 同一形状）。
/// - `:186` 的 `==` 改成 `!=` 会把训练集与验证集**整体互换**。既有用例都是
///   `every=4`、48 行，互换后两边仍然非空（36/12）、曲线仍然下降、best 仍然恢复，所以存活。
///
/// `:222` 的 `base + index` 改成 `base - index` **本轮没有钉住**，原因是它需要一个
/// 「第 0 个 epoch 不动权重」的对照：只有权重不动，第 1 个 epoch 的损失才等于
/// 「全新模型单独跑 seed=base+1 的第 0 个 epoch」。`SGD::new(params, 0.0)` 这条路被
/// `optim/sgd.mbt:32` 的 `judge_learning_rate` 封死（`0.0 < lr`），空参数列表也被拒，
/// 于是「冻结权重」这个最直接的对照构造在本仓库不可用。这条按
/// `insufficient-observation` 记进 `.csiv/issues.jsonl`，重开条件写在 issue 里，
/// 不许当成「已覆盖」。同一句话在 `train/fit_plateau.mbt:139`、`train/fit_accum.mbt`、
/// `train/accum_validated.mbt` 各有一份，症状相同。

///|
/// 8 行直线、`every=4`（验证行是 0 与 4）、每轮一个 4 行批次。
fn s233_regress_split_probe(
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs : Int32,
  every : Int32,
) -> RegressionValidatedReport raise {
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=990)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  fit_regression_validated(
    model,
    optimizer,
    inputs,
    targets,
    epochs~,
    every~,
    patience=40,
    batch_size=6,
    seed=1,
  )
}

///|
test "the even rows are the validation split, measured without training a step" {
  // epochs=0：一步都不走，收尾的 train/val 两条 MSE 纯粹是「按哪个 split 量的」。
  // 偶数行（验证行，`i % every == 0`）的目标取模型自己的输出 → 残差 0；
  // 奇数行加 10 → 残差 10。把 `==` 改成 `!=` 之后两个 split 互换，
  // val_mse 从 0 变成 100、train_mse 从 100 变成 0。
  let xs : Array[Double] = []
  for i in 0..<6 {
    xs.push(i.to_double())
  }
  let inputs = @tensor.Tensor::from_data(xs, [6, 1])
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=990)
  let predicted = model.forward(inputs)
  let ys : Array[Double] = []
  for i in 0..<6 {
    let offset = if i % 2 == 0 { 0.0 } else { 10.0 }
    ys.push(predicted.data[i] + offset)
  }
  let targets = @tensor.Tensor::from_data(ys, [6, 1])
  let report = s233_regress_split_probe(inputs, targets, 0, 2)
  assert_eq(report.epochs_run(), 0)
  assert_eq(report.val_mse(), 0.0)
  assert_true(report.train_mse() > 99.0)
  assert_true(report.val_r2_defined())
  // 对照：换一个 every，同一份数据的两条 MSE 必须跟着换，否则上面那条只是常真。
  // `every = 3` 时验证行是 0 与 3：残差 0 + 残差 10 → 均值 50。
  let other = s233_regress_split_probe(inputs, targets, 0, 3)
  assert_true(other.val_mse() > 40.0 && other.val_mse() < 60.0)
}

///|
test "every = 1 is refused by the every guard, not by the empty split" {
  let (inputs, targets) = line_data(8)
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=990)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  let probe : (Int32) -> String = every => {
    s233_err(() => {
      ignore(
        fit_regression_validated(
          model,
          optimizer,
          inputs,
          targets,
          epochs=1,
          every~,
          patience=40,
          batch_size=4,
          seed=1,
        ),
      )
    })
  }
  assert_eq(
    probe(1),
    "InvalidArgument: fit_regression_validated needs every > 1 to leave a training split, got 1",
  )
  assert_eq(
    probe(0),
    "InvalidArgument: fit_regression_validated needs every > 1 to leave a training split, got 0",
  )
  // 对照：every = 2 时同一个调用必须走得通，否则上面两条只是在压「这个函数什么都不接受」。
  assert_eq(probe(2), "no error")
}
