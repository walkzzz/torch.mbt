///|
/// A regression with more than one output, and a held-out split.
///
/// Every earlier example predicts a class, so the output is a score per class and
/// the answer is one of them. Here the model predicts a pair of numbers, and both
/// have to be right at once: the loss averages over both columns, so an example
/// that fits the first output and misses the second is scored as half wrong, which
/// is the only thing mean squared error can mean for a vector target.
///
/// Two details make this a different shape of code rather than a rename. The target
/// is `[N, 2]`, not `[N]`, so the drivers compare shapes instead of taking an argmax;
/// and the evaluation reports a variance-explained ratio instead of an accuracy,
/// because there is no label to match.
pub struct RegressionRun {
  samples : Int32
  features : Int32
  outputs : Int32
  epochs : Int32
  stopped : Bool
  best_epoch : Int32
  mse_before : Double
  r2_before : Double
  train_mse : Double
  val_mse : Double
  val_r2 : Double
}

///|
pub fn RegressionRun::samples(self : RegressionRun) -> Int32 {
  self.samples
}

///|
pub fn RegressionRun::features(self : RegressionRun) -> Int32 {
  self.features
}

///|
/// Target columns predicted per sample.
pub fn RegressionRun::outputs(self : RegressionRun) -> Int32 {
  self.outputs
}

///|
pub fn RegressionRun::epochs(self : RegressionRun) -> Int32 {
  self.epochs
}

///|
pub fn RegressionRun::stopped(self : RegressionRun) -> Bool {
  self.stopped
}

///|
pub fn RegressionRun::best_epoch(self : RegressionRun) -> Int32 {
  self.best_epoch
}

///|
/// Validation scores before any training, taken from the same split the run was
/// measured on. Without this the final number has nothing to be better than.
pub fn RegressionRun::mse_before(self : RegressionRun) -> Double {
  self.mse_before
}

///|
pub fn RegressionRun::r2_before(self : RegressionRun) -> Double {
  self.r2_before
}

///|
pub fn RegressionRun::train_mse(self : RegressionRun) -> Double {
  self.train_mse
}

///|
pub fn RegressionRun::val_mse(self : RegressionRun) -> Double {
  self.val_mse
}

///|
pub fn RegressionRun::val_r2(self : RegressionRun) -> Double {
  self.val_r2
}

///|
/// Trains a two-in, two-out linear map from `y = A x + b`, watching a held-out
/// split, and reports both the before and after numbers.
///
/// The data is generated from a fixed matrix, so the example is a test too: if the
/// reported validation `r2` is not essentially 1, the driver's arithmetic is wrong,
/// not the model's luck. The target is noiseless on purpose -- with noise, the best
/// attainable error is the noise floor and the check would only be approximate.
pub fn train_linear_regression(
  samples~ : Int32 = 128,
  epochs~ : Int32 = 200,
) -> RegressionRun raise @core.TorchError {
  if samples < 8 {
    raise @core.InvalidArgument(
      "train_linear_regression needs at least 8 rows, got \{samples}",
    )
  }
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 9).to_double() / 4.0 - 1.0
    let b = (i % 7).to_double() / 3.0 - 1.0
    xs.push(a)
    xs.push(b)
    ys.push(2.0 * a - 1.0 * b + 0.25)
    ys.push(0.5 * a + 3.0 * b - 0.75)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples, 2])
  let model : &@nn.Module = @nn.Linear::new(2, 2, seed=1001)
  // The same split the driver will use, so "before" is measured on the same rows
  // as "after" rather than on the whole dataset.
  let val_rows : Array[Int32] = []
  for i in 0..<samples {
    if i % 4 == 0 {
      val_rows.push(i)
    }
  }
  let val_x = @ops.take_rows(inputs, val_rows)
  let val_y = @ops.take_rows(targets, val_rows)
  model.set_training(false)
  let before = @train.evaluate_regression(model, val_x, val_y, batch_size=16)
  let optimizer : &@optim.Optimizer = @optim.Adam::new(
    model.parameters(),
    lr=0.05,
  )
  let report = @train.fit_regression_validated(
    model,
    optimizer,
    inputs,
    targets,
    epochs~,
    every=4,
    patience=20,
    batch_size=16,
    seed=11,
  )
  {
    samples,
    features: 2,
    outputs: 2,
    epochs: report.epochs_run(),
    stopped: report.stopped(),
    best_epoch: report.best_epoch(),
    mse_before: before.mse(),
    r2_before: before.r2(),
    train_mse: report.train_mse(),
    val_mse: report.val_mse(),
    val_r2: report.val_r2(),
  }
}
