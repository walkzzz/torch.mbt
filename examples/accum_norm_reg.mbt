///|
/// The same slicing question on a regression task.
///
/// The accumulation caveat for normalising layers was measured on a classifier
/// (`examples/accum_norm.mbt`) and on the 1-D layer (`examples/accum_norm1d.mbt`).
/// Both report a loss gap in cross-entropy units. A regression model has no
/// softmax and no label set, so its loss is a plain mean squared error -- a
/// quadratic in the parameters rather than a log-likelihood -- and there is no
/// reason to assume the two behave the same way. This example measures it.
///
/// It also checks the advice rather than repeating it: freeze the running
/// statistics and slicing must be exact again, this time in MSE units.
pub struct RegressionNormRun {
  /// Rows in the logical batch.
  rows : Int32
  /// Rows per forward pass.
  micro_batch : Int32
  /// Largest parameter gap between the whole-batch and sliced step, statistics live.
  live_gap : Double
  /// Gap between the two reported MSE values, statistics live.
  live_loss_gap : Double
  /// Largest parameter gap with the statistics frozen.
  frozen_gap : Double
  /// Gap between the two reported MSE values with the statistics frozen.
  frozen_loss_gap : Double
  /// The same two numbers for the 2-D layer on the same values, statistics live.
  image_live_gap : Double
  image_live_loss_gap : Double
  /// And with the 2-D layer's statistics frozen.
  image_frozen_gap : Double
  image_frozen_loss_gap : Double
}

///|
pub fn RegressionNormRun::rows(self : RegressionNormRun) -> Int32 {
  self.rows
}

///|
pub fn RegressionNormRun::micro_batch(self : RegressionNormRun) -> Int32 {
  self.micro_batch
}

///|
pub fn RegressionNormRun::live_gap(self : RegressionNormRun) -> Double {
  self.live_gap
}

///|
pub fn RegressionNormRun::live_loss_gap(self : RegressionNormRun) -> Double {
  self.live_loss_gap
}

///|
pub fn RegressionNormRun::frozen_gap(self : RegressionNormRun) -> Double {
  self.frozen_gap
}

///|
pub fn RegressionNormRun::frozen_loss_gap(self : RegressionNormRun) -> Double {
  self.frozen_loss_gap
}

///|
/// The parameter gap of the 2-D view, on the same values and the same seed.
pub fn RegressionNormRun::image_live_gap(self : RegressionNormRun) -> Double {
  self.image_live_gap
}

///|
pub fn RegressionNormRun::image_live_loss_gap(
  self : RegressionNormRun,
) -> Double {
  self.image_live_loss_gap
}

///|
pub fn RegressionNormRun::image_frozen_gap(self : RegressionNormRun) -> Double {
  self.image_frozen_gap
}

///|
pub fn RegressionNormRun::image_frozen_loss_gap(
  self : RegressionNormRun,
) -> Double {
  self.image_frozen_loss_gap
}

///|
/// `rows` sequences of `features` x `length` values, each paired with a real
/// target built from its own entries so the two are not independent.
fn accum_reg_data(
  rows : Int32,
  features : Int32,
  length : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  let span = (features * length).to_double()
  for n in 0..<rows {
    let mut total = 0.0
    for c in 0..<features {
      for l in 0..<length {
        let v = ((n * 5 + c * 3 + l * 2) % 9).to_double() / 9.0 - 0.5
        xs.push(v)
        total = total + v
      }
    }
    // A target that is a fixed affine function of the row sum, in a range the
    // linear head can reach, so the loss is a live number rather than a floor.
    ys.push(total / span * 4.0 + 0.25)
  }
  let inputs = @tensor.Tensor::from_data(xs, [rows, features, length])
  let targets = @tensor.Tensor::from_data(ys, [rows, 1])
  (inputs, targets)
}

///|
/// `BatchNorm1d` -> `Flatten` -> `Linear` with a one-column output.
fn accum_reg_model(
  features : Int32,
  length : Int32,
  training : Bool,
) -> @nn.Sequential raise @core.TorchError {
  let model = @nn.Sequential::new([
    @nn.BatchNorm1d::new(features),
    @nn.Flatten::new(),
    @nn.Linear::new(features * length, 1, seed=3302),
  ])
  let as_module : &@nn.Module = model
  as_module.set_training(training)
  model
}

///|
/// One whole-batch MSE step against one sliced MSE step.
fn accum_reg_gap(
  whole_model : @nn.Sequential,
  sliced_model : @nn.Sequential,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  batch_size : Int32,
  micro_batch : Int32,
) -> (Double, Double) raise @core.TorchError {
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.1)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.1)
  let once = @train.train_epoch_mse(
    whole,
    opt_whole,
    inputs,
    targets,
    batch_size~,
    seed=5,
  )
  let split = @train.train_epoch_mse_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size~,
    micro_batch~,
    seed=5,
  )
  let a = whole.parameters()
  let b = sliced.parameters()
  let mut gap = 0.0
  for i, p in a {
    for j, v in p.data {
      let d = (v - b[i].data[j]).abs()
      if d > gap {
        gap = d
      }
    }
  }
  (gap, (once.loss() - split.loss()).abs())
}

///|
/// The same head behind `BatchNorm2d`, for the `[N, C, 1, L]` view of the same
/// values. Identical seeds and identical shapes after `Flatten`, so the only
/// difference from `accum_reg_model` is which layer consumes the input.
fn accum_reg_model_image(
  features : Int32,
  length : Int32,
  training : Bool,
) -> @nn.Sequential raise @core.TorchError {
  let model = @nn.Sequential::new([
    @nn.BatchNorm2d::new(features),
    @nn.Flatten::new(),
    @nn.Linear::new(features * length, 1, seed=3302),
  ])
  let as_module : &@nn.Module = model
  as_module.set_training(training)
  model
}

///|
/// Live statistics against frozen, both in MSE units.
pub fn probe_regression_norm_accumulation(
  rows~ : Int32 = 8,
  features~ : Int32 = 3,
  length~ : Int32 = 4,
) -> RegressionNormRun raise @core.TorchError {
  let micro_batch = rows / 2
  let (inputs, targets) = accum_reg_data(rows, features, length)
  // The same values seen as images of height one; nothing is copied or rescaled.
  let as_images = inputs.reshape([rows, features, 1, length])
  let (live_gap, live_loss_gap) = accum_reg_gap(
    accum_reg_model(features, length, true),
    accum_reg_model(features, length, true),
    inputs,
    targets,
    rows,
    micro_batch,
  )
  let (frozen_gap, frozen_loss_gap) = accum_reg_gap(
    accum_reg_model(features, length, false),
    accum_reg_model(features, length, false),
    inputs,
    targets,
    rows,
    micro_batch,
  )
  let (image_live_gap, image_live_loss_gap) = accum_reg_gap(
    accum_reg_model_image(features, length, true),
    accum_reg_model_image(features, length, true),
    as_images,
    targets,
    rows,
    micro_batch,
  )
  let (image_frozen_gap, image_frozen_loss_gap) = accum_reg_gap(
    accum_reg_model_image(features, length, false),
    accum_reg_model_image(features, length, false),
    as_images,
    targets,
    rows,
    micro_batch,
  )
  {
    rows,
    micro_batch,
    live_gap,
    live_loss_gap,
    frozen_gap,
    frozen_loss_gap,
    image_live_gap,
    image_live_loss_gap,
    image_frozen_gap,
    image_frozen_loss_gap,
  }
}
