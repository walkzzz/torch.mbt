///|
/// Does the sequence normaliser slice the same way the image one does?
///
/// `BatchNorm1d` is `BatchNorm2d` on a `[N, C, 1, L]` view, so the arithmetic is
/// identical -- but "identical arithmetic" is a claim about code, not about
/// numbers. This example runs the same experiment twice, once per layer, on the
/// same values and the same linear head, and puts the two slice penalties side by
/// side: if the delegation is honest the two gaps agree to rounding, and if it is
/// not, one of them will be quietly zero.
///
/// It also re-measures the frozen case for the 1-D layer. `docs/usage.md` tells a
/// reader to freeze the statistics before slicing a normalised model; that advice
/// should not rest on an experiment performed only on images.
pub struct SequenceNormRun {
  /// Rows in the logical batch.
  images : Int32
  /// Steps per sequence.
  length : Int32
  /// Rows per forward pass.
  micro_batch : Int32
  /// Largest parameter gap for the 1-D layer, statistics live.
  one_d_gap : Double
  /// Loss gap for the 1-D layer, statistics live.
  one_d_loss_gap : Double
  /// Largest parameter gap for the 1-D layer with the statistics frozen.
  one_d_frozen_gap : Double
  /// Largest parameter gap for the 2-D layer on the same values, statistics live.
  two_d_gap : Double
  /// Loss gap for the 2-D layer, statistics live.
  two_d_loss_gap : Double
  /// Largest parameter gap for the 2-D layer with the statistics frozen.
  two_d_frozen_gap : Double
}

///|
pub fn SequenceNormRun::images(self : SequenceNormRun) -> Int32 {
  self.images
}

///|
pub fn SequenceNormRun::length(self : SequenceNormRun) -> Int32 {
  self.length
}

///|
pub fn SequenceNormRun::micro_batch(self : SequenceNormRun) -> Int32 {
  self.micro_batch
}

///|
pub fn SequenceNormRun::one_d_gap(self : SequenceNormRun) -> Double {
  self.one_d_gap
}

///|
pub fn SequenceNormRun::one_d_loss_gap(self : SequenceNormRun) -> Double {
  self.one_d_loss_gap
}

///|
pub fn SequenceNormRun::one_d_frozen_gap(self : SequenceNormRun) -> Double {
  self.one_d_frozen_gap
}

///|
pub fn SequenceNormRun::two_d_gap(self : SequenceNormRun) -> Double {
  self.two_d_gap
}

///|
pub fn SequenceNormRun::two_d_loss_gap(self : SequenceNormRun) -> Double {
  self.two_d_loss_gap
}

///|
pub fn SequenceNormRun::two_d_frozen_gap(self : SequenceNormRun) -> Double {
  self.two_d_frozen_gap
}

///|
/// `images` rows of `features` x `length` values spread over a band wide enough
/// that per-channel means differ, with a label that cycles so the head has
/// something to fit.
fn accum_seq_data(
  images : Int32,
  features : Int32,
  length : Int32,
  classes : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for n in 0..<images {
    for c in 0..<features {
      for l in 0..<length {
        let v = ((n * 7 + c * 5 + l * 3) % 11).to_double() / 11.0 - 0.5
        xs.push(v)
      }
    }
    ys.push((n % classes).to_double())
  }
  let inputs = @tensor.Tensor::from_data(xs, [images, features, length])
  let targets = @tensor.Tensor::from_data(ys, [images], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
/// `BatchNorm1d` -> `Flatten` -> `Linear` over `[N, C, L]`.
fn accum_seq_model_1d(
  features : Int32,
  length : Int32,
  classes : Int32,
  training : Bool,
) -> @nn.Sequential raise @core.TorchError {
  let model = @nn.Sequential::new([
    @nn.BatchNorm1d::new(features),
    @nn.Flatten::new(),
    @nn.Linear::new(features * length, classes, seed=3301),
  ])
  let as_module : &@nn.Module = model
  as_module.set_training(training)
  model
}

///|
/// `BatchNorm2d` -> `Flatten` -> `Linear` over the same values viewed as
/// `[N, C, 1, L]`. The head has the same shape, so the two models differ only in
/// which layer consumes the input.
fn accum_seq_model_2d(
  features : Int32,
  length : Int32,
  classes : Int32,
  training : Bool,
) -> @nn.Sequential raise @core.TorchError {
  let model = @nn.Sequential::new([
    @nn.BatchNorm2d::new(features),
    @nn.Flatten::new(),
    @nn.Linear::new(features * length, classes, seed=3301),
  ])
  let as_module : &@nn.Module = model
  as_module.set_training(training)
  model
}

///|
/// One whole-batch step against one sliced step, returning the largest parameter
/// gap and the loss gap.
fn accum_seq_gap(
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
  let once = @train.train_epoch(
    whole,
    opt_whole,
    inputs,
    targets,
    batch_size~,
    seed=5,
  )
  let split = @train.train_epoch_accum(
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
/// Runs the four measurements: 1-D live, 1-D frozen, 2-D live, 2-D frozen.
pub fn probe_sequence_norm_accumulation(
  images~ : Int32 = 8,
  features~ : Int32 = 3,
  length~ : Int32 = 4,
  classes~ : Int32 = 2,
) -> SequenceNormRun raise @core.TorchError {
  let micro_batch = images / 2
  let (inputs, targets) = accum_seq_data(images, features, length, classes)
  // The same values seen as an image batch of height one; nothing is copied or
  // rescaled, so any gap between the 1-D and 2-D numbers is the layers' doing.
  let as_images = inputs.reshape([images, features, 1, length])
  let (one_d_gap, one_d_loss_gap) = accum_seq_gap(
    accum_seq_model_1d(features, length, classes, true),
    accum_seq_model_1d(features, length, classes, true),
    inputs,
    targets,
    images,
    micro_batch,
  )
  let (one_d_frozen_gap, _) = accum_seq_gap(
    accum_seq_model_1d(features, length, classes, false),
    accum_seq_model_1d(features, length, classes, false),
    inputs,
    targets,
    images,
    micro_batch,
  )
  let (two_d_gap, two_d_loss_gap) = accum_seq_gap(
    accum_seq_model_2d(features, length, classes, true),
    accum_seq_model_2d(features, length, classes, true),
    as_images,
    targets,
    images,
    micro_batch,
  )
  let (two_d_frozen_gap, _) = accum_seq_gap(
    accum_seq_model_2d(features, length, classes, false),
    accum_seq_model_2d(features, length, classes, false),
    as_images,
    targets,
    images,
    micro_batch,
  )
  {
    images,
    length,
    micro_batch,
    one_d_gap,
    one_d_loss_gap,
    one_d_frozen_gap,
    two_d_gap,
    two_d_loss_gap,
    two_d_frozen_gap,
  }
}
