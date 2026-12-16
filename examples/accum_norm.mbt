///|
/// Where accumulation stops being exact, measured rather than asserted in prose.
///
/// The accumulation drivers rest on one claim: taking a logical batch in slices
/// produces the gradient of the whole batch. That holds because a loss is a mean
/// over rows and the per-slice scaling recovers the whole-batch mean. A batch-norm
/// layer breaks the premise underneath it: in training mode it normalises with the
/// mean and variance of whatever it was handed, so two slices of four are not two
/// halves of a batch of eight, and the two steps land on different parameters.
///
/// This example puts both numbers next to each other on the same model and the same
/// data: the gap with the statistics live (training mode) and the gap with them
/// frozen (eval mode, which is the form a trained model is fine-tuned in). The
/// second gap being at rounding level is what makes the caveat actionable -- freeze
/// the statistics and slicing is exact again.
pub struct NormAccumRun {
  /// Images in the logical batch.
  images : Int32
  /// Images per forward pass.
  micro_batch : Int32
  /// Largest parameter gap between the whole-batch and sliced step, statistics live.
  training_gap : Double
  /// Gap between the two reported losses, statistics live.
  training_loss_gap : Double
  /// Largest parameter gap with the running statistics frozen.
  frozen_gap : Double
  /// Gap between the two reported losses with the running statistics frozen.
  frozen_loss_gap : Double
}

///|
pub fn NormAccumRun::images(self : NormAccumRun) -> Int32 {
  self.images
}

///|
pub fn NormAccumRun::micro_batch(self : NormAccumRun) -> Int32 {
  self.micro_batch
}

///|
/// How far apart the two steps are when the normalisation reads the batch it is
/// given. Expect something around `1e-3`, three orders above the `1e-8` that the
/// same comparison gives on a stack without a normalisation layer.
pub fn NormAccumRun::training_gap(self : NormAccumRun) -> Double {
  self.training_gap
}

///|
pub fn NormAccumRun::training_loss_gap(self : NormAccumRun) -> Double {
  self.training_loss_gap
}

///|
/// How far apart they are once the statistics are frozen: rounding level, which is
/// the same bound the accumulation tests use on plain stacks.
pub fn NormAccumRun::frozen_gap(self : NormAccumRun) -> Double {
  self.frozen_gap
}

///|
pub fn NormAccumRun::frozen_loss_gap(self : NormAccumRun) -> Double {
  self.frozen_loss_gap
}

///|
/// The data the two runs share: `images` pictures of `channels` x `size` x `size`
/// with values spread over a band wide enough that per-channel means differ, and a
/// label that alternates so the classifier has something to learn.
fn accum_norm_data(
  images : Int32,
  channels : Int32,
  size : Int32,
  classes : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for n in 0..<images {
    for c in 0..<channels {
      for h in 0..<size {
        for w in 0..<size {
          let v = ((n * 11 + c * 7 + h * 5 + w * 3) % 13).to_double() / 13.0 -
            0.5
          xs.push(v)
        }
      }
    }
    ys.push((n % classes).to_double())
  }
  let inputs = @tensor.Tensor::from_data(xs, [images, channels, size, size])
  let targets = @tensor.Tensor::from_data(ys, [images], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
/// `BatchNorm2d` -> `Flatten` -> `Linear`, with the batch-norm layer either reading
/// the batch it is handed or using what it has stored.
fn accum_norm_model(
  channels : Int32,
  size : Int32,
  classes : Int32,
  training : Bool,
) -> @nn.Sequential raise @core.TorchError {
  let model = @nn.Sequential::new([
    @nn.BatchNorm2d::new(channels),
    @nn.Flatten::new(),
    @nn.Linear::new(channels * size * size, classes, seed=3300),
  ])
  let as_module : &@nn.Module = model
  as_module.set_training(training)
  model
}

///|
/// One step each way on freshly built models, returning the largest parameter gap
/// and the gap between the two reported losses.
fn accum_norm_step(
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  channels : Int32,
  size : Int32,
  classes : Int32,
  batch_size : Int32,
  micro_batch : Int32,
  training : Bool,
) -> (Double, Double) raise @core.TorchError {
  let whole_model = accum_norm_model(channels, size, classes, training)
  let sliced_model = accum_norm_model(channels, size, classes, training)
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
/// Runs the comparison twice on the same data: once with the normalisation reading
/// its batch, once with the statistics frozen.
pub fn probe_norm_accumulation(
  images~ : Int32 = 8,
  channels~ : Int32 = 3,
  size~ : Int32 = 4,
  classes~ : Int32 = 2,
) -> NormAccumRun raise @core.TorchError {
  let micro_batch = images / 2
  let (inputs, targets) = accum_norm_data(images, channels, size, classes)
  let (training_gap, training_loss_gap) = accum_norm_step(
    inputs, targets, channels, size, classes, images, micro_batch, true,
  )
  let (frozen_gap, frozen_loss_gap) = accum_norm_step(
    inputs, targets, channels, size, classes, images, micro_batch, false,
  )
  {
    images,
    micro_batch,
    training_gap,
    training_loss_gap,
    frozen_gap,
    frozen_loss_gap,
  }
}
