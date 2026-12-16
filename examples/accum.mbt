///|
/// An effective batch assembled from smaller ones, on a model whose forward pass
/// is the expensive part.
///
/// The previous accumulation tests use ten rows and two features, where the
/// arithmetic is easy to follow and nothing takes measurable time. This example is
/// the case the feature exists for: a hidden layer wide enough that batch 32 is
/// what fits, while the run wants the gradient of batch 32 taken in slices of 8.
///
/// It reports three numbers rather than one. `gap` says whether the sliced step
/// landed where the whole-batch step landed, which is the correctness claim.
/// `first_loss` and `last_loss` say the run learned something, which is the part a
/// numerically identical but useless driver would fail. And `accuracy` is measured
/// with the model in eval mode, so the number is comparable to the other examples.
pub struct AccumRun {
  samples : Int32
  features : Int32
  classes : Int32
  epochs : Int32
  batch_size : Int32
  micro_batch : Int32
  whole_loss : Double
  split_loss : Double
  gap : Double
  first_loss : Double
  last_loss : Double
  accuracy : Double
}

///|
pub fn AccumRun::samples(self : AccumRun) -> Int32 {
  self.samples
}

///|
pub fn AccumRun::features(self : AccumRun) -> Int32 {
  self.features
}

///|
pub fn AccumRun::classes(self : AccumRun) -> Int32 {
  self.classes
}

///|
pub fn AccumRun::epochs(self : AccumRun) -> Int32 {
  self.epochs
}

///|
/// The logical batch: one optimizer step per this many samples.
pub fn AccumRun::batch_size(self : AccumRun) -> Int32 {
  self.batch_size
}

///|
/// Rows per forward pass, which is what the memory budget actually allows.
pub fn AccumRun::micro_batch(self : AccumRun) -> Int32 {
  self.micro_batch
}

///|
/// Loss after one step taken on the whole logical batch.
pub fn AccumRun::whole_loss(self : AccumRun) -> Double {
  self.whole_loss
}

///|
/// Loss after one step taken in slices. Equal to `whole_loss` up to the last bit
/// of f32 storage, not exactly: three means summed are not one mean.
pub fn AccumRun::split_loss(self : AccumRun) -> Double {
  self.split_loss
}

///|
/// Largest absolute parameter difference after those two steps.
pub fn AccumRun::gap(self : AccumRun) -> Double {
  self.gap
}

///|
pub fn AccumRun::first_loss(self : AccumRun) -> Double {
  self.first_loss
}

///|
pub fn AccumRun::last_loss(self : AccumRun) -> Double {
  self.last_loss
}

///|
/// Row accuracy on the full training set after the run, measured in eval mode.
pub fn AccumRun::accuracy(self : AccumRun) -> Double {
  self.accuracy
}

///|
/// The synthetic dataset: four classes, each marked by which of the first four
/// features is loudest, with the remaining twelve features weak enough that a model
/// has to find the right four.
fn accum_mlp_data(
  samples : Int32,
  features : Int32,
  classes : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let label = i % classes
    for f in 0..<features {
      let hot = if f < classes && f == label { 0.9 } else { 0.0 }
      // A slow ripple keeps the classes from being linearly separable by one
      // feature alone; without it every epoch would converge in the first step.
      let ripple = ((i * 7 + f * 3) % 11).to_double() / 110.0 - 0.05
      xs.push(hot + ripple)
    }
    ys.push(label.to_double())
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, features])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
/// Builds two identical models, steps one on the whole batch and one in slices,
/// then trains the sliced model for `epochs` epochs and reports the curve.
pub fn train_accumulated_mlp(
  samples~ : Int32 = 96,
  features~ : Int32 = 16,
  classes~ : Int32 = 4,
  hidden~ : Int32 = 32,
  epochs~ : Int32 = 12,
  batch_size~ : Int32 = 32,
  micro_batch~ : Int32 = 8,
) -> AccumRun raise @core.TorchError {
  let (inputs, targets) = accum_mlp_data(samples, features, classes)
  let build = () => {
    @nn.Sequential::new([
      @nn.Linear::new(features, hidden, seed=1500),
      @nn.ReLU::new(),
      @nn.Linear::new(hidden, classes, seed=1501),
    ])
  }
  let whole_model = build()
  let sliced_model = build()
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.2)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.2)
  let once = @train.train_epoch(
    whole,
    opt_whole,
    inputs,
    targets,
    batch_size~,
    seed=9,
  )
  let split = @train.train_epoch_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size~,
    micro_batch~,
    seed=9,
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
  // The run proper starts from the sliced model, which has already taken one step.
  let curve = @train.fit_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    epochs~,
    batch_size~,
    micro_batch~,
    seed=9,
  )
  let accuracy = @train.evaluate(sliced, inputs, targets, batch_size~).accuracy()
  {
    samples,
    features,
    classes,
    epochs,
    batch_size,
    micro_batch,
    whole_loss: once.loss(),
    split_loss: split.loss(),
    gap,
    first_loss: curve.loss_at(0),
    last_loss: curve.loss_at(curve.length() - 1),
    accuracy,
  }
}
