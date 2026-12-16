///|
/// A two-number picture of a fit: what the model scores on the rows it trained
/// on, and what it scores on the rows it never saw.
///
/// The gap between the two is the only evidence of generalisation this framework
/// can offer without a real dataset, so it is worth reporting both sides rather
/// than a single accuracy.
pub struct HeldOutReport {
  train_accuracy : Double
  heldout_accuracy : Double
  train_loss : Double
  heldout_loss : Double
  train_samples : Int32
  heldout_samples : Int32
}

///|
pub fn HeldOutReport::train_accuracy(self : HeldOutReport) -> Double {
  self.train_accuracy
}

///|
pub fn HeldOutReport::heldout_accuracy(self : HeldOutReport) -> Double {
  self.heldout_accuracy
}

///|
pub fn HeldOutReport::train_loss(self : HeldOutReport) -> Double {
  self.train_loss
}

///|
pub fn HeldOutReport::heldout_loss(self : HeldOutReport) -> Double {
  self.heldout_loss
}

///|
pub fn HeldOutReport::train_samples(self : HeldOutReport) -> Int32 {
  self.train_samples
}

///|
pub fn HeldOutReport::heldout_samples(self : HeldOutReport) -> Int32 {
  self.heldout_samples
}

///|
/// Trains on three quarters of a small dataset and measures the rest.
///
/// The split is by row index (`i % 4 == 0` is held out), so the partition is
/// reproducible and the two sets are disjoint by construction. Both sides are
/// measured with `evaluate` in inference mode, which is the only way the numbers
/// are comparable: a training-mode measurement with Dropout active would be
/// scoring a different function.
///
/// The dataset is a noisy linear rule -- `sign(x0 + x1)` with a fraction of the
/// labels flipped -- so no model can reach 100%, and the held-out number is
/// therefore informative instead of automatically perfect.
pub fn heldout_split(
  epochs~ : Int32 = 120,
) -> HeldOutReport raise @core.TorchError {
  let samples : Int32 = 96
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    let mut label = if a + b > 0.0 { 1.0 } else { 0.0 }
    // Flip every eleventh label: the rule stays live, the ceiling does not.
    if i % 11 == 0 {
      label = 1.0 - label
    }
    ys.push(label)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let train_rows : Array[Int32] = []
  let heldout_rows : Array[Int32] = []
  for i in 0..<samples {
    if i % 4 == 0 {
      heldout_rows.push(i)
    } else {
      train_rows.push(i)
    }
  }
  let train_x = @ops.take_rows(inputs, train_rows)
  let train_y = @ops.take_rows(targets, train_rows)
  let heldout_x = @ops.take_rows(inputs, heldout_rows)
  let heldout_y = @ops.take_rows(targets, heldout_rows)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 16, seed=820),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 2, seed=821),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.5)
  ignore(
    @train.fit(
      model,
      optimizer,
      train_x,
      train_y,
      epochs~,
      batch_size=8,
      seed=9,
    ),
  )
  model.set_training(false)
  let train = @train.evaluate(model, train_x, train_y, batch_size=8)
  let heldout = @train.evaluate(model, heldout_x, heldout_y, batch_size=8)
  {
    train_accuracy: train.accuracy(),
    heldout_accuracy: heldout.accuracy(),
    train_loss: train.loss(),
    heldout_loss: heldout.loss(),
    train_samples: train.samples(),
    heldout_samples: heldout.samples(),
  }
}
