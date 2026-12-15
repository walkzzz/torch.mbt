///|
/// A binary classification demo on top of `bce_with_logits_loss`.
///
/// The unit tests pin the loss and its gradient against closed forms, but a
/// closed form shared by the implementation and the test would not catch a sign
/// error. Training is the check that cannot be fooled: a wrong gradient still
/// produces the right number at the starting point and then fails to descend.

///|
/// Outcome of the binary classification run.
pub struct BinaryReport {
  initial_loss : Double
  final_loss : Double
  initial_accuracy : Double
  final_accuracy : Double
  steps : Int32
}

///|
pub fn BinaryReport::initial_loss(self : BinaryReport) -> Double {
  self.initial_loss
}

///|
pub fn BinaryReport::final_loss(self : BinaryReport) -> Double {
  self.final_loss
}

///|
pub fn BinaryReport::initial_accuracy(self : BinaryReport) -> Double {
  self.initial_accuracy
}

///|
pub fn BinaryReport::final_accuracy(self : BinaryReport) -> Double {
  self.final_accuracy
}

///|
pub fn BinaryReport::steps(self : BinaryReport) -> Int32 {
  self.steps
}

///|
/// Labels a batch by the sign of a fixed teacher projection, so the task is
/// separable by construction and any failure to converge is the model's.
fn binary_dataset(
  samples : Int32,
  features : Int32,
  seed : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let x = @tensor.randn([samples, features], seed~)
  let teacher = @tensor.randn([features, 1], seed=seed + 1)
  let scores = @ops.matmul(x, teacher)
  let labels : Array[Double] = []
  for v in scores.data {
    labels.push(if v > 0.0 { 1.0 } else { 0.0 })
  }
  (x, @tensor.Tensor::from_data(labels, [samples, 1]))
}

///|
fn threshold_accuracy(
  logits : @tensor.Tensor,
  labels : @tensor.Tensor,
) -> Double {
  let mut hits = 0
  for i in 0..<labels.numel() {
    let predicted = if logits.data[i] > 0.0 { 1.0 } else { 0.0 }
    if predicted == labels.data[i] {
      hits = hits + 1
    }
  }
  hits.to_double() / labels.numel().to_double()
}

///|
/// Trains a small MLP with Adam on the logits form of binary cross entropy.
pub fn train_binary(
  steps~ : Int32 = 60,
  samples~ : Int32 = 64,
  features~ : Int32 = 8,
  lr~ : Double = 0.05,
  seed~ : Int32 = 71,
) -> BinaryReport raise @core.TorchError {
  let (x, y) = binary_dataset(samples, features, seed)
  let model = @nn.Sequential::new([
    @nn.Linear::new(features, 16, seed=seed + 2),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 1, seed=seed + 3),
  ])
  let opt = @optim.Adam::new(model.params(), lr~)
  let mut initial_loss = 0.0
  let mut initial_accuracy = 0.0
  for step in 0..<steps {
    let logits = model.apply(x)
    let loss = @ops.bce_with_logits_loss(logits, y)
    if step == 0 {
      initial_loss = loss.data[0]
      initial_accuracy = threshold_accuracy(logits, y)
    }
    opt.zero_grad()
    loss.backward()
    opt.step()
  }
  let final_logits = model.apply(x)
  {
    initial_loss,
    final_loss: @ops.bce_with_logits_loss(final_logits, y).data[0],
    initial_accuracy,
    final_accuracy: threshold_accuracy(final_logits, y),
    steps,
  }
}
