///|
/// Trains a small CNN end to end.
///
/// The existing CNN example only ran inference, and a network that has never been
/// trained says nothing about whether `conv2d`'s backward pass, the pooling
/// window's gradient routing and the flatten into a linear head actually fit
/// together. Each of those is covered by a gradient check in isolation; what is
/// not covered is the composition, where a transposed weight or a mishandled
/// stride shows up as a model that trains slower than it should rather than as a
/// failed assertion.
///
/// The task is deliberately trivial -- classify 8x8 noise by the sign of its mean
/// pixel value -- so that success means the plumbing works, not that the task is
/// easy. A mean over the image is exactly what a 3x3 convolution with a constant
/// kernel followed by global pooling computes, and a linear head can read it off
/// the pooled feature.
pub struct CnnTrainReport {
  epochs : Int32
  samples : Int32
  loss_start : Double
  loss_end : Double
  accuracy_start : Double
  accuracy_end : Double
}

///|
pub fn CnnTrainReport::epochs(self : CnnTrainReport) -> Int32 {
  self.epochs
}

///|
pub fn CnnTrainReport::samples(self : CnnTrainReport) -> Int32 {
  self.samples
}

///|
pub fn CnnTrainReport::loss_start(self : CnnTrainReport) -> Double {
  self.loss_start
}

///|
pub fn CnnTrainReport::loss_end(self : CnnTrainReport) -> Double {
  self.loss_end
}

///|
pub fn CnnTrainReport::accuracy_start(self : CnnTrainReport) -> Double {
  self.accuracy_start
}

///|
pub fn CnnTrainReport::accuracy_end(self : CnnTrainReport) -> Double {
  self.accuracy_end
}

///|
fn binary_accuracy(logits : @tensor.Tensor, labels : @tensor.Tensor) -> Double {
  let rows = logits.shape[0]
  let cols = logits.shape[1]
  let mut hits = 0
  for r in 0..<rows {
    let cls = if logits.data[r * cols] > logits.data[r * cols + 1] {
      0
    } else {
      1
    }
    if cls == labels.data[r].to_int() {
      hits = hits + 1
    }
  }
  if rows == 0 {
    0.0
  } else {
    hits.to_double() / rows.to_double()
  }
}

///|
/// conv2d(1->4, 3x3, pad 1) -> relu -> max_pool2d(2) -> flatten -> linear(64->2),
/// trained with cross-entropy.
pub fn cnn_training(
  epochs~ : Int32 = 25,
) -> CnnTrainReport raise @core.TorchError {
  let samples = 64
  let images = @tensor.randn([samples, 1, 8, 8], seed=201)
  let label_values : Array[Double] = []
  for i in 0..<samples {
    let mut total = 0.0
    for c in 0..<64 {
      total = total + images.data[i * 64 + c]
    }
    label_values.push(if total > 0.0 { 1.0 } else { 0.0 })
  }
  let labels = @tensor.Tensor::from_data(label_values, [samples])
  let conv = @nn.Conv2d::new(1, 4, 3, padding=1, seed=202)
  let head = @nn.Linear::new(4 * 4 * 4, 2, seed=203)
  let params = (conv : &@nn.Module).parameters()
  for p in (head : &@nn.Module).parameters() {
    params.push(p)
  }
  let opt = @optim.adamw(params, lr=0.05, weight_decay=0.0, exempt_rank=1)
  let forward = () => {
    let pooled = @ops.max_pool2d(@ops.relu(conv.apply(images)), 2, stride=2)
    let flat = pooled.reshape([samples, 4 * 4 * 4])
    head.apply(flat)
  }
  let loss_of = () => @ops.cross_entropy(forward(), labels).sum_all()
  let loss_start = loss_of()
  let accuracy_start = binary_accuracy(forward(), labels)
  let mut loss_end = loss_start
  let mut accuracy_end = accuracy_start
  for _ in 0..<epochs {
    let loss = @ops.cross_entropy(forward(), labels)
    opt.zero_grad()
    loss.backward()
    opt.step()
    loss_end = loss_of()
    accuracy_end = binary_accuracy(forward(), labels)
  }
  { epochs, samples, loss_start, loss_end, accuracy_start, accuracy_end, }
}

///|
test "cnn training reduces loss and beats chance" {
  let report = cnn_training()
  assert_eq(report.epochs(), 25)
  assert_eq(report.samples(), 64)
  assert_true(report.loss_end() < report.loss_start() * 0.25)
  assert_true(report.accuracy_end() > 0.9)
}

///|
test "cnn training is reproducible" {
  let a = cnn_training(epochs=3)
  let b = cnn_training(epochs=3)
  assert_eq(a.loss_end(), b.loss_end())
  assert_eq(a.accuracy_end(), b.accuracy_end())
}
