///|
/// A mini-batch training loop assembled from the library's own pieces.
///
/// Every earlier example stepped on the whole dataset at once, which is the one
/// setting where shuffling, batching and per-batch loss accounting all collapse
/// into noise. This one keeps them apart: a linear classifier on synthetic
/// three-class data, trained with shuffled batches of 32, AdamW with decay
/// exempted on the bias, and the loss measured on the full dataset once per
/// epoch rather than accumulated from whatever the last batch happened to be.
///
/// That last distinction is the point. A batch loss is an estimate of the epoch
/// loss with variance proportional to the batch size; reporting it as the epoch
/// loss makes a training curve that moves for reasons unrelated to learning.
pub struct MinibatchReport {
  epochs : Int32
  samples : Int32
  batches_per_epoch : Int32
  loss_start : Double
  loss_end : Double
  accuracy_start : Double
  accuracy_end : Double
  order_advances : Int32
}

///|
pub fn MinibatchReport::epochs(self : MinibatchReport) -> Int32 {
  self.epochs
}

///|
pub fn MinibatchReport::samples(self : MinibatchReport) -> Int32 {
  self.samples
}

///|
pub fn MinibatchReport::batches_per_epoch(self : MinibatchReport) -> Int32 {
  self.batches_per_epoch
}

///|
pub fn MinibatchReport::loss_start(self : MinibatchReport) -> Double {
  self.loss_start
}

///|
pub fn MinibatchReport::loss_end(self : MinibatchReport) -> Double {
  self.loss_end
}

///|
pub fn MinibatchReport::accuracy_start(self : MinibatchReport) -> Double {
  self.accuracy_start
}

///|
pub fn MinibatchReport::accuracy_end(self : MinibatchReport) -> Double {
  self.accuracy_end
}

///|
/// How many epochs opened with a different first batch than the one before it.
pub fn MinibatchReport::order_advances(self : MinibatchReport) -> Int32 {
  self.order_advances
}

///|
fn row_argmax(t : @tensor.Tensor) -> Array[Int32] {
  let rows = t.shape[0]
  let cols = t.shape[1]
  let out : Array[Int32] = []
  for r in 0..<rows {
    let mut best = 0
    let mut best_v = t.data[r * cols]
    for c in 1..<cols {
      let v = t.data[r * cols + c]
      if v > best_v {
        best_v = v
        best = c
      }
    }
    out.push(best)
  }
  out
}

///|
fn batch_accuracy(pred : Array[Int32], target : @tensor.Tensor) -> Double {
  let mut hits = 0
  for i in 0..<pred.length() {
    if pred[i] == target.data[i].to_int() {
      hits = hits + 1
    }
  }
  if pred.length() == 0 {
    0.0
  } else {
    hits.to_double() / pred.length().to_double()
  }
}

///|
/// Trains a 6 -> 3 linear classifier with shuffled mini-batches.
pub fn minibatch_training(
  epochs~ : Int32 = 8,
  samples~ : Int32 = 192,
  batch_size~ : Int32 = 32,
) -> MinibatchReport raise @core.TorchError {
  let features = 6
  let classes = 3
  let x = @tensor.randn([samples, features], seed=101)
  let teacher = @tensor.randn([features, classes], seed=102)
  let teacher_logits = @ops.matmul(x, teacher)
  let labels = row_argmax(teacher_logits)
  let label_values : Array[Double] = []
  for l in labels {
    label_values.push(l.to_double())
  }
  let y = @tensor.Tensor::from_data(label_values, [samples])
  let model = @nn.Linear::new(features, classes, seed=103)
  let params = (model : &@nn.Module).parameters()
  let opt = @optim.adamw(params, lr=0.05, weight_decay=0.1, exempt_rank=1)
  let per_epoch = @train.batches_per_epoch(samples, batch_size~)
  let evaluate = () => {
    let logits = model.apply(x)
    let loss = @ops.cross_entropy(logits, y).sum_all()
    let acc = batch_accuracy(row_argmax(logits), y)
    (loss, acc)
  }
  let (loss_start, accuracy_start) = evaluate()
  let mut loss_end = loss_start
  let mut accuracy_end = accuracy_start
  let mut order_advances = 0
  let mut previous_first : Array[Int32] = []
  for epoch in 0..<epochs {
    let batches = @train.epoch_batches(samples, batch_size~, seed=epoch)
    if epoch > 0 && batches.length() > 0 && batches[0] != previous_first {
      order_advances = order_advances + 1
    }
    if batches.length() > 0 {
      previous_first = batches[0]
    }
    for batch in batches {
      let xb = @ops.take_rows(x, batch)
      let yb = @ops.take_rows(y.reshape([samples, 1]), batch).reshape([
        batch.length(),
      ])
      let loss = @ops.cross_entropy(model.apply(xb), yb)
      opt.zero_grad()
      loss.backward()
      opt.step()
    }
    let (epoch_loss, epoch_acc) = evaluate()
    loss_end = epoch_loss
    accuracy_end = epoch_acc
  }
  {
    epochs,
    samples,
    batches_per_epoch: per_epoch,
    loss_start,
    loss_end,
    accuracy_start,
    accuracy_end,
    order_advances,
  }
}

///|
test "shuffled mini-batches train a linear classifier" {
  let report = minibatch_training()
  assert_eq(report.samples(), 192)
  assert_eq(report.epochs(), 8)
  assert_eq(report.batches_per_epoch(), 6)
  // Six batches of 32 cover 192 samples exactly, so nothing is dropped and every
  // sample contributes to every epoch.
  assert_true(report.loss_end() < report.loss_start() * 0.5)
  assert_true(report.accuracy_end() >= 0.9)
  assert_true(report.accuracy_end() > report.accuracy_start())
  assert_true(report.order_advances() >= 6)
}

///|
test "a short batch size changes the batch count but still converges" {
  let report = minibatch_training(epochs=4, samples=100, batch_size=25)
  assert_eq(report.batches_per_epoch(), 4)
  assert_true(report.loss_end() < report.loss_start())
}
