///|
/// Result of one training run.
pub struct TrainReport {
  initial_loss : Double
  final_loss : Double
  steps : Int32
}

///|
pub fn TrainReport::initial_loss(self : TrainReport) -> Double {
  self.initial_loss
}

///|
pub fn TrainReport::final_loss(self : TrainReport) -> Double {
  self.final_loss
}

///|
pub fn TrainReport::steps(self : TrainReport) -> Int32 {
  self.steps
}

///|
/// A compact regression task: `y = x W` with a fixed teacher matrix.
fn make_dataset(
  samples : Int32,
  in_features : Int32,
  out_features : Int32,
  seed : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let x = @tensor.randn([samples, in_features], seed~)
  let teacher = @tensor.randn([in_features, out_features], seed=seed + 1)
  (x, @ops.matmul(x, teacher))
}

///|
/// Trains a 2-layer MLP with SGD and reports the loss before and after training.
pub fn train_mlp(
  steps~ : Int32 = 60,
  batch_size~ : Int32 = 16,
  lr~ : Double = 0.05,
  seed~ : Int32 = 1,
) -> TrainReport raise @core.TorchError {
  let in_features = 16
  let hidden = 32
  let out_features = 4
  let (x, y) = make_dataset(batch_size, in_features, out_features, seed)
  let model = @nn.Sequential::new([
    @nn.Linear::new(in_features, hidden, seed=seed + 2),
    @nn.ReLU::new(),
    @nn.Linear::new(hidden, out_features, seed=seed + 3),
  ])
  let params = model.params()
  let opt = @optim.SGD::new(params, lr, momentum=0.9)
  let mut initial = 0.0
  let mut last = 0.0
  for step in 0..<steps {
    let pred = model.apply(x)
    let loss = @ops.mse_loss(pred, y)
    if step == 0 {
      initial = loss.data[0]
    }
    last = loss.data[0]
    opt.zero_grad()
    loss.backward()
    opt.step()
  }
  { initial_loss: initial, final_loss: last, steps, }
}

///|
test "mlp training reduces the loss" {
  let report = train_mlp()
  assert_true(report.steps() == 60)
  assert_true(report.initial_loss() > 0.0)
  assert_true(report.final_loss() < report.initial_loss() * 0.25)
}
