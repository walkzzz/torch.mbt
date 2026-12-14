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
/// A training run whose learning rate was driven by a schedule, together with
/// the first and last rate actually used.
pub struct ScheduleReport {
  run : TrainReport
  first_lr : Double
  last_lr : Double
}

///|
pub fn ScheduleReport::run(self : ScheduleReport) -> TrainReport {
  self.run
}

///|
pub fn ScheduleReport::initial_loss(self : ScheduleReport) -> Double {
  self.run.initial_loss
}

///|
pub fn ScheduleReport::final_loss(self : ScheduleReport) -> Double {
  self.run.final_loss
}

///|
pub fn ScheduleReport::first_lr(self : ScheduleReport) -> Double {
  self.first_lr
}

///|
pub fn ScheduleReport::last_lr(self : ScheduleReport) -> Double {
  self.last_lr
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
/// The two affine layers of the demo MLP, kept separately so tests can read their
/// weights and check that the graph path reproduces the eager path.
fn make_layers(
  in_features : Int32,
  hidden : Int32,
  out_features : Int32,
  seed : Int32,
) -> (@nn.Linear, @nn.Linear) raise @core.TorchError {
  (
    @nn.Linear::new(in_features, hidden, seed=seed + 2),
    @nn.Linear::new(hidden, out_features, seed=seed + 3),
  )
}

///|
/// Builds the 2-layer MLP used by both training demos.
fn make_model(
  in_features : Int32,
  hidden : Int32,
  out_features : Int32,
  seed : Int32,
) -> @nn.Sequential raise @core.TorchError {
  let (first, second) = make_layers(in_features, hidden, out_features, seed)
  @nn.Sequential::new([first, @nn.ReLU::new(), second])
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
  let model = make_model(in_features, hidden, out_features, seed)
  let opt = @optim.SGD::new(model.params(), lr, momentum=0.9)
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
/// Same model and data, but the learning rate follows `CosineAnnealingLR` from
/// `lr` at the first step down to `min_lr` at the last: the scheduler is a pure
/// object, the loop pushes it into the optimizer each step.
pub fn train_mlp_cosine(
  steps~ : Int32 = 60,
  batch_size~ : Int32 = 16,
  lr~ : Double = 0.05,
  min_lr~ : Double = 0.002,
  seed~ : Int32 = 1,
) -> ScheduleReport raise @core.TorchError {
  let in_features = 16
  let hidden = 32
  let out_features = 4
  let (x, y) = make_dataset(batch_size, in_features, out_features, seed)
  let model = make_model(in_features, hidden, out_features, seed)
  let opt = @optim.SGD::new(model.params(), lr, momentum=0.9)
  let sched = @optim.CosineAnnealingLR::new(lr, t_max=steps, min_lr~)
  let mut initial = 0.0
  let mut last = 0.0
  let mut first_lr = 0.0
  let mut last_lr = 0.0
  for step in 0..<steps {
    let cur_lr = sched.lr(step)
    opt.set_learning_rate(cur_lr)
    if step == 0 {
      first_lr = cur_lr
    }
    last_lr = cur_lr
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
  {
    run: { initial_loss: initial, final_loss: last, steps, },
    first_lr,
    last_lr,
  }
}

///|
test "mlp training reduces the loss" {
  let report = train_mlp()
  assert_true(report.steps() == 60)
  assert_true(report.initial_loss() > 0.0)
  assert_true(report.final_loss() < report.initial_loss() * 0.25)
}

///|
test "cosine schedule anneals the rate and still converges" {
  let report = train_mlp_cosine(steps=40, lr=0.05, min_lr=0.002)
  // The first rate is the base rate; over `steps` iterations the last one is
  // already on the floor (the very last step lands one step short of `t_max`).
  assert_true((report.first_lr() - 0.05).abs() < 1.0e-12)
  assert_true(report.last_lr() < 0.003)
  // Annealing by 25x over 40 steps must not prevent convergence.
  assert_true(report.final_loss() < report.initial_loss() * 0.25)
}

///|
/// A separable `classes`-way dataset in `in_features` dimensions: each sample is
/// one class prototype plus noise. The prototypes are random, so a model has to
/// learn a real decision boundary instead of memorising labels.
fn make_classification_dataset(
  samples : Int32,
  in_features : Int32,
  classes : Int32,
  seed : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let prototypes = @tensor.randn([classes, in_features], seed~)
  let noise = @tensor.randn([samples, in_features], seed=seed + 1)
  let x = @tensor.zeros([samples, in_features])
  let labels = Array::make(samples, 0.0)
  for i in 0..<samples {
    let cls = i % classes
    labels[i] = cls.to_double()
    for j in 0..<in_features {
      let v = 0.2 * prototypes.data[cls * in_features + j] +
        noise.data[i * in_features + j]
      x.data[i * in_features + j] = x.dtype.cast_value(v)
    }
  }
  (x, @tensor.Tensor::from_data(labels, [samples], dtype=@core.I32))
}

///|
/// The MNIST-shaped acceptance model: 784 -> 128 -> 10, cross-entropy loss,
/// SGD with momentum on a synthetic 10-class dataset.
pub fn train_mlp_mnist(
  steps~ : Int32 = 30,
  batch_size~ : Int32 = 64,
  lr~ : Double = 0.05,
  seed~ : Int32 = 21,
) -> TrainReport raise @core.TorchError {
  let in_features = 784
  let hidden = 128
  let out_features = 10
  let (x, labels) = make_classification_dataset(
    batch_size, in_features, out_features, seed,
  )
  let model = make_model(in_features, hidden, out_features, seed)
  let opt = @optim.SGD::new(model.params(), lr, momentum=0.9)
  let mut initial = 0.0
  let mut last = 0.0
  for step in 0..<steps {
    let logits = model.apply(x)
    let loss = @ops.cross_entropy(logits, labels)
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
test "mnist-shaped mlp trains down on a separable task" {
  let report = train_mlp_mnist(steps=20, batch_size=32, lr=0.05, seed=5)
  assert_true(report.steps() == 20)
  // ln(10) = 2.303 is the uniform-guess loss; a working run must fall below it.
  assert_true(report.initial_loss() < 4.0)
  assert_true(report.final_loss() < 2.0)
  assert_true(report.final_loss() < report.initial_loss() * 0.5)
}
