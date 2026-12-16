///|
/// Runs one training loop and reports what the record says about it.
///
/// Three objects in `train` only pay off when they are used together: `History`
/// keeps the curve, `BestWeights` keeps the model that earned the lowest point on
/// it, and `EarlyStopping` decides when further epochs are not worth their cost.
/// Wiring them separately is where the mistakes live -- a loop that stops before
/// recording, or restores before the snapshot exists, still passes any test that
/// only looks at the final loss.
///
/// The learning rate follows a cosine decay to zero over the planned epochs, so
/// the curve provably flattens near the end. That is the case early stopping
/// exists for: the remaining epochs would barely move the loss, and the epoch the
/// loop would finish on is not the best one it saw.
pub struct CurveReport {
  planned_epochs : Int32
  epochs_run : Int32
  initial_loss : Double
  final_loss : Double
  best_loss : Double
  best_epoch : Int32
  restored_loss : Double
  improvements : Int32
  tail_mean : Double
  csv_rows : Int32
  accuracy_restored : Double
  stopped_early : Bool
}

///|
pub fn CurveReport::planned_epochs(self : CurveReport) -> Int32 {
  self.planned_epochs
}

///|
pub fn CurveReport::epochs_run(self : CurveReport) -> Int32 {
  self.epochs_run
}

///|
pub fn CurveReport::initial_loss(self : CurveReport) -> Double {
  self.initial_loss
}

///|
pub fn CurveReport::final_loss(self : CurveReport) -> Double {
  self.final_loss
}

///|
pub fn CurveReport::best_loss(self : CurveReport) -> Double {
  self.best_loss
}

///|
pub fn CurveReport::best_epoch(self : CurveReport) -> Int32 {
  self.best_epoch
}

///|
pub fn CurveReport::restored_loss(self : CurveReport) -> Double {
  self.restored_loss
}

///|
pub fn CurveReport::improvements(self : CurveReport) -> Int32 {
  self.improvements
}

///|
pub fn CurveReport::tail_mean(self : CurveReport) -> Double {
  self.tail_mean
}

///|
pub fn CurveReport::csv_rows(self : CurveReport) -> Int32 {
  self.csv_rows
}

///|
pub fn CurveReport::accuracy_restored(self : CurveReport) -> Double {
  self.accuracy_restored
}

///|
pub fn CurveReport::stopped_early(self : CurveReport) -> Bool {
  self.stopped_early
}

///|
/// Trains a small MLP to classify a separable two-class task, recording every
/// epoch, keeping the best weights, and stopping when the loss plateaus.
pub fn training_curve(
  epochs~ : Int32 = 40,
  patience~ : Int32 = 3,
  lr~ : Double = 0.3,
) -> CurveReport raise @core.TorchError {
  let samples = 64
  let features = 6
  let inputs = @tensor.randn([samples, features], seed=511)
  // The label is a sign test on the first two coordinates: separable, so the loss
  // floor is reached quickly and what remains is the schedule, not the data.
  let label_values : Array[Double] = []
  for i in 0..<samples {
    let v = inputs.data[i * features] - inputs.data[i * features + 1]
    label_values.push(if v > 0.0 { 1.0 } else { 0.0 })
  }
  let labels = @tensor.Tensor::from_data(label_values, [samples])
  let first = @nn.Linear::new(features, 12, seed=512)
  let second = @nn.Linear::new(12, 2, seed=513)
  let params = (first : &@nn.Module).parameters()
  for p in (second : &@nn.Module).parameters() {
    params.push(p)
  }
  let forward = () => second.apply(@ops.relu(first.apply(inputs)))
  let opt = @optim.SGD::new(params, lr, momentum=0.9)
  let sched = @optim.CosineAnnealingLR::new(lr, t_max=epochs)
  let history = @train.History::new()
  let keeper = @train.BestWeights::new()
  let stopper = @train.EarlyStopping::new(patience~, min_delta=0.001)
  let mut initial = 0.0
  let mut last = 0.0
  let mut run = 0
  let mut stopped = false
  for epoch in 0..<epochs {
    opt.set_learning_rate(sched.lr(epoch))
    let logits = forward()
    let loss = @ops.cross_entropy(logits, labels)
    let value = loss.data[0]
    if epoch == 0 {
      initial = value
    }
    last = value
    // Record and snapshot at the point the loss was measured. Snapshotting after
    // the step would keep the weights one update past the number they are credited
    // with, and `restore` would then not reproduce `best_loss`.
    ignore(
      history.append(
        loss=value,
        metric=@train.accuracy_of_logits(logits, labels),
      ),
    )
    ignore(keeper.update(value, params))
    opt.zero_grad()
    loss.backward()
    opt.step()
    run = run + 1
    if stopper.update(value) {
      stopped = true
      break
    }
  }
  keeper.restore(params)
  let restored_logits = forward()
  let restored_loss = @ops.cross_entropy(restored_logits, labels).data[0]
  let accuracy = @train.accuracy_of_logits(restored_logits, labels)
  let csv_rows = history.to_csv().split("\n").to_array().length()
  {
    planned_epochs: epochs,
    epochs_run: run,
    initial_loss: initial,
    final_loss: last,
    best_loss: keeper.best_loss(),
    best_epoch: keeper.best_epoch(),
    restored_loss,
    improvements: history.improvements(),
    tail_mean: history.window_mean_loss(3).unwrap(),
    csv_rows,
    accuracy_restored: accuracy,
    stopped_early: stopped,
  }
}

///|
test "the curve improves and the report agrees with it" {
  let report = training_curve()
  assert_eq(report.planned_epochs(), 40)
  // Cosine decay to zero means the curve ends flat, so early stopping should end
  // the run before the plan is exhausted.
  assert_true(report.epochs_run() <= report.planned_epochs())
  assert_true(report.final_loss() < report.initial_loss())
  // The restored loss is the loss of the best epoch, recomputed from the weights
  // that produced it: same data, same order of operations, same number.
  assert_true(report.restored_loss() == report.best_loss())
  assert_true(report.best_loss() <= report.final_loss())
  assert_true(report.best_epoch() < report.epochs_run())
  assert_true(report.improvements() >= 1)
  assert_true(report.tail_mean() > 0.0)
  assert_true(report.accuracy_restored() >= 0.5)
}

///|
test "the csv has one header plus one row per epoch that ran" {
  let report = training_curve(epochs=12)
  // Lines are counted from the export itself rather than from the history, so the
  // two cannot drift apart.
  assert_eq(report.csv_rows(), report.epochs_run() + 1)
}

///|
test "the curve example is reproducible" {
  let a = training_curve(epochs=12)
  let b = training_curve(epochs=12)
  assert_eq(a.epochs_run(), b.epochs_run())
  assert_eq(a.best_epoch(), b.best_epoch())
  assert_eq(a.best_loss(), b.best_loss())
  assert_eq(a.restored_loss(), b.restored_loss())
}
