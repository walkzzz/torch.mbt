///|
/// Two features with a clear sign, so one epoch has something to learn.
fn sign_dataset(
  samples : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 5).to_double() / 6.0 - 0.4
    let b = (i % 3).to_double() / 7.0 - 0.2
    xs.push(a)
    xs.push(b)
    // Label by the sign of the sum, which the model can learn exactly.
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
/// The point of the loop is that it actually trains: loss down, accuracy up over a
/// handful of epochs on data a two-layer model can separate.
test "an epoch trains the model it is given" {
  let (inputs, targets) = sign_dataset(20)
  let model = @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed=760),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=761),
  ])
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let o : &@optim.Optimizer = optimizer
  let mut first_loss = 0.0
  let mut last = {
    loss: 0.0,
    accuracy: 0.0,
    batches: 0,
    samples: 0,
    skipped: 0,
    epoch: 0,
    grad_norm: 0.0,
  }
  for epoch in 0..<80 {
    last = train_epoch(m, o, inputs, targets, batch_size=5, seed=epoch, epoch~)
    if epoch == 0 {
      first_loss = last.loss()
    }
  }
  assert_true(last.loss() < first_loss)
  assert_true(last.accuracy() == 1.0)
  assert_eq(last.batches(), 4)
  assert_eq(last.samples(), 20)
  assert_eq(last.epoch(), 79)
}

///|
/// Batch bookkeeping is what a schedule keys on: `drop_last` drops the remainder,
/// and `samples` reports what was actually visited rather than what was offered.
test "batch counts follow drop_last and the batch size" {
  let (inputs, targets) = sign_dataset(10)
  let model = @nn.Linear::new(2, 2, seed=762)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let o : &@optim.Optimizer = optimizer
  let full = train_epoch(m, o, inputs, targets, batch_size=4)
  assert_eq(full.batches(), 3)
  assert_eq(full.samples(), 10)
  let dropped = train_epoch(m, o, inputs, targets, batch_size=4, drop_last=true)
  assert_eq(dropped.batches(), 2)
  assert_eq(dropped.samples(), 8)
  let one = train_epoch(m, o, inputs, targets, batch_size=64)
  assert_eq(one.batches(), 1)
  assert_eq(one.samples(), 10)
}

///|
/// Shuffling is seeded, so two runs of the same epoch visit the batches in the
/// same order and the report is reproducible.
test "a seeded epoch is reproducible" {
  let (inputs, targets) = sign_dataset(12)
  let a = @nn.Linear::new(2, 3, seed=763)
  let b = @nn.Linear::new(2, 3, seed=763)
  let am : &@nn.Module = a
  let bm : &@nn.Module = b
  let ao = @optim.SGD::new(am.parameters(), 0.2)
  let bo = @optim.SGD::new(bm.parameters(), 0.2)
  let first = train_epoch(
    am,
    (ao : &@optim.Optimizer),
    inputs,
    targets,
    batch_size=4,
    seed=7,
  )
  let second = train_epoch(
    bm,
    (bo : &@optim.Optimizer),
    inputs,
    targets,
    batch_size=4,
    seed=7,
  )
  assert_true(first.loss() == second.loss())
  assert_true(first.accuracy() == second.accuracy())
}

///|
/// Shape mistakes are refused before any parameter is touched.
test "layout mistakes are refused" {
  let (inputs, targets) = sign_dataset(8)
  let model = @nn.Linear::new(2, 2, seed=764)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let o : &@optim.Optimizer = optimizer
  let flat = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let mut raised = false
  ignore(train_epoch(m, o, flat, targets, batch_size=4)) catch {
    _ => raised = true
  }
  assert_true(raised)
  let short = @tensor.Tensor::from_data([0.0], [1], dtype=@core.DType::I32)
  let mut raised2 = false
  ignore(train_epoch(m, o, inputs, short, batch_size=4)) catch {
    _ => raised2 = true
  }
  assert_true(raised2)
}
