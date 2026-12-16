///|
fn eval_dataset(
  samples : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 5).to_double() / 6.0 - 0.4
    let b = (i % 3).to_double() / 7.0 - 0.2
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
fn eval_model(seed : Int32) -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed~),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=seed + 1),
  ])
}

///|
/// A cheap fingerprint of every parameter's gradient: element count plus sum.
fn grad_fingerprint(model : &@nn.Module) -> String {
  let mut text = ""
  for p in model.parameters() {
    match p.grad {
      Some(g) => {
        let mut sum = 0.0
        for v in g {
          sum = sum + v
        }
        text = text + "\{g.length()}:\{sum};"
      }
      None => text = text + "none;"
    }
  }
  text
}

///|
/// A trained model is measured without being changed: same parameters, same
/// numbers on a second call, and no optimizer involved.
test "evaluate measures without training or mutating" {
  let (inputs, targets) = eval_dataset(20)
  let model = eval_model(710)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  ignore(fit(m, optimizer, inputs, targets, epochs=80, batch_size=5, seed=1))
  let before = @nn.save_parameters(m)
  let first = evaluate(m, inputs, targets, batch_size=5)
  let second = evaluate(m, inputs, targets, batch_size=5)
  assert_true(first.accuracy() == 1.0)
  assert_true(first.loss() < 0.2)
  assert_eq(first.samples(), 20)
  assert_eq(first.batches(), 4)
  assert_true(first.loss() == second.loss())
  assert_true(first.accuracy() == second.accuracy())
  assert_true(@nn.save_parameters(m) == before)
}

///|
/// The measurement covers every row, including a short tail batch.
test "evaluate visits every sample" {
  let (inputs, targets) = eval_dataset(11)
  let model = eval_model(711)
  let m : &@nn.Module = model
  let report = evaluate(m, inputs, targets, batch_size=4)
  assert_eq(report.batches(), 3)
  assert_eq(report.samples(), 11)
  let dropped = evaluate(m, inputs, targets, batch_size=4, drop_last=true)
  assert_eq(dropped.batches(), 2)
  assert_eq(dropped.samples(), 8)
}

///|
/// Evaluation must not record gradients: the parameters' grads are left exactly
/// as the training loop left them.
test "evaluate leaves gradients alone" {
  let (inputs, targets) = eval_dataset(8)
  let model = eval_model(712)
  let m : &@nn.Module = model
  let x = @ops.take_rows(inputs, [0, 1, 2, 3])
  let y = @ops.take_rows(targets, [0, 1, 2, 3])
  let loss = @ops.cross_entropy(m.forward(x), y)
  loss.backward()
  let before = grad_fingerprint(m)
  ignore(evaluate(m, inputs, targets, batch_size=4))
  let after = grad_fingerprint(m)
  assert_true(before == after)
}

///|
/// Shape and size mistakes are refused.
test "evaluate validates its inputs" {
  let (inputs, targets) = eval_dataset(6)
  let model = eval_model(713)
  let m : &@nn.Module = model
  let flat = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let mut raised = false
  ignore(evaluate(m, flat, targets, batch_size=3)) catch {
    _ => raised = true
  }
  assert_true(raised)
  let short = @tensor.Tensor::from_data([0.0], [1], dtype=@core.DType::I32)
  let mut raised2 = false
  ignore(evaluate(m, inputs, short, batch_size=3)) catch {
    _ => raised2 = true
  }
  assert_true(raised2)
  let mut raised3 = false
  ignore(evaluate(m, inputs, targets, batch_size=0)) catch {
    _ => raised3 = true
  }
  assert_true(raised3)
}
