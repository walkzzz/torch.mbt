///|
/// S75: `ZeroGrads` promised "the step a zero gradient produces", and delivered
/// "no step at all".
///
/// The policy branch did the obvious-looking thing and called
/// `@tensor.zero_grads(params)` -- but that helper sets `grad = None` (it is the
/// per-batch reset, not a zero fill). Every optimiser treats `None` as "this
/// parameter did not take part in the batch" and skips it whole:
///
/// ```moonbit
/// match p.grad {
///   None => ()          // <- momentum is not decayed, weight decay is not applied
///   Some(g) => { ... }
/// }
/// ```
///
/// So with `momentum=0.9` the update after a zeroed batch was `0`, where a real zero
/// gradient gives `lr * 0.9 * v`; and with `weight_decay=0.1` the weight did not
/// shrink either, although a zero gradient plus L2 still pulls it toward zero. Adam
/// was worse: `steps` (and therefore the bias-correction index `t`) advanced while
/// the moments froze, so the *next* real step used a bias correction computed for a
/// step that never happened.
///
/// The fix is to zero the gradient *elements* -- leave `grad` a tensor whose values
/// happen to be zero -- so the step is the one a zero gradient really produces.
/// These tests are written against the documented behaviour, so they fail on 0.1.223.

///|
/// A `1 -> 1` layer with weight exactly `1.0`.
fn zero_grads_line(seed : Int32) -> @nn.Linear raise @core.TorchError {
  let layer = @nn.Linear::new(1, 1, bias=false, seed~)
  layer.weight().data[0] = 1.0
  layer
}

///|
/// One row of `0.5` against a zero target: `pred = 0.5`, `mse = 0.25`,
/// `dL/dpred = 2 * 0.5 = 1`, so `dL/dw = 1 * 0.5 = 0.5` exactly.
fn ordinary_mse() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let inputs = @tensor.Tensor::from_data([0.5], [1, 1])
  let targets = @tensor.Tensor::from_data([0.0], [1, 1])
  (inputs, targets)
}

///|
/// `1e39` saturates to `inf` on storage, so this batch's gradient is `inf` and the
/// policy has to decide something.
fn exploding_mse() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let inputs = @tensor.Tensor::from_data([1.0e39], [1, 1])
  let targets = @tensor.Tensor::from_data([0.0], [1, 1])
  (inputs, targets)
}

///|
/// With momentum, the step after a zeroed batch is `-lr * momentum * v`, not zero.
/// `v` after one batch is the batch gradient `0.5`, so `w` goes
/// `1 -> 0.5 -> 0.5 - lr * 0.9 * 0.5`; with `lr = 1` that is `0.05`.
test "a zeroed batch lets the momentum carry the weights" {
  let layer = zero_grads_line(21)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 1.0, momentum=0.9)
  let (x1, y1) = ordinary_mse()
  let (x2, y2) = exploding_mse()
  ignore(
    train_epoch_mse(
      layer,
      opt,
      x1,
      y1,
      batch_size=1,
      on_nonfinite=NonfiniteGrad::ZeroGrads,
    ),
  )
  assert_true((layer.weight().data[0] - 0.5).abs() < 1.0e-6)
  let report = train_epoch_mse(
    layer,
    opt,
    x2,
    y2,
    batch_size=1,
    on_nonfinite=NonfiniteGrad::ZeroGrads,
  )
  assert_eq(report.batches(), 1)
  assert_eq(report.skipped(), 0)
  // The momentum buffer from the real batch is spent here, not frozen.
  assert_true((layer.weight().data[0] - 0.05).abs() < 1.0e-6)
}

///|
/// The same batch under `SkipBatch` leaves the weight where the last real step put
/// it -- that is the difference the two options are supposed to have.
test "skipping the same batch freezes the weights instead" {
  let layer = zero_grads_line(22)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 1.0, momentum=0.9)
  let (x1, y1) = ordinary_mse()
  let (x2, y2) = exploding_mse()
  ignore(train_epoch_mse(layer, opt, x1, y1, batch_size=1))
  let report = train_epoch_mse(
    layer,
    opt,
    x2,
    y2,
    batch_size=1,
    on_nonfinite=NonfiniteGrad::SkipBatch,
  )
  assert_eq(report.batches(), 0)
  assert_eq(report.skipped(), 1)
  assert_true((layer.weight().data[0] - 0.5).abs() < 1.0e-6)
}

///|
/// A zero gradient plus L2 weight decay is still a step: `0 + wd * w` pulls the
/// weight toward zero. Dropping the gradient must not drop the decay with it.
test "weight decay still pulls a weight whose gradient was zeroed" {
  let layer = zero_grads_line(23)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 1.0, weight_decay=0.1)
  let (x1, y1) = ordinary_mse()
  let (x2, y2) = exploding_mse()
  ignore(train_epoch_mse(layer, opt, x1, y1, batch_size=1))
  // Decay is applied on the real step too: `1 - (0.5 + 0.1 * 1) = 0.4`.
  assert_true((layer.weight().data[0] - 0.4).abs() < 1.0e-6)
  ignore(
    train_epoch_mse(
      layer,
      opt,
      x2,
      y2,
      batch_size=1,
      on_nonfinite=NonfiniteGrad::ZeroGrads,
    ),
  )
  // A zero gradient plus L2 is `0 + 0.1 * 0.4 = 0.04`, so `0.4 - 0.04 = 0.36`.
  assert_true((layer.weight().data[0] - 0.36).abs() < 1.0e-6)
}

///|
/// Adam keeps two moments; a zeroed step decays them (`m *= beta1`, `v *= beta2`) and
/// still moves the weight, because `m` is not zero yet. Freezing the parameter the
/// way `None` does would leave the weight alone -- and would advance the step index
/// `t` anyway, which is the part that quietly corrupts the next real step.
test "an Adam step on a zeroed gradient decays the moments and moves the weight" {
  let layer = zero_grads_line(24)
  let as_module : &@nn.Module = layer
  let opt = @optim.Adam::new(as_module.parameters(), lr=0.1)
  let (x1, y1) = ordinary_mse()
  let (x2, y2) = exploding_mse()
  ignore(train_epoch_mse(layer, opt, x1, y1, batch_size=1))
  let after_real = layer.weight().data[0]
  let before_json = opt.state_json()
  ignore(
    train_epoch_mse(
      layer,
      opt,
      x2,
      y2,
      batch_size=1,
      on_nonfinite=NonfiniteGrad::ZeroGrads,
    ),
  )
  let after_zeroed = layer.weight().data[0]
  // The moments decayed from the real step, so the update is `lr * m_hat / denom`,
  // not zero: the weight keeps moving in the same direction.
  assert_true(after_zeroed < after_real)
  assert_true(after_real - after_zeroed > 1.0e-9)
  // And the state did change (the index advanced), which is worth knowing: the step
  // was taken even though the gradient was not usable.
  assert_true(opt.state_json() != before_json)
}
