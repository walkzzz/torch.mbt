///|
/// Ten samples in two clusters, so one logical batch of ten is a real step and a
/// ragged split (4 + 4 + 2) is possible.
fn accum_dataset() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<10 {
    let a = (i % 5).to_double() / 5.0 - 0.4
    let b = if i < 5 { -0.3 } else { 0.3 }
    xs.push(a)
    xs.push(b)
    ys.push(if b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [10, 2])
  let targets = @tensor.Tensor::from_data(ys, [10], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
fn accum_model(seed : Int32) -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(2, 6, seed~),
    @nn.ReLU::new(),
    @nn.Linear::new(6, 2, seed=seed + 1),
  ])
}

///|
/// Largest absolute difference between two parameter lists, so a claim of
/// "identical up to rounding" is one number rather than a vibe.
fn accum_param_gap(
  a : Array[@tensor.Tensor],
  b : Array[@tensor.Tensor],
) -> Double {
  if a.length() != b.length() {
    return 1.0e9
  }
  let mut worst = 0.0
  for i, p in a {
    let q = b[i]
    if p.numel() != q.numel() {
      return 1.0e9
    }
    for j, v in p.data {
      let d = (v - q.data[j]).abs()
      if d > worst {
        worst = d
      }
    }
  }
  worst
}

///|
/// The promise of accumulation: a batch of ten forwarded as 4 + 4 + 2 lands on
/// the same parameters as a batch of ten forwarded at once. If the short tail
/// were weighted like a full slice, the two would part company here.
test "accumulation matches one forward pass" {
  let (inputs, targets) = accum_dataset()
  let once = accum_model(4100)
  let sliced = accum_model(4100)
  let m_once : &@nn.Module = once
  let m_sliced : &@nn.Module = sliced
  let opt_once : &@optim.Optimizer = @optim.SGD::new(m_once.parameters(), 0.5)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(
    m_sliced.parameters(),
    0.5,
  )
  let whole = train_epoch(
    m_once,
    opt_once,
    inputs,
    targets,
    batch_size=10,
    seed=7,
  )
  let split = train_epoch_accum(
    m_sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size=10,
    micro_batch=4,
    seed=7,
  )
  assert_eq(whole.batches(), 1)
  assert_eq(split.batches(), 1)
  assert_eq(split.slices(), 3)
  assert_eq(whole.samples(), 10)
  assert_eq(split.samples(), 10)
  // f32 storage: three slice means summed vs one mean over ten rows differ in
  // the last bit of the mantissa, not in the arithmetic.
  assert_true((whole.loss() - split.loss()).abs() < 1.0e-6)
  assert_eq(whole.accuracy(), split.accuracy())
  assert_true((whole.grad_norm() - split.grad_norm()).abs() < 1.0e-6)
  let gap = accum_param_gap(m_once.parameters(), m_sliced.parameters())
  assert_true(gap < 1.0e-6)
}

///|
/// `micro_batch == batch_size` is the degenerate case: it must reproduce
/// `train_epoch` exactly, not merely closely, because there is nothing to
/// accumulate and nothing to scale.
test "one slice per batch is train_epoch" {
  let (inputs, targets) = accum_dataset()
  let plain = accum_model(4200)
  let same = accum_model(4200)
  let m_plain : &@nn.Module = plain
  let m_same : &@nn.Module = same
  let opt_plain : &@optim.Optimizer = @optim.SGD::new(
    m_plain.parameters(),
    0.25,
  )
  let opt_same : &@optim.Optimizer = @optim.SGD::new(m_same.parameters(), 0.25)
  let whole = train_epoch(m_plain, opt_plain, inputs, targets, batch_size=5)
  let split = train_epoch_accum(
    m_same,
    opt_same,
    inputs,
    targets,
    batch_size=5,
    micro_batch=5,
  )
  assert_eq(whole.batches(), 2)
  assert_eq(split.batches(), 2)
  assert_eq(split.slices(), 2)
  assert_eq(whole.loss(), split.loss())
  assert_eq(whole.accuracy(), split.accuracy())
  let gap = accum_param_gap(m_plain.parameters(), m_same.parameters())
  assert_true(gap == 0.0)
}

///|
/// A whole run, not one step: five epochs through the sliced driver have to
/// produce the same curve as five epochs through the plain one. This is what
/// makes the driver safe to swap in for a memory-constrained run.
test "fit_accum draws the same curve as fit" {
  let (inputs, targets) = accum_dataset()
  let plain = accum_model(4300)
  let sliced = accum_model(4300)
  let m_plain : &@nn.Module = plain
  let m_sliced : &@nn.Module = sliced
  let opt_plain : &@optim.Optimizer = @optim.SGD::new(m_plain.parameters(), 0.4)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(
    m_sliced.parameters(),
    0.4,
  )
  let a = fit(
    m_plain,
    opt_plain,
    inputs,
    targets,
    epochs=5,
    batch_size=4,
    seed=21,
  )
  let b = fit_accum(
    m_sliced,
    opt_sliced,
    inputs,
    targets,
    epochs=5,
    batch_size=4,
    micro_batch=3,
    seed=21,
  )
  assert_eq(a.length(), 5)
  assert_eq(b.length(), 5)
  for i in 0..<5 {
    assert_true((a.loss_at(i) - b.loss_at(i)).abs() < 1.0e-6)
  }
  // The curve still has to be a curve: the run is learning, not just agreeing.
  assert_true(b.loss_at(4) < b.loss_at(0))
  // And it continues an existing curve rather than restarting the numbering.
  let rest = fit_accum(
    m_sliced,
    opt_sliced,
    inputs,
    targets,
    epochs=2,
    batch_size=4,
    micro_batch=3,
    seed=21,
    history=b,
  )
  assert_eq(rest.length(), 7)
  assert_eq(rest.epoch_at(6), 6)
}

///|
/// Clipping happens once per logical batch, on the accumulated gradient -- a
/// caller that clips per micro-batch would be clipping eight times the intended
/// number and shrinking the step. With the norm pinned below a threshold the
/// accumulator must therefore land where clipping is a no-op.
test "clip_norm applies to the accumulated gradient" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(4400)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let report = train_epoch_accum(
    m,
    optimizer,
    inputs,
    targets,
    batch_size=10,
    micro_batch=4,
    seed=1,
    clip_norm=1.0e6,
  )
  assert_eq(report.batches(), 1)
  // The measured norm is reported unclipped, so it says what the step was
  // actually up against.
  assert_true(report.grad_norm() > 0.0)
  assert_true(report.grad_norm() < 1.0e6)
}

///|
/// The arguments that cannot mean anything are refused rather than silently
/// reinterpreted: a zero slice would divide by zero, and a slice larger than the
/// batch is a request to forward more than the caller asked for.
test "accumulation rejects impossible slices" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(4500)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let zeroed = try {
    ignore(
      train_epoch_accum(
        m,
        optimizer,
        inputs,
        targets,
        batch_size=4,
        micro_batch=0,
      ),
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(zeroed)
  let oversized = try {
    ignore(
      train_epoch_accum(
        m,
        optimizer,
        inputs,
        targets,
        batch_size=4,
        micro_batch=8,
      ),
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(oversized)
  let flat = try {
    ignore(
      train_epoch_accum(
        m,
        optimizer,
        inputs.reshape([20]),
        targets.reshape([10]),
        batch_size=4,
        micro_batch=2,
      ),
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(flat)
}

///|
/// A two-in, two-out linear target: small enough to step in a millisecond, shaped
/// so mean squared error has more than one column to average over.
fn accum_regression_data() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<10 {
    let a = (i % 5).to_double() / 5.0 - 0.4
    let b = (i % 3).to_double() / 3.0 - 0.3
    xs.push(a)
    xs.push(b)
    ys.push(2.0 * a - 1.5 * b + 0.25)
    ys.push(-a + 0.5 * b - 0.1)
  }
  let inputs = @tensor.Tensor::from_data(xs, [10, 2])
  let targets = @tensor.Tensor::from_data(ys, [10, 2])
  (inputs, targets)
}

///|
/// The regression driver accumulates the same way: 10 rows as 4 + 4 + 2 lands on
/// the parameters a single mean-squared-error step over 10 rows lands on.
test "mse accumulation matches one forward pass" {
  let (inputs, targets) = accum_regression_data()
  let once = @nn.Linear::new(2, 2, seed=5100)
  let sliced = @nn.Linear::new(2, 2, seed=5100)
  let m_once : &@nn.Module = once
  let m_sliced : &@nn.Module = sliced
  let opt_once : &@optim.Optimizer = @optim.SGD::new(m_once.parameters(), 0.5)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(
    m_sliced.parameters(),
    0.5,
  )
  let whole = train_epoch_mse(
    m_once,
    opt_once,
    inputs,
    targets,
    batch_size=10,
    seed=3,
  )
  let split = train_epoch_mse_accum(
    m_sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size=10,
    micro_batch=4,
    seed=3,
  )
  assert_eq(whole.batches(), 1)
  assert_eq(split.batches(), 1)
  assert_eq(split.slices(), 3)
  assert_true((whole.loss() - split.loss()).abs() < 1.0e-6)
  assert_true((whole.grad_norm() - split.grad_norm()).abs() < 1.0e-6)
  let gap = accum_param_gap(m_once.parameters(), m_sliced.parameters())
  assert_true(gap < 1.0e-6)
  // And the shim back to the unsliced report really is the same numbers.
  let as_epoch = split.to_regression_epoch()
  assert_eq(as_epoch.loss(), split.loss())
  assert_eq(as_epoch.samples(), 10)
}

///|
/// The whole-batch slice size is the same computation, so the MSE path has to
/// agree exactly rather than closely.
test "whole-size mse slices are exact" {
  let (inputs, targets) = accum_regression_data()
  let once = @nn.Linear::new(2, 2, seed=5200)
  let sliced = @nn.Linear::new(2, 2, seed=5200)
  let m_once : &@nn.Module = once
  let m_sliced : &@nn.Module = sliced
  let opt_once : &@optim.Optimizer = @optim.SGD::new(m_once.parameters(), 0.2)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(
    m_sliced.parameters(),
    0.2,
  )
  let whole = train_epoch_mse(m_once, opt_once, inputs, targets, batch_size=5)
  let split = train_epoch_mse_accum(
    m_sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size=5,
    micro_batch=5,
  )
  assert_eq(whole.loss(), split.loss())
  assert_eq(split.slices(), 2)
  assert_eq(accum_param_gap(m_once.parameters(), m_sliced.parameters()), 0.0)
}

///|
/// Five epochs through the sliced regression driver draw the same curve as five
/// through the plain one, which is what makes it safe to swap in.
test "fit_regression_accum draws the same curve" {
  let (inputs, targets) = accum_regression_data()
  let plain = @nn.Linear::new(2, 2, seed=5300)
  let sliced = @nn.Linear::new(2, 2, seed=5300)
  let m_plain : &@nn.Module = plain
  let m_sliced : &@nn.Module = sliced
  let opt_plain : &@optim.Optimizer = @optim.SGD::new(m_plain.parameters(), 0.3)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(
    m_sliced.parameters(),
    0.3,
  )
  let a = fit_regression(
    m_plain,
    opt_plain,
    inputs,
    targets,
    epochs=5,
    batch_size=4,
    seed=13,
  )
  let b = fit_regression_accum(
    m_sliced,
    opt_sliced,
    inputs,
    targets,
    epochs=5,
    batch_size=4,
    micro_batch=3,
    seed=13,
  )
  assert_eq(a.length(), 5)
  assert_eq(b.length(), 5)
  for i in 0..<5 {
    assert_true((a.loss_at(i) - b.loss_at(i)).abs() < 1.0e-6)
  }
  assert_true(b.loss_at(4) < b.loss_at(0))
}

///|
/// Four 3x4x4 images with two labels: small enough to batch in two slices of two,
/// and shaped so a batch-norm layer sits between the input and the classifier.
fn accum_bn_data() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for n in 0..<4 {
    for c in 0..<3 {
      for h in 0..<4 {
        for w in 0..<4 {
          let v = ((n * 7 + c * 5 + h * 3 + w * 2) % 9).to_double() / 9.0 - 0.5
          xs.push(v)
        }
      }
    }
    ys.push(if n < 2 { 0.0 } else { 1.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [4, 3, 4, 4])
  let targets = @tensor.Tensor::from_data(ys, [4], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
/// Builds the norm-then-classify stack. `training` is what decides whether the
/// normalisation reads the batch it is given or the statistics it has frozen.
fn accum_bn_model(training : Bool) -> @nn.Sequential raise @core.TorchError {
  let model = @nn.Sequential::new([
    @nn.BatchNorm2d::new(3),
    @nn.Flatten::new(),
    @nn.Linear::new(48, 2, seed=7100),
  ])
  let as_module : &@nn.Module = model
  as_module.set_training(training)
  model
}

///|
/// The caveat that makes accumulation conditional: a batch-norm layer normalises
/// over the batch it is handed, so slicing changes what it normalises over. Two
/// slices of two are not two halves of a batch of four as far as that layer is
/// concerned, and the step therefore lands somewhere else. Asserting the *failure*
/// is what keeps this from being a surprise in production.
test "batch norm makes slicing inexact, and the test says so" {
  let (inputs, targets) = accum_bn_data()
  let whole_model = accum_bn_model(true)
  let sliced_model = accum_bn_model(true)
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.1)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.1)
  ignore(train_epoch(whole, opt_whole, inputs, targets, batch_size=4, seed=1))
  ignore(
    train_epoch_accum(
      sliced,
      opt_sliced,
      inputs,
      targets,
      batch_size=4,
      micro_batch=2,
      seed=1,
    ),
  )
  let gap = accum_param_gap(whole.parameters(), sliced.parameters())
  // Not "close": the two runs normalised with different means and variances.
  assert_true(gap > 1.0e-4)
}

///|
/// The same model with its running statistics frozen -- what inference does -- has
/// no batch-wide reduction left, so slicing becomes exact again. This is the form in
/// which a trained normalisation model can be fine-tuned under accumulation.
test "frozen batch norm makes slicing exact again" {
  let (inputs, targets) = accum_bn_data()
  let whole_model = accum_bn_model(false)
  let sliced_model = accum_bn_model(false)
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.1)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.1)
  let a = train_epoch(whole, opt_whole, inputs, targets, batch_size=4, seed=1)
  let b = train_epoch_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size=4,
    micro_batch=2,
    seed=1,
  )
  assert_true((a.loss() - b.loss()).abs() < 1.0e-6)
  assert_true(accum_param_gap(whole.parameters(), sliced.parameters()) < 1.0e-6)
}
