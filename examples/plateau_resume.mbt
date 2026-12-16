///|
/// Interrupts a run that uses a plateau schedule and proves the resumed half lands
/// on the same number as a run that was never interrupted.
///
/// This is the only test of the resume path that can fail the way real code fails:
/// weights, optimizer moments, curve and schedule all have to come back for the
/// two halves to agree, and any one of them missing produces a run that looks fine
/// and ends somewhere else. The comparison is exact -- same data, same order of
/// operations, so a gap of even one bit means something did not round trip.
///
/// Momentum is on deliberately: it makes the optimizer state load-bearing, so a
/// resume that restores weights but not moments cannot pass by accident.
pub struct PlateauResumeReport {
  epochs : Int32
  cut : Int32
  uninterrupted_loss : Double
  resumed_loss : Double
  loss_gap : Double
  uninterrupted_reductions : Int32
  resumed_reductions : Int32
  rate_matched : Bool
  resumed_rows : Int32
}

///|
pub fn PlateauResumeReport::epochs(self : PlateauResumeReport) -> Int32 {
  self.epochs
}

///|
pub fn PlateauResumeReport::cut(self : PlateauResumeReport) -> Int32 {
  self.cut
}

///|
pub fn PlateauResumeReport::uninterrupted_loss(
  self : PlateauResumeReport,
) -> Double {
  self.uninterrupted_loss
}

///|
pub fn PlateauResumeReport::resumed_loss(self : PlateauResumeReport) -> Double {
  self.resumed_loss
}

///|
pub fn PlateauResumeReport::loss_gap(self : PlateauResumeReport) -> Double {
  self.loss_gap
}

///|
pub fn PlateauResumeReport::uninterrupted_reductions(
  self : PlateauResumeReport,
) -> Int32 {
  self.uninterrupted_reductions
}

///|
pub fn PlateauResumeReport::resumed_reductions(
  self : PlateauResumeReport,
) -> Int32 {
  self.resumed_reductions
}

///|
pub fn PlateauResumeReport::rate_matched(self : PlateauResumeReport) -> Bool {
  self.rate_matched
}

///|
pub fn PlateauResumeReport::resumed_rows(self : PlateauResumeReport) -> Int32 {
  self.resumed_rows
}

///|
/// Trains a two-layer MLP twice: once straight through `epochs` epochs, once cut at
/// `cut` epochs, saved, rebuilt from the document and finished.
///
/// The model is a `Sequential` on purpose: the document saves a module's whole
/// parameter list, and passing a single layer would restore that layer while the
/// other kept its initial values -- a resume that looks successful and trains a
/// different model. The test compares final losses exactly, which is what makes
/// that mistake visible.
pub fn plateau_resume(
  epochs~ : Int32 = 12,
  cut~ : Int32 = 5,
) -> PlateauResumeReport raise @core.TorchError {
  if cut <= 0 || cut >= epochs {
    raise @core.InvalidArgument(
      "plateau resume needs 0 < cut < epochs, got cut=\{cut} epochs=\{epochs}",
    )
  }
  let samples = 48
  let features = 4
  let inputs = @tensor.randn([samples, features], seed=811)
  let label_values : Array[Double] = []
  for i in 0..<samples {
    let v = inputs.data[i * features] + inputs.data[i * features + 1]
    let label = if v > 0.0 { 1.0 } else { 0.0 }
    // One label in seven is flipped, so the loss has a floor it cannot reach and
    // the schedule actually has a plateau to react to.
    label_values.push(if i % 7 == 0 { 1.0 - label } else { label })
  }
  let labels = @tensor.Tensor::from_data(label_values, [samples])
  // Run A: straight through, recording the curve and letting the schedule react.
  let a_model = @nn.Sequential::new([
    @nn.Linear::new(features, 8, seed=812),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=813),
  ])
  let a_params = (a_model : &@nn.Module).parameters()
  let a_opt = @optim.SGD::new(a_params, 3.0, momentum=0.9)
  let a_sched = @optim.ReduceLROnPlateau::new(3.0, factor=0.5, patience=1)
  let a_hist = @train.History::new()
  let a_forward = () => {
    let model : &@nn.Module = a_model
    model.forward(inputs)
  }
  let mut a_loss = 0.0
  for _ in 0..<epochs {
    a_opt.set_learning_rate(a_sched.lr())
    let logits = a_forward()
    let loss = @ops.cross_entropy(logits, labels)
    a_loss = loss.data[0]
    ignore(
      a_hist.append(
        loss=a_loss,
        metric=@train.accuracy_of_logits(logits, labels),
      ),
    )
    a_opt.zero_grad()
    loss.backward()
    a_opt.step()
    ignore(a_sched.observe(a_loss))
  }
  // Run B: identical construction, stopped at `cut`.
  let b_model = @nn.Sequential::new([
    @nn.Linear::new(features, 8, seed=812),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=813),
  ])
  let b_params = (b_model : &@nn.Module).parameters()
  let b_opt = @optim.SGD::new(b_params, 3.0, momentum=0.9)
  let b_sched = @optim.ReduceLROnPlateau::new(3.0, factor=0.5, patience=1)
  let b_hist = @train.History::new()
  let b_forward = () => {
    let model : &@nn.Module = b_model
    model.forward(inputs)
  }
  for _ in 0..<cut {
    b_opt.set_learning_rate(b_sched.lr())
    let logits = b_forward()
    let loss = @ops.cross_entropy(logits, labels)
    let value = loss.data[0]
    ignore(
      b_hist.append(
        loss=value,
        metric=@train.accuracy_of_logits(logits, labels),
      ),
    )
    b_opt.zero_grad()
    loss.backward()
    b_opt.step()
    ignore(b_sched.observe(value))
  }
  let payload = @train.save(
    (b_model : &@nn.Module),
    (b_opt : &@optim.OptimizerState),
    step=cut,
    epoch=cut,
    lr=b_sched.lr(),
    history=b_hist,
    plateau=b_sched,
  )
  // Rebuild from scratch: the new objects know nothing the document did not carry.
  let c_model = @nn.Sequential::new([
    @nn.Linear::new(features, 8, seed=901),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=902),
  ])
  let c_params = (c_model : &@nn.Module).parameters()
  let c_opt = @optim.SGD::new(c_params, 3.0, momentum=0.9)
  let c_sched = @optim.ReduceLROnPlateau::new(3.0, factor=0.5, patience=1)
  let c_hist = @train.History::new()
  // Weights, moments, schedule and curve in one call: restoring them separately
  // means four chances to pass the wrong document or drop one, and dropping the
  // schedule is invisible until the rate is back at its base value.
  ignore(
    @train.resume_run(
      (c_model : &@nn.Module),
      (c_opt : &@optim.OptimizerState),
      payload,
      schedule=c_sched,
      history=c_hist,
    ),
  )
  let c_forward = () => {
    let model : &@nn.Module = c_model
    model.forward(inputs)
  }
  let mut c_loss = 0.0
  for _ in cut..<epochs {
    c_opt.set_learning_rate(c_sched.lr())
    let logits = c_forward()
    let loss = @ops.cross_entropy(logits, labels)
    c_loss = loss.data[0]
    ignore(
      c_hist.append(
        loss=c_loss,
        metric=@train.accuracy_of_logits(logits, labels),
      ),
    )
    c_opt.zero_grad()
    loss.backward()
    c_opt.step()
    ignore(c_sched.observe(c_loss))
  }
  {
    epochs,
    cut,
    uninterrupted_loss: a_loss,
    resumed_loss: c_loss,
    loss_gap: (a_loss - c_loss).abs(),
    uninterrupted_reductions: a_sched.reductions(),
    resumed_reductions: c_sched.reductions(),
    rate_matched: a_sched.lr() == c_sched.lr(),
    resumed_rows: c_hist.length(),
  }
}

///|
test "the resumed half lands on the same number as an uninterrupted run" {
  let report = plateau_resume()
  assert_eq(report.epochs(), 12)
  assert_eq(report.cut(), 5)
  // Exact, not approximate: same data and same order of operations, so any gap
  // means a piece of state did not survive the document.
  assert_eq(report.loss_gap(), 0.0)
  assert_true(report.rate_matched())
  assert_eq(report.uninterrupted_reductions(), report.resumed_reductions())
  // A plateau was reached, otherwise this would be testing a schedule that never
  // fired.
  assert_true(report.uninterrupted_reductions() > 0)
  // The curve continued from the rows the document carried.
  assert_eq(report.resumed_rows(), 12)
}

///|
test "the example is reproducible" {
  let a = plateau_resume(epochs=8, cut=3)
  let b = plateau_resume(epochs=8, cut=3)
  assert_eq(a.uninterrupted_loss(), b.uninterrupted_loss())
  assert_eq(a.resumed_loss(), b.resumed_loss())
  assert_eq(a.uninterrupted_reductions(), b.uninterrupted_reductions())
}

///|
test "a cut outside the run is refused" {
  let bad = try {
    ignore(plateau_resume(epochs=4, cut=4))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad)
}
