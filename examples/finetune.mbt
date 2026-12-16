///|
/// Fine-tunes a two-layer trunk with a new head at three different rates.
///
/// `lr_scale` is easy to get subtly wrong: the ratio has to survive the step
/// arithmetic, the schedule and the state document, and a mistake shows up as a
/// run that trains slightly differently rather than as a failure. This example
/// makes the claim measurable on a task small enough to read: a trunk already
/// pretrained on one labelling of the data, then re-fitted to a relabelled copy.
///
/// Three runs share the same starting weights and the same number of steps: the
/// trunk at a tenth of the head's rate, the trunk at the uniform rate, and a
/// frozen trunk as the floor. The frozen run must not move the trunk at all, the
/// scaled run must move it by roughly a tenth of the uniform run's distance, and
/// the head must still be free to move at full rate in both.
pub struct FinetuneReport {
  steps : Int32
  frozen_trunk_delta : Double
  scaled_trunk_delta : Double
  scaled_head_delta : Double
  uniform_trunk_delta : Double
  accuracy_before : Double
  accuracy_scaled : Double
}

///|
pub fn FinetuneReport::steps(self : FinetuneReport) -> Int32 {
  self.steps
}

///|
pub fn FinetuneReport::frozen_trunk_delta(self : FinetuneReport) -> Double {
  self.frozen_trunk_delta
}

///|
pub fn FinetuneReport::scaled_trunk_delta(self : FinetuneReport) -> Double {
  self.scaled_trunk_delta
}

///|
pub fn FinetuneReport::scaled_head_delta(self : FinetuneReport) -> Double {
  self.scaled_head_delta
}

///|
pub fn FinetuneReport::uniform_trunk_delta(self : FinetuneReport) -> Double {
  self.uniform_trunk_delta
}

///|
pub fn FinetuneReport::accuracy_before(self : FinetuneReport) -> Double {
  self.accuracy_before
}

///|
pub fn FinetuneReport::accuracy_scaled(self : FinetuneReport) -> Double {
  self.accuracy_scaled
}

///|
/// L2 distance between two snapshots of the same parameter set.
fn l2_delta(before : Array[Double], after : Array[Double]) -> Double {
  let mut total = 0.0
  for i in 0..<before.length() {
    let d = after[i] - before[i]
    total = total + d * d
  }
  total.sqrt()
}

///|
fn snapshot(params : Array[@tensor.Tensor]) -> Array[Double] {
  let out : Array[Double] = []
  for p in params {
    for v in p.data {
      out.push(v)
    }
  }
  out
}

///|
/// Writes a snapshot back into the live tensors, so the next run starts from the
/// same weights instead of inheriting the previous run's movement.
fn restore(params : Array[@tensor.Tensor], values : Array[Double]) -> Unit {
  let mut at = 0
  for p in params {
    for i in 0..<p.numel() {
      p.data[i] = values[at]
      at = at + 1
    }
  }
}

///|
/// The trunk is a `Linear -> ReLU -> Linear` stack and the head is one `Linear`.
/// Pretraining and fine-tuning differ only in the labels, so any accuracy change
/// comes from re-fitting rather than from a different task.
pub fn finetune_lr_scale(
  steps~ : Int32 = 12,
) -> FinetuneReport raise @core.TorchError {
  let samples = 96
  let features = 8
  let inputs = @tensor.randn([samples, features], seed=311)
  // The relabelling is deliberately not a rotation of the old one: the trunk is
  // actively wrong on the new task, which is when a slower trunk earns its keep.
  let pretrain_values : Array[Double] = []
  let finetune_values : Array[Double] = []
  for i in 0..<samples {
    let v = inputs.data[i * features]
    pretrain_values.push(if v > 0.0 { 1.0 } else { 0.0 })
    finetune_values.push(
      if v + inputs.data[i * features + 1] > 0.0 {
        1.0
      } else {
        0.0
      },
    )
  }
  let pretrain_labels = @tensor.Tensor::from_data(pretrain_values, [samples])
  let finetune_labels = @tensor.Tensor::from_data(finetune_values, [samples])
  let trunk_a = @nn.Linear::new(features, 16, seed=312)
  let trunk_b = @nn.Linear::new(16, 16, seed=313)
  let head = @nn.Linear::new(16, 2, seed=314)
  let trunk_params = (trunk_a : &@nn.Module).parameters()
  for p in (trunk_b : &@nn.Module).parameters() {
    trunk_params.push(p)
  }
  let head_params = (head : &@nn.Module).parameters()
  let all_params = trunk_params.copy()
  for p in head_params {
    all_params.push(p)
  }
  let forward = () => {
    let hidden = @ops.relu(trunk_b.apply(@ops.relu(trunk_a.apply(inputs))))
    head.apply(hidden)
  }
  // Pretrain everything on the first labelling so the trunk starts useful.
  let pretrain_opt = @optim.Adam::new(all_params, lr=0.05)
  for _ in 0..<20 {
    let loss = @ops.cross_entropy(forward(), pretrain_labels)
    pretrain_opt.zero_grad()
    loss.backward()
    pretrain_opt.step()
  }
  let accuracy_before = @train.accuracy_of_logits(forward(), finetune_labels)
  let pretrained = snapshot(all_params)
  let trunk_start = snapshot(trunk_params)
  let head_start = snapshot(head_params)
  // Run 1: the trunk at a tenth of the head's rate, so the head can still adapt
  // at full speed while the pretrained features are nudged rather than replaced.
  let scales : Array[Double] = []
  for _ in trunk_params {
    scales.push(0.1)
  }
  for _ in head_params {
    scales.push(1.0)
  }
  let scaled_opt = @optim.Adam::new(all_params, lr=0.05, lr_scale=scales)
  for _ in 0..<steps {
    let loss = @ops.cross_entropy(forward(), finetune_labels)
    scaled_opt.zero_grad()
    loss.backward()
    scaled_opt.step()
  }
  let scaled_trunk_delta = l2_delta(trunk_start, snapshot(trunk_params))
  let scaled_head_delta = l2_delta(head_start, snapshot(head_params))
  let accuracy_scaled = @train.accuracy_of_logits(forward(), finetune_labels)
  // Run 2: uniform rate from the same pretrained weights.
  restore(all_params, pretrained)
  let uniform_opt = @optim.Adam::new(all_params, lr=0.05)
  for _ in 0..<steps {
    let loss = @ops.cross_entropy(forward(), finetune_labels)
    uniform_opt.zero_grad()
    loss.backward()
    uniform_opt.step()
  }
  let uniform_trunk_delta = l2_delta(trunk_start, snapshot(trunk_params))
  // Run 3: frozen trunk, the floor. `freeze` zeroes nothing here; it marks the
  // tensors so the step skips them, which is why the delta must be exactly zero.
  restore(all_params, pretrained)
  @nn.freeze((trunk_a : &@nn.Module))
  @nn.freeze((trunk_b : &@nn.Module))
  let frozen_opt = @optim.Adam::new(all_params, lr=0.05)
  for _ in 0..<steps {
    let loss = @ops.cross_entropy(forward(), finetune_labels)
    frozen_opt.zero_grad()
    loss.backward()
    frozen_opt.step()
  }
  let frozen_trunk_delta = l2_delta(trunk_start, snapshot(trunk_params))
  @nn.unfreeze((trunk_a : &@nn.Module))
  @nn.unfreeze((trunk_b : &@nn.Module))
  {
    steps,
    frozen_trunk_delta,
    scaled_trunk_delta,
    scaled_head_delta,
    uniform_trunk_delta,
    accuracy_before,
    accuracy_scaled,
  }
}

///|
test "a tenth-rate trunk moves about a tenth as far as a uniform one" {
  let report = finetune_lr_scale()
  assert_eq(report.steps(), 12)
  // The scaled trunk still moves -- it is not a freeze -- but an order of
  // magnitude less than it would at the uniform rate.
  assert_true(report.scaled_trunk_delta() > 0.0)
  assert_true(report.scaled_trunk_delta() < report.uniform_trunk_delta() * 0.35)
  // The head is unaffected by the trunk's scale, so it moves the most.
  assert_true(report.scaled_head_delta() > report.scaled_trunk_delta())
  // And the freeze floor really is zero.
  assert_eq(report.frozen_trunk_delta(), 0.0)
  // Fine-tuning on the new labelling must beat the pretrained accuracy.
  assert_true(report.accuracy_scaled() > report.accuracy_before())
}

///|
test "the fine-tune example is reproducible" {
  let a = finetune_lr_scale(steps=4)
  let b = finetune_lr_scale(steps=4)
  assert_eq(a.scaled_trunk_delta(), b.scaled_trunk_delta())
  assert_eq(a.uniform_trunk_delta(), b.uniform_trunk_delta())
  assert_eq(a.accuracy_scaled(), b.accuracy_scaled())
}
