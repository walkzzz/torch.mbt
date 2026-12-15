///|
/// A tiny recurrent classifier: run a `GRUCell` over the `T` steps of a
/// sequence and classify the final state.
///
/// The point of the example is the plumbing, not the accuracy on a toy task:
/// a sequence is fed step by step through a recurrent module whose state is an
/// ordinary tracked tensor, so the whole unrolled graph is differentiated by
/// the same `backward` that every other module uses.
pub struct SequenceClassifier {
  cell : @nn.GRUCell
  head : @nn.Linear
  steps : Int32
}

///|
pub fn SequenceClassifier::new(
  input_size : Int32,
  hidden_size : Int32,
  classes : Int32,
  steps : Int32,
  seed~ : Int32 = -1,
) -> SequenceClassifier raise @core.TorchError {
  if steps < 1 {
    raise @core.InvalidArgument("a sequence needs at least one step")
  }
  let base = if seed < 0 { 501 } else { seed }
  {
    cell: @nn.GRUCell::new(input_size, hidden_size, seed=base),
    head: @nn.Linear::new(hidden_size, classes, seed=base + 2),
    steps,
  }
}

///|
/// `x` is `[B, T, F]`; returns `[B, classes]` logits from the last state.
pub fn SequenceClassifier::apply(
  self : SequenceClassifier,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() != 3 {
    raise @core.InvalidArgument(
      "SequenceClassifier expects [B, T, F], got \{@core.shape_to_str(x.shape)}",
    )
  }
  if x.shape[1] != self.steps {
    raise @core.ShapeMismatch(
      "SequenceClassifier was built for \{self.steps} steps, got \{x.shape[1]}",
    )
  }
  let batch = x.shape[0]
  let features = x.shape[2]
  let mut state = @tensor.zeros([batch, self.head.in_features])
  let mut t = 0
  while t < self.steps {
    let step = @ops.narrow(x, 1, t, 1).reshape([batch, features])
    state = self.cell.apply(step, state=Some(state))
    t = t + 1
  }
  self.head.apply(state)
}

///|
pub fn SequenceClassifier::parameters(
  self : SequenceClassifier,
) -> Array[@tensor.Tensor] {
  let out : Array[@tensor.Tensor] = []
  for p in (self.cell : &@nn.Module).parameters() {
    out.push(p)
  }
  for p in (self.head : &@nn.Module).parameters() {
    out.push(p)
  }
  out
}

///|
pub fn SequenceClassifier::name(self : SequenceClassifier) -> String {
  "SequenceClassifier(steps=\{self.steps})"
}

///|
/// Builds a separable toy task: label 1 when the mean of the first feature
/// over the sequence is positive, else 0. The sign is only visible after
/// pooling the whole sequence, so a per-step classifier cannot solve it.
fn toy_sequences(
  samples : Int32,
  steps : Int32,
  features : Int32,
  seed : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let x = @tensor.uniform([samples, steps, features], -1.0, 1.0, seed~)
  let labels = Array::make(samples, 0.0)
  for i in 0..<samples {
    let mut total = 0.0
    for t in 0..<steps {
      total = total + x.data[(i * steps + t) * features]
    }
    labels[i] = if total / steps.to_double() > 0.0 { 1.0 } else { 0.0 }
  }
  (x, @tensor.Tensor::from_data(labels, [samples]))
}

///|
/// Trains the classifier with Adam and reports the accuracy before and after.
pub fn train_sequence_classifier(
  steps~ : Int32 = 40,
  report~ : Bool = false,
) -> (Double, Double) raise @core.TorchError {
  let seq_len = 4
  let features = 3
  let samples = 32
  let model = SequenceClassifier::new(features, 8, 2, seq_len, seed=601)
  let (x, labels) = toy_sequences(samples, seq_len, features, 602)
  let opt = @optim.Adam::new(model.parameters(), lr=0.05)
  let before = accuracy(model.apply(x), labels)
  for _ in 0..<steps {
    let logits = model.apply(x)
    let loss = @ops.cross_entropy(logits, labels)
    loss.backward()
    opt.step()
    opt.zero_grad()
  }
  let after = accuracy(model.apply(x), labels)
  if report {
    println("sequence classifier accuracy: \{before}% -> \{after}%")
  }
  (before, after)
}

///|
fn accuracy(
  logits : @tensor.Tensor,
  labels : @tensor.Tensor,
) -> Double {
  let rows = logits.shape[0]
  let cols = logits.shape[1]
  let mut correct = 0
  for i in 0..<rows {
    let mut best = 0
    let mut best_v = logits.data[i * cols]
    for j in 1..<cols {
      if logits.data[i * cols + j] > best_v {
        best_v = logits.data[i * cols + j]
        best = j
      }
    }
    if best.to_double() == labels.data[i] {
      correct = correct + 1
    }
  }
  correct.to_double() / rows.to_double() * 100.0
}

///|
test "sequence classifier learns a task that needs the whole sequence" {
  let (before, after) = train_sequence_classifier(steps=40)
  assert_true(before <= 65.0)
  assert_true(after >= 90.0)
  assert_true(after > before)
}

///|
test "sequence classifier rejects a wrong step count" {
  let model = SequenceClassifier::new(3, 8, 2, 4, seed=603)
  let rejected = try {
    ignore(model.apply(@tensor.ones([2, 5, 3])))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(rejected)
}
