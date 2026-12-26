///|
/// One document that holds everything a run needs to continue.
///
/// A parameter checkpoint and an optimizer state are two payloads with different
/// lifetimes, and keeping them apart is still the right default — but a resume
/// needs *both* plus the position in the schedule, and shipping three files that
/// can drift apart is how a resumed run quietly restarts at step 0. This package
/// glues them into a single document with its own tag, validates on the way in,
/// and leaves the two inner formats untouched: a reader of
/// `mtorch-checkpoint/1` or `mtorch-optimizer/1` can still open the nested
/// payloads.
///
/// The step and epoch are stored next to the payloads rather than inside them
/// because neither inner format has a notion of time: tensors are values and
/// optimizer moments are values, but "where am I in the schedule" belongs to the
/// run.

///|
let training_format : String = "mtorch-training/1"

///|
/// What a training document says about itself, without restoring anything.
pub struct TrainingState {
  step : Int32
  epoch : Int32
  lr : Double
  /// Number of parameter tensors the checkpoint holds, so a caller can compare
  /// it against a freshly built module before loading.
  tensors : Int32
  optimizer_state : String
}

///|
pub fn TrainingState::step(self : TrainingState) -> Int32 {
  self.step
}

///|
pub fn TrainingState::epoch(self : TrainingState) -> Int32 {
  self.epoch
}

///|
pub fn TrainingState::lr(self : TrainingState) -> Double {
  self.lr
}

///|
pub fn TrainingState::tensors(self : TrainingState) -> Int32 {
  self.tensors
}

///|
/// The nested `mtorch-optimizer/1` payload, for callers that want to restore the
/// optimizer themselves instead of going through `load`.
pub fn TrainingState::optimizer_state(self : TrainingState) -> String {
  self.optimizer_state
}

///|
fn document_object(
  payload : String,
) -> Map[String, @json.Json] raise @core.TorchError {
  let parsed = @json.parse(payload) catch {
    e => raise @core.IoError("invalid training state json: \{e.to_string()}")
  }
  let obj = if parsed is Object(fields) {
    fields
  } else {
    raise @core.IoError("training state must be a json object")
  }
  let tag = if obj.get("format") is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("training state has no format tag")
  }
  if tag != training_format {
    raise @core.IoError(
      "training state format \{tag} is not \{training_format}",
    )
  }
  obj
}

///|
fn document_string(
  obj : Map[String, @json.Json],
  key : String,
) -> String raise @core.TorchError {
  if obj.get(key) is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("training state has no string field \{key}")
  }
}

///|
fn document_number(
  obj : Map[String, @json.Json],
  key : String,
) -> Double raise @core.TorchError {
  if obj.get(key) is Some(@json.Json::Number(n, ..)) {
    n
  } else {
    raise @core.IoError("training state has no numeric field \{key}")
  }
}

///|
/// Serializes a module and an optimizer into one document.
///
/// `step` and `epoch` are the caller's counters, `lr` the rate in force at that
/// step. The rate travels with the document because a resumed run that restores
/// the moments but recomputes the rate from a schedule at epoch 0 would silently
/// jump back to the peak learning rate.
pub fn save(
  model : &@nn.Module,
  optimizer : &@optim.OptimizerState,
  step~ : Int32,
  epoch~ : Int32,
  lr~ : Double,
  history? : History,
  plateau? : @optim.ReduceLROnPlateau,
) -> String raise @core.TorchError {
  if step < 0 {
    raise @core.InvalidArgument("training step must not be negative")
  }
  if epoch < 0 {
    raise @core.InvalidArgument("training epoch must not be negative")
  }
  // Written positively and bounded above: `lr <= 0.0` lets `NaN` through (every
  // comparison against it is false) and lets `+inf` through as well, and either
  // one lands in the document as the string sentinel `"NaN"` / `"Infinity"`,
  // which `document_number` refuses to read back -- a checkpoint that the same
  // library cannot open.
  if !(lr > 0.0 && lr < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "training learning rate must be finite and positive",
    )
  }
  let params = model.parameters()
  let tensors : Array[@json.Json] = []
  for p in params {
    tensors.push(@tensor.Tensor::to_json(p))
  }
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string(training_format))
  obj.set("step", @json.Json::number(step.to_double()))
  obj.set("epoch", @json.Json::number(epoch.to_double()))
  obj.set("lr", @json.Json::number(lr))
  obj.set("tensors", @json.Json::array(tensors))
  obj.set("optimizer", @json.Json::string(optimizer.dump_state()))
  // The curve is optional and sits inside the same document: a run's numbers are
  // part of what the run produced, and a second file is a second thing to lose.
  if history is Some(curve) {
    obj.set("history", curve.to_json())
  }
  // The plateau schedule is state, not configuration: restored from its base rate
  // it would undo every reduction the first half of the run earned, so it travels
  // in the same document as the weights it decided.
  if plateau is Some(schedule) {
    obj.set("plateau", schedule.state_json_value())
  }
  @json.Json::object(obj).stringify()
}

///|
/// Reads the curve out of a training document.
///
/// Separate from `load` on purpose: restoring weights must not depend on whether
/// the run happened to record a curve, and a caller that wants the curve should be
/// told when there is none rather than silently getting an empty one.
pub fn load_history(payload : String) -> History raise @core.TorchError {
  let obj = document_object(payload)
  let section = if obj.get("history") is Some(value) {
    value
  } else {
    raise @core.IoError("training state has no history section")
  }
  History::from_json_string(section.stringify())
}

///|
/// Restores a plateau schedule from the training document it was saved in.
///
/// The schedule is written into, not returned: it is the object the caller's loop
/// already pushes into the optimizer, and replacing it with a fresh one would
/// leave the old reference driving the next epoch.
///
/// A document without a schedule section is an error rather than a silent
/// no-op: a caller that asked to restore a schedule and got nothing back would
/// keep training at whatever rate the object happened to hold.
pub fn load_plateau(
  payload : String,
  schedule : @optim.ReduceLROnPlateau,
) -> Unit raise @core.TorchError {
  let obj = document_object(payload)
  let section = if obj.get("plateau") is Some(value) {
    value
  } else {
    raise @core.IoError("training state has no plateau section")
  }
  schedule.load_state_json(section.stringify())
}

///|
/// Reads the metadata out of a document without touching a module or optimizer.
///
/// The point is to answer "which step is this, and what rate was in force?"
/// before deciding whether to resume at all — a question that must be answerable
/// without building (`Dropout` seeds, device placement, …) the model first.
pub fn peek(payload : String) -> TrainingState raise @core.TorchError {
  let obj = document_object(payload)
  peek_in(obj, document_tensors(obj))
}

///|
/// The tensor list, or the one refusal for its absence.
///
/// Single reader on purpose. `peek` and `load` both need this list, and when each
/// took it for itself the second copy could never fire: `load` peeks first, so a
/// document without tensors was already refused one line earlier. One reader means
/// one branch, and that branch is reached by every document that lacks the list.
fn document_tensors(
  obj : Map[String, @json.Json],
) -> Array[@json.Json] raise @core.TorchError {
  if obj.get("tensors") is Some(@json.Json::Array(xs)) {
    xs
  } else {
    raise @core.IoError("training state has no tensor list")
  }
}

///|
/// Validates the counters of an already-parsed document.
///
/// Split out so `load` can read a payload once: it needs the same object for the
/// nested checkpoint, and parsing the same string twice only to get at two halves
/// of it is work whose result cannot differ.
fn peek_in(
  obj : Map[String, @json.Json],
  items : Array[@json.Json],
) -> TrainingState raise @core.TorchError {
  let step = document_number(obj, "step")
  let epoch = document_number(obj, "epoch")
  let lr = document_number(obj, "lr")
  // Both counters are `Int32` on the way out, so both are held to what an `Int32`
  // can hold. `step < 0.0` was the whole range check, and it lets two kinds of
  // value through: `+inf` (`+inf < 0.0` is false) and any finite number above
  // 2^31. `to_int()` saturates either one to 2147483647, so a document claiming
  // step 3e9 came back as a run at step 2147483647 — and every schedule reading
  // that position (`WarmupCosineLR`'s `step / total`, `StepLR`'s `step /
  // step_size`) then works from a position the run never reached.
  if !(step >= 0.0 && step < 2147483648.0) {
    raise @core.InvalidArgument("training state records \{step} steps")
  }
  if !(epoch >= 0.0 && epoch < 2147483648.0) {
    raise @core.InvalidArgument("training state records \{epoch} epochs")
  }
  // The reader's half of the same bound: a document written by a hand-edited
  // file (or by an older writer) can carry a rate that is not usable, and the
  // loop starts from it. `NaN` and `+inf` would pass `lr <= 0.0`.
  if !(lr > 0.0 && lr < 1.0 / 0.0) {
    raise @core.InvalidArgument("training state records lr=\{lr}")
  }
  {
    step: step.to_int(),
    epoch: epoch.to_int(),
    lr,
    tensors: items.length(),
    optimizer_state: document_string(obj, "optimizer"),
  }
}

///|
/// Restores parameters and optimizer state in place and returns the metadata.
///
/// Parameters are written in place, so an optimizer that already points at them
/// keeps working — the same convention as `nn.load_parameters`. Restoring into a
/// module of a different shape fails before anything is written; restoring into a
/// different optimizer kind fails inside the nested restore.
pub fn load(
  model : &@nn.Module,
  optimizer : &@optim.OptimizerState,
  payload : String,
) -> TrainingState raise @core.TorchError {
  let obj = document_object(payload)
  let tensors = document_tensors(obj)
  let state = peek_in(obj, tensors)
  let params = model.parameters()
  if state.tensors != params.length() {
    raise @core.ShapeMismatch(
      "training state holds \{state.tensors} tensors, module has \{params.length()}",
    )
  }
  @nn.load_parameters(model, _checkpoint_of(tensors)) |> ignore
  optimizer.restore_state(state.optimizer_state)
  state
}

///|
/// Rebuilds the nested `mtorch-checkpoint/1` payload.
///
/// The tensors are already in the document in `parameters()` order, which is
/// exactly the shape `nn.load_parameters` expects, so the nesting is only a
/// re-wrap rather than a second serialization of the data.
fn _checkpoint_of(tensors : Array[@json.Json]) -> String {
  let inner : Map[String, @json.Json] = Map([])
  inner.set("format", @json.Json::string("mtorch-checkpoint/1"))
  inner.set("tensors", @json.Json::array(tensors))
  @json.Json::object(inner).stringify()
}

///|
/// Restores a whole run in one call: weights, optimizer state, and -- when the
/// caller passes them -- the schedule and the curve.
///
/// The four restores were already available separately, and calling them in the
/// right order with the right payload is four chances to pass the wrong document
/// or forget one. A resume that forgets the schedule silently jumps back to the
/// base learning rate; one that forgets the curve starts a second, shorter series
/// next to the first. This is the call a training loop should need.
///
/// The optional arguments are written *into* the caller's objects, the same
/// convention as `load_plateau`: the loop already holds them. Asking for one that
/// the document does not contain is an error, not a silent no-op.
pub fn resume_run(
  model : &@nn.Module,
  optimizer : &@optim.OptimizerState,
  payload : String,
  schedule? : @optim.ReduceLROnPlateau,
  history? : History,
) -> TrainingState raise @core.TorchError {
  let state = load(model, optimizer, payload)
  if schedule is Some(object) {
    load_plateau(payload, object)
  }
  if history is Some(curve) {
    let saved = load_history(payload)
    curve.reset()
    for i in 0..<saved.length() {
      match saved.metric_at(i) {
        Some(metric) => ignore(curve.append(loss=saved.loss_at(i), metric~))
        None => ignore(curve.append(loss=saved.loss_at(i)))
      }
    }
  }
  state
}
