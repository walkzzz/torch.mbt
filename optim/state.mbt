///|
/// Persistent optimizer state.
///
/// A parameter checkpoint alone does not resume a run: Adam carries the first
/// and second moments plus a step count, SGD carries the velocity buffer, and
/// dropping them restarts the effective learning rate from its warm-up. That is
/// why the state travels in its own document instead of being folded into the
/// module checkpoint — the two evolve at different rates.
///
/// The tag is versioned separately so a payload can be recognised as
/// optimizer state before any field is read.

///|
let optimizer_format : String = "mtorch-optimizer/1"

///|
/// Writes the per-parameter scales, omitting the field when every scale is one.
///
/// Omitting keeps an unscaled optimizer's payload byte-identical to what earlier
/// versions wrote, so an old state file still loads; a scaled run, whose ratios
/// are not recoverable from anywhere else, always carries them.
fn set_lr_scale(obj : Map[String, @json.Json], scales : Array[Double]) -> Unit {
  let mut scaled = false
  for s in scales {
    if s != 1.0 {
      scaled = true
    }
  }
  if !scaled {
    return
  }
  let items : Array[@json.Json] = []
  for s in scales {
    items.push(@json.Json::number(s))
  }
  obj.set("lr_scale", @json.Json::array(items))
}

///|
/// Checks a restored scale list against the live one, and refuses a payload that
/// predates scales when the optimizer actually uses them.
fn require_lr_scale(
  obj : Map[String, @json.Json],
  current : Array[Double],
) -> Unit raise @core.TorchError {
  match obj.get("lr_scale") {
    None =>
      // A payload without the field was written by a run where every scale was
      // one; restoring it into a scaled optimizer would silently drop the
      // ratios, which is exactly the state a resume must not lose.
      for i, s in current {
        if s != 1.0 {
          raise @core.InvalidArgument(
            "optimizer state predates lr_scale but this optimizer uses \{s} at index \{i}",
          )
        }
      }
    Some(@json.Json::Array(cells)) => {
      if cells.length() != current.length() {
        raise @core.InvalidArgument(
          "optimizer state has \{cells.length()} lr_scale entries for \{current.length()} parameters",
        )
      }
      for i, cell in cells {
        if cell is Number(n, ..) {
          if n != current[i] {
            raise @core.InvalidArgument(
              "optimizer state lr_scale[\{i}]=\{n} does not match this optimizer's \{current[i]}",
            )
          }
        } else {
          raise @core.IoError("optimizer state lr_scale holds a non-number")
        }
      }
    }
    Some(_) => raise @core.IoError("optimizer state lr_scale must be an array")
  }
}

///|
fn optimizer_object(
  kind : String,
  steps : Int32,
  lr : Double,
) -> Map[String, @json.Json] {
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string(optimizer_format))
  obj.set("kind", @json.Json::string(kind))
  obj.set("steps", @json.Json::number(steps.to_double()))
  obj.set("lr", @json.Json::number(lr))
  obj
}

///|
fn buffers_json(buffers : Array[Array[Double]]) -> @json.Json {
  let rows : Array[@json.Json] = []
  for row in buffers {
    let cells : Array[@json.Json] = []
    for v in row {
      cells.push(@json.Json::number(v))
    }
    rows.push(@json.Json::array(cells))
  }
  @json.Json::array(rows)
}

///|
fn state_object(
  payload : String,
) -> Map[String, @json.Json] raise @core.TorchError {
  let parsed = @json.parse(payload) catch {
    e => raise @core.IoError("invalid optimizer state json: \{e.to_string()}")
  }
  let obj = if parsed is Object(fields) {
    fields
  } else {
    raise @core.IoError("optimizer state must be a json object")
  }
  let tag = if obj.get("format") is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("optimizer state has no format tag")
  }
  if tag != optimizer_format {
    raise @core.IoError(
      "optimizer state format \{tag} is not \{optimizer_format}",
    )
  }
  obj
}

///|
fn state_string(
  obj : Map[String, @json.Json],
  key : String,
) -> String raise @core.TorchError {
  if obj.get(key) is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("optimizer state has no string field \{key}")
  }
}

///|
fn state_number(
  obj : Map[String, @json.Json],
  key : String,
) -> Double raise @core.TorchError {
  if obj.get(key) is Some(@json.Json::Number(n, ..)) {
    n
  } else {
    raise @core.IoError("optimizer state has no numeric field \{key}")
  }
}

///|
/// The learning rate out of a payload, judged — because this is the one
/// hyperparameter the payload is *allowed* to change.
///
/// Every other field goes through `require_close` (a restore into a different
/// `momentum` or `weight_decay` is refused), but `lr` is read straight into the
/// optimizer, since a scheduler moves it during training. Being movable is not
/// the same as being unchecked. Measured before this: `SGD::new` refused
/// `lr = -0.5` while a payload carrying `"lr":-0.5` was accepted and the next
/// step went 1.0 -> 1.5 on a gradient of +1.0 (gradient *ascent*), `"lr":0.0`
/// froze the parameter, and `"lr":1e999` (infinity) made it negative infinity.
///
/// `lr = 0` stays legal here although the constructors refuse it: a cosine
/// schedule with `min_lr = 0` ends at zero, and resuming from that point is a
/// legitimate state. What is not legal is a rate the arithmetic cannot use —
/// negative, or infinite (`!(x >= 0.0)` is how `NaN` gets caught too).
fn state_lr(obj : Map[String, @json.Json]) -> Double raise @core.TorchError {
  let lr = state_number(obj, "lr")
  if !(lr >= 0.0 && lr < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "optimizer state records lr=\{lr}, which is not a usable learning rate",
    )
  }
  lr
}

///|
/// Refuses a second-moment buffer that holds a negative entry.
///
/// `check_buffer_layout` confirms there is one number per parameter element; it
/// says nothing about what those numbers are. Measured before this: a payload
/// carrying `"v":[[-1.0]]` — the second moment Adam divides by — was accepted and
/// the next step wrote `NaN` into the parameter, while `RMSprop` refused the very
/// same quantity under the name `square_avg`.
///
/// Only the sign is judged here, not finiteness, and that line is deliberate.
/// `optim/nonfinite_state_wbtest.mbt` (S64) pins the other half: after a
/// divergence the moments are the only record of it, and `state_buffers` reads
/// them back through the tensor encoder precisely so `"NaN"` / `"Infinity"` can
/// survive the round trip. A diverged `v = inf` then makes the next update zero,
/// which is Adam being honest about a moment it cannot take a root of; there is
/// nothing to guess. A **negative** moment cannot come out of `step` at all —
/// squared gradients only add — so one in a payload was edited or written by
/// another tool, and it is the only case that turns a readable state into a
/// poisoned one.
fn check_second_moment(
  buffers : Array[Array[Double]],
  key : String,
) -> Unit raise @core.TorchError {
  for i in 0..<buffers.length() {
    for j in 0..<buffers[i].length() {
      if buffers[i][j] < 0.0 {
        raise @core.InvalidArgument(
          "optimizer state \{key}[\{i}][\{j}] is negative",
        )
      }
    }
  }
}

///|
/// Reads the step counter and keeps it inside what an `Int32` can hold.
///
/// `state_number` only accepts a JSON number, so `"NaN"` cannot arrive here, but
/// `1e999` can: it parses as `+inf`, `+inf < 0.0` is false, and `inf.to_int()`
/// saturates to 2147483647 — a checkpoint claiming 2.1 billion steps, after
/// which Adam's bias correction sits at 1 forever.
fn state_steps(obj : Map[String, @json.Json]) -> Int32 raise @core.TorchError {
  let steps = state_number(obj, "steps")
  if !@core.count_fits_int32(steps) {
    raise @core.InvalidArgument("optimizer state records \{steps} steps")
  }
  steps.to_int()
}

///|
fn state_buffers(
  obj : Map[String, @json.Json],
  key : String,
) -> Array[Array[Double]] raise @core.TorchError {
  let rows = if obj.get(key) is Some(@json.Json::Array(xs)) {
    xs
  } else {
    raise @core.IoError("optimizer state has no array field \{key}")
  }
  let out : Array[Array[Double]] = []
  for row in rows {
    if row is Array(cells) {
      let values : Array[Double] = []
      for cell in cells {
        // Moments are written with the tensor encoder, which spells the values a
        // JSON number cannot carry ("NaN", "Infinity", "-Infinity"). Reading only
        // `Number` here refused exactly the moments a divergence leaves behind.
        if @tensor.json_double(cell) is Some(n) {
          values.push(n)
        } else {
          raise @core.IoError(
            "optimizer state buffer \{key} holds a non-number",
          )
        }
      }
      out.push(values)
    } else {
      raise @core.IoError(
        "optimizer state buffer \{key} must be an array of arrays",
      )
    }
  }
  out
}

///|
/// Checks that a restored buffer set lines up with the parameters it belongs to.
fn check_buffer_layout(
  buffers : Array[Array[Double]],
  params : Array[@tensor.Tensor],
  key : String,
) -> Unit raise @core.TorchError {
  if buffers.length() != params.length() {
    raise @core.InvalidArgument(
      "optimizer state has \{buffers.length()} entries under \{key} but there are \{params.length()} parameters",
    )
  }
  for i, p in params {
    if buffers[i].length() != p.numel() {
      raise @core.InvalidArgument(
        "optimizer state \{key}[\{i}] has \{buffers[i].length()} values but the parameter has \{p.numel()}",
      )
    }
  }
}

///|
fn require_kinds(
  actual : String,
  expected : String,
) -> Unit raise @core.TorchError {
  if actual != expected {
    raise @core.InvalidArgument(
      "optimizer state is \{actual} but this optimizer is \{expected}",
    )
  }
}

///|
fn require_close(
  actual : Double,
  expected : Double,
  name : String,
) -> Unit raise @core.TorchError {
  if actual != expected {
    raise @core.InvalidArgument(
      "optimizer state \{name}=\{actual} does not match this optimizer's \{expected}",
    )
  }
}

///|
/// Serializes the moments, the step count and the learning rate of Adam/AdamW.
///
/// The hyperparameters travel with the payload so a mismatched load is caught
/// here rather than producing plausible-but-wrong updates: AdamW state restored
/// into plain Adam would silently change what weight decay means.
pub fn Adam::state_json(self : Adam) -> String {
  let kind = if self.decoupled_decay { "adamw" } else { "adam" }
  let obj = optimizer_object(kind, self.steps, self.lr)
  obj.set("beta1", @json.Json::number(self.beta1))
  obj.set("beta2", @json.Json::number(self.beta2))
  obj.set("eps", @json.Json::number(self.eps))
  obj.set("weight_decay", @json.Json::number(self.weight_decay))
  obj.set("m", buffers_json(self.m))
  set_lr_scale(obj, self.lr_scale)
  obj.set("v", buffers_json(self.v))
  @json.Json::object(obj).stringify()
}

///|
/// Restores Adam/AdamW state in place. Parameters are untouched, so the caller
/// keeps using the tensors it already handed to the optimizer.
pub fn Adam::load_state_json(
  self : Adam,
  payload : String,
) -> Unit raise @core.TorchError {
  let obj = state_object(payload)
  let kind = if self.decoupled_decay { "adamw" } else { "adam" }
  require_kinds(state_string(obj, "kind"), kind)
  require_close(state_number(obj, "beta1"), self.beta1, "beta1")
  require_close(state_number(obj, "beta2"), self.beta2, "beta2")
  require_lr_scale(obj, self.lr_scale)
  require_close(state_number(obj, "eps"), self.eps, "eps")
  require_close(
    state_number(obj, "weight_decay"),
    self.weight_decay,
    "weight_decay",
  )
  let m = state_buffers(obj, "m")
  let v = state_buffers(obj, "v")
  check_buffer_layout(m, self.params, "m")
  check_buffer_layout(v, self.params, "v")
  // `m` is a signed first moment; `v` is the second moment, the same
  // quantity RMSprop guards on its own buffer.
  check_second_moment(v, "v")
  for i in 0..<m.length() {
    for j in 0..<m[i].length() {
      self.m[i][j] = m[i][j]
      self.v[i][j] = v[i][j]
    }
  }
  self.steps = state_steps(obj)
  self.lr = state_lr(obj)
}

///|
/// Serializes the velocity buffer, the step count and the learning rate of SGD.
pub fn SGD::state_json(self : SGD) -> String {
  let obj = optimizer_object("sgd", self.steps, self.lr)
  obj.set("momentum", @json.Json::number(self.momentum))
  obj.set("weight_decay", @json.Json::number(self.weight_decay))
  obj.set(
    "nesterov",
    @json.Json::string(if self.nesterov { "true" } else { "false" }),
  )
  obj.set("velocity", buffers_json(self.velocity))
  set_lr_scale(obj, self.lr_scale)
  @json.Json::object(obj).stringify()
}

///|
/// Restores SGD state in place.
pub fn SGD::load_state_json(
  self : SGD,
  payload : String,
) -> Unit raise @core.TorchError {
  let obj = state_object(payload)
  require_kinds(state_string(obj, "kind"), "sgd")
  require_close(state_number(obj, "momentum"), self.momentum, "momentum")
  require_lr_scale(obj, self.lr_scale)
  require_close(
    state_number(obj, "weight_decay"),
    self.weight_decay,
    "weight_decay",
  )
  let nesterov = if state_string(obj, "nesterov") == "true" {
    true
  } else {
    false
  }
  if nesterov != self.nesterov {
    raise @core.InvalidArgument(
      "optimizer state was taken with nesterov=\{nesterov}",
    )
  }
  require_lr_scale(obj, self.lr_scale)
  let velocity = state_buffers(obj, "velocity")
  check_buffer_layout(velocity, self.params, "velocity")
  for i in 0..<velocity.length() {
    for j in 0..<velocity[i].length() {
      self.velocity[i][j] = velocity[i][j]
    }
  }
  self.steps = state_steps(obj)
  self.lr = state_lr(obj)
}

///|
/// Serializes the square average, the momentum buffer, the step count and the
/// learning rate of RMSprop.
///
/// The buffer is written even when the optimizer runs without momentum, so one
/// payload shape covers both configurations and a restore into a different
/// `momentum` is caught by the hyperparameter check rather than by a missing key.
pub fn RMSprop::state_json(self : RMSprop) -> String {
  let obj = optimizer_object("rmsprop", self.steps, self.lr)
  obj.set("alpha", @json.Json::number(self.alpha))
  obj.set("eps", @json.Json::number(self.eps))
  obj.set("weight_decay", @json.Json::number(self.weight_decay))
  obj.set("momentum", @json.Json::number(self.momentum))
  obj.set("square_avg", buffers_json(self.square_avg))
  obj.set("momentum_buffer", buffers_json(self.momentum_buffer))
  set_lr_scale(obj, self.lr_scale)
  @json.Json::object(obj).stringify()
}

///|
/// Restores RMSprop state in place.
pub fn RMSprop::load_state_json(
  self : RMSprop,
  payload : String,
) -> Unit raise @core.TorchError {
  let obj = state_object(payload)
  require_kinds(state_string(obj, "kind"), "rmsprop")
  require_close(state_number(obj, "alpha"), self.alpha, "alpha")
  require_close(state_number(obj, "eps"), self.eps, "eps")
  require_close(
    state_number(obj, "weight_decay"),
    self.weight_decay,
    "weight_decay",
  )
  require_close(state_number(obj, "momentum"), self.momentum, "momentum")
  let square_avg = state_buffers(obj, "square_avg")
  let momentum_buffer = state_buffers(obj, "momentum_buffer")
  check_buffer_layout(square_avg, self.params, "square_avg")
  check_buffer_layout(momentum_buffer, self.params, "momentum_buffer")
  check_second_moment(square_avg, "square_avg")
  for i in 0..<square_avg.length() {
    for j in 0..<square_avg[i].length() {
      self.square_avg[i][j] = square_avg[i][j]
      self.momentum_buffer[i][j] = momentum_buffer[i][j]
    }
  }
  self.steps = state_steps(obj)
  self.lr = state_lr(obj)
}

///|
/// Serializes the sum of squared gradients, the step count and the learning rate
/// of Adagrad.
///
/// `sum_squares` is a second moment by construction — squared gradients only add
/// to it — so it goes through the same `check_second_moment` refusal on the way
/// back in that Adam's `v` and RMSprop's `square_avg` do. The starting
/// accumulator is not written: it is a construction argument, and the buffer it
/// seeds is in the payload already, so a restore never has to re-derive it.
pub fn Adagrad::state_json(self : Adagrad) -> String {
  let obj = optimizer_object("adagrad", self.steps, self.lr)
  obj.set("lr_decay", @json.Json::number(self.lr_decay))
  obj.set("weight_decay", @json.Json::number(self.weight_decay))
  obj.set("eps", @json.Json::number(self.eps))
  set_lr_scale(obj, self.lr_scale)
  obj.set("sum_squares", buffers_json(self.sum_squares))
  @json.Json::object(obj).stringify()
}

///|
/// Restores Adagrad state in place. Parameters are untouched, so the caller keeps
/// using the tensors it already handed to the optimizer.
pub fn Adagrad::load_state_json(
  self : Adagrad,
  payload : String,
) -> Unit raise @core.TorchError {
  let obj = state_object(payload)
  require_kinds(state_string(obj, "kind"), "adagrad")
  require_close(state_number(obj, "lr_decay"), self.lr_decay, "lr_decay")
  require_close(
    state_number(obj, "weight_decay"),
    self.weight_decay,
    "weight_decay",
  )
  require_close(state_number(obj, "eps"), self.eps, "eps")
  require_lr_scale(obj, self.lr_scale)
  let sum_squares = state_buffers(obj, "sum_squares")
  check_buffer_layout(sum_squares, self.params, "sum_squares")
  check_second_moment(sum_squares, "sum_squares")
  for i in 0..<sum_squares.length() {
    for j in 0..<sum_squares[i].length() {
      self.sum_squares[i][j] = sum_squares[i][j]
    }
  }
  self.steps = state_steps(obj)
  self.lr = state_lr(obj)
}
