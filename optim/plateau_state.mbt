///|
/// Persists the plateau schedule's state.
///
/// Weight and optimizer documents restore a run to the numbers it had, but the
/// schedule that decided those numbers is a separate object, and a resumed run
/// that rebuilds it from scratch would restart at the base rate -- undoing every
/// reduction the first half of the run had already made. The document therefore
/// carries the rate in force, the best metric, the bad-epoch counter and the
/// reduction count.
///
/// The hyperparameters travel too, and must match the object they are loaded into.
/// A schedule resumed with a different `factor` is not the same schedule, and
/// quietly accepting the mismatch would make the two halves of the run
/// incomparable while looking perfectly fine.
let plateau_format : String = "mtorch-plateau/1"

///|
pub fn ReduceLROnPlateau::state_json(self : ReduceLROnPlateau) -> String {
  self.state_json_value().stringify()
}

///|
/// The same document as `state_json`, as a value rather than text.
///
/// Kept next to the writer because the two must agree: `training_state.save` embeds
/// the schedule in the run document, and doing that by writing a string and parsing
/// it back would add a round trip whose only failure mode is the two halves of this
/// package disagreeing about their own format.
pub fn ReduceLROnPlateau::state_json_value(
  self : ReduceLROnPlateau,
) -> @json.Json {
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string(plateau_format))
  obj.set("base", @json.Json::number(self.base))
  obj.set("factor", @json.Json::number(self.factor))
  obj.set("patience", @json.Json::number(self.patience.to_double()))
  obj.set("min_lr", @json.Json::number(self.min_lr))
  obj.set("cooldown", @json.Json::number(self.cooldown.to_double()))
  obj.set("current", @json.Json::number(self.current))
  obj.set("best", @json.Json::number(self.best))
  obj.set("bad", @json.Json::number(self.bad.to_double()))
  obj.set("cooldown_left", @json.Json::number(self.cooldown_left.to_double()))
  obj.set("seen", @json.Json::number(self.seen.to_double()))
  obj.set("reductions", @json.Json::number(self.reductions.to_double()))
  @json.Json::object(obj)
}

///|
fn plateau_number(
  obj : Map[String, @json.Json],
  key : String,
) -> Double raise @core.TorchError {
  if obj.get(key) is Some(@json.Json::Number(n, ..)) {
    n
  } else {
    raise @core.IoError("plateau state has no numeric field \{key}")
  }
}

///|
fn plateau_require(
  label : String,
  recorded : Double,
  current : Double,
) -> Unit raise @core.TorchError {
  if recorded != current {
    raise @core.IoError(
      "plateau \{label} in the document is \{recorded}, this schedule has \{current}",
    )
  }
}

///|
/// Restores the schedule in place from a document written by `state_json`.
pub fn ReduceLROnPlateau::load_state_json(
  self : ReduceLROnPlateau,
  payload : String,
) -> Unit raise @core.TorchError {
  let parsed = @json.parse(payload) catch {
    e => raise @core.IoError("invalid plateau json: \{e.to_string()}")
  }
  let obj = if parsed is Object(fields) {
    fields
  } else {
    raise @core.IoError("plateau state must be a json object")
  }
  let tag = if obj.get("format") is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("plateau state has no format tag")
  }
  if tag != plateau_format {
    raise @core.IoError("plateau format \{tag} is not \{plateau_format}")
  }
  plateau_require("base", plateau_number(obj, "base"), self.base)
  plateau_require("factor", plateau_number(obj, "factor"), self.factor)
  plateau_require(
    "patience",
    plateau_number(obj, "patience"),
    self.patience.to_double(),
  )
  plateau_require("min_lr", plateau_number(obj, "min_lr"), self.min_lr)
  plateau_require(
    "cooldown",
    plateau_number(obj, "cooldown"),
    self.cooldown.to_double(),
  )
  let current = plateau_number(obj, "current")
  if current <= 0.0 || current > self.base {
    raise @core.IoError("plateau rate \{current} is outside (0, base]")
  }
  let seen = plateau_number(obj, "seen")
  let bad = plateau_number(obj, "bad")
  let cooldown_left = plateau_number(obj, "cooldown_left")
  let reductions = plateau_number(obj, "reductions")
  // Two shapes of bad counter, two sentences. A negative one is a document that
  // was edited or written by another tool and keeps the `IoError` it has had
  // since 0.1.32; a value that a `to_int()` would saturate — `+inf`, or any
  // finite number above `Int32` — is the one that used to slip through, because
  // `x < 0.0` is false for both.
  //
  // What saturating does downstream: `bad` above `patience` is true forever, so
  // a resumed run cut the rate on its first worse epoch and kept cutting to
  // `min_lr`; a saturated `cooldown_left` or `reductions` did the reverse and
  // stopped any further reduction for good. The name travels in the message
  // because "a negative counter" cannot say which of the four was wrong.
  if seen < 0.0 || bad < 0.0 || cooldown_left < 0.0 || reductions < 0.0 {
    raise @core.IoError("plateau state records a negative counter")
  }
  if !@core.count_fits_int32(seen) {
    raise @core.InvalidArgument("plateau state records seen=\{seen}")
  }
  if !@core.count_fits_int32(bad) {
    raise @core.InvalidArgument("plateau state records bad=\{bad}")
  }
  if !@core.count_fits_int32(cooldown_left) {
    raise @core.InvalidArgument(
      "plateau state records cooldown_left=\{cooldown_left}",
    )
  }
  if !@core.count_fits_int32(reductions) {
    raise @core.InvalidArgument(
      "plateau state records reductions=\{reductions}",
    )
  }
  self.current = current
  self.best = plateau_number(obj, "best")
  self.seen = seen.to_int()
  self.bad = bad.to_int()
  self.cooldown_left = cooldown_left.to_int()
  self.reductions = reductions.to_int()
}
