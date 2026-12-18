///|
/// S32: a state payload that does not describe *this* optimizer is refused.
///
/// The restore path reads a document written by another process -- possibly by
/// an older build, possibly edited by hand -- and has to decide whether it
/// describes the object it is being loaded into. There are three tiers of
/// refusal and they are deliberately different exceptions:
///
///   IoError         the document is not well formed as *state*: a field is
///                   missing or of the wrong kind. Nothing about the live
///                   optimizer can be checked, because the document does not say.
///   InvalidArgument the document is readable but describes an impossible or
///                   different object: a negative step count, a schedule whose
///                   rate is outside `(0, base]`.
///   (covered elsewhere) a hyperparameter that disagrees with the live object,
///                   which is the `require_close` family.
///
/// The distinction matters because the first is a broken file and the second is
/// a file that parses -- a reader who sees one or the other knows whether to
/// re-export or to look at what wrote it.

///|
/// A well-formed SGD payload for a single `[1]` parameter, with the fields the
/// refusals need switched off one at a time.
fn sprint32_sgd_payload(
  steps~ : Double = 0.0,
  with_kind~ : Bool = true,
  with_momentum~ : Bool = true,
  with_velocity~ : Bool = true,
) -> String {
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string("mtorch-optimizer/1"))
  if with_kind {
    obj.set("kind", @json.Json::string("sgd"))
  }
  if with_momentum {
    obj.set("momentum", @json.Json::number(0.0))
  }
  obj.set("weight_decay", @json.Json::number(0.0))
  obj.set("nesterov", @json.Json::string("false"))
  if with_velocity {
    obj.set(
      "velocity",
      @json.Json::array([@json.Json::array([@json.Json::number(0.0)])]),
    )
  }
  obj.set("steps", @json.Json::number(steps))
  obj.set("lr", @json.Json::number(0.1))
  @json.Json::object(obj).stringify()
}

///|
/// The same for RMSprop, whose buffers are named differently but have the same
/// `[parameters][...]` layout.
fn sprint32_rmsprop_payload(steps~ : Double = 0.0) -> String {
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string("mtorch-optimizer/1"))
  obj.set("kind", @json.Json::string("rmsprop"))
  obj.set("alpha", @json.Json::number(0.99))
  obj.set("eps", @json.Json::number(1.0e-8))
  obj.set("weight_decay", @json.Json::number(0.0))
  obj.set("momentum", @json.Json::number(0.0))
  let buffers = @json.Json::array([@json.Json::array([@json.Json::number(0.0)])])
  obj.set("square_avg", buffers)
  obj.set("momentum_buffer", buffers)
  obj.set("steps", @json.Json::number(steps))
  obj.set("lr", @json.Json::number(0.01))
  @json.Json::object(obj).stringify()
}

///|
/// A plateau document for a schedule built as `new(base, factor=0.5,
/// patience=1)`, with the two fields the refusals vary exposed.
fn sprint32_plateau_payload(
  current~ : Double = 0.1,
  seen~ : Double = 0.0,
) -> String {
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string("mtorch-plateau/1"))
  obj.set("base", @json.Json::number(0.1))
  obj.set("factor", @json.Json::number(0.5))
  obj.set("patience", @json.Json::number(1.0))
  obj.set("min_lr", @json.Json::number(0.0))
  obj.set("cooldown", @json.Json::number(0.0))
  obj.set("current", @json.Json::number(current))
  obj.set("best", @json.Json::number(1.0))
  obj.set("bad", @json.Json::number(0.0))
  obj.set("cooldown_left", @json.Json::number(0.0))
  obj.set("seen", @json.Json::number(seen))
  obj.set("reductions", @json.Json::number(0.0))
  @json.Json::object(obj).stringify()
}

///|
test "a state document missing a field says which field and where" {
  let p = @tensor.ones([1], requires_grad=true)
  let sgd = SGD::new([p], 0.1)
  let no_kind = try {
    sgd.load_state_json(sprint32_sgd_payload(with_kind=false))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(no_kind, "IoError: optimizer state has no string field kind")
  let no_momentum = try {
    sgd.load_state_json(sprint32_sgd_payload(with_momentum=false))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    no_momentum, "IoError: optimizer state has no numeric field momentum",
  )
  let no_velocity = try {
    sgd.load_state_json(sprint32_sgd_payload(with_velocity=false))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(no_velocity, "IoError: optimizer state has no array field velocity")
  // The whole payload loads once nothing is missing, so the three sentences above
  // are about the missing field and not about some unrelated defect.
  sgd.load_state_json(sprint32_sgd_payload())
  assert_eq(sgd.steps, 0)
}

///|
test "a negative step count is readable but impossible" {
  let p = @tensor.ones([1], requires_grad=true)
  let sgd = SGD::new([p], 0.1)
  let err = try {
    sgd.load_state_json(sprint32_sgd_payload(steps=-3.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "InvalidArgument: optimizer state records -3 steps")
  // RMSprop has the same guard on its own payload, because the count is the same
  // idea in both: how many steps the moments have seen.
  let rms = RMSprop::new([p], lr=0.01)
  let rms_err = try {
    rms.load_state_json(sprint32_rmsprop_payload(steps=-2.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(rms_err, "InvalidArgument: optimizer state records -2 steps")
  // Zero is a legitimate count: a fresh optimizer has taken no steps.
  rms.load_state_json(sprint32_rmsprop_payload(steps=0.0))
  assert_eq(rms.steps, 0)
}

///|
test "the plateau document must be an object with the right tag" {
  let plan = ReduceLROnPlateau::new(0.1, factor=0.5, patience=1)
  let not_object = try {
    plan.load_state_json("[]")
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(not_object, "IoError: plateau state must be a json object")
  let no_tag = try {
    plan.load_state_json("{}")
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(no_tag, "IoError: plateau state has no format tag")
  let wrong_tag = try {
    plan.load_state_json("{\"format\":\"mtorch-plateau/9\"}")
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    wrong_tag, "IoError: plateau format mtorch-plateau/9 is not mtorch-plateau/1",
  )
}

///|
test "the plateau rate must sit in (0, base]" {
  let plan = ReduceLROnPlateau::new(0.1, factor=0.5, patience=1)
  // Above the base rate: the schedule cannot have raised the rate on its own.
  let high = try {
    plan.load_state_json(sprint32_plateau_payload(current=0.5))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(high, "IoError: plateau rate 0.5 is outside (0, base]")
  // Zero would divide the next reduction by nothing.
  let zero = try {
    plan.load_state_json(sprint32_plateau_payload(current=0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(zero, "IoError: plateau rate 0 is outside (0, base]")
  // The base rate itself is inside the interval.
  plan.load_state_json(sprint32_plateau_payload(current=0.1))
  assert_eq(plan.current, 0.1)
}

///|
test "a plateau counter below zero is refused before it is truncated" {
  let plan = ReduceLROnPlateau::new(0.1, factor=0.5, patience=1)
  let err = try {
    plan.load_state_json(sprint32_plateau_payload(seen=-1.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "IoError: plateau state records a negative counter")
  // -0.5 would truncate to 0 and be accepted by an `Int32`-typed field, which is
  // why the check is on the number as read.
  let fractional = try {
    plan.load_state_json(sprint32_plateau_payload(seen=-0.5))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(fractional, "IoError: plateau state records a negative counter")
  // A legitimate counter restores, and is visible on the object.
  plan.load_state_json(sprint32_plateau_payload(seen=3.0))
  assert_eq(plan.seen, 3)
}
