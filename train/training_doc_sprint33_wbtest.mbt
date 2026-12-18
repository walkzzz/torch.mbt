///|
/// S33: the training document is validated on the way in, and can be peeked at
/// without building a model.
///
/// A resume document glues a parameter checkpoint, an optimizer state and the
/// schedule position into one payload. Two properties matter and neither is
/// visible from the signature of `load`:
///
///   peek answers "which step, which rate" without a module. Waiting to restore
///   before asking means building the model -- dropout seeds, device placement --
///   just to read two integers, and it means the negative-number checks fire
///   after the weights were already overwritten.
///
///   the nesting is real. `optimizer_state()` hands back the inner
///   `mtorch-optimizer/1` document, and that document has to load into an
///   optimizer on its own; if the nesting lost a byte the combined restore would
///   still pass its own checks while the moments came back empty.

///|
/// A document with only the given fields, so each refusal can be reached without
/// depending on the writer.
fn sprint33_doc(fields : Array[(String, @json.Json)]) -> String {
  let obj : Map[String, @json.Json] = Map([])
  for pair in fields {
    obj.set(pair.0, pair.1)
  }
  @json.Json::object(obj).stringify()
}

///|
/// A document that is complete except for what the test removes.
fn sprint33_good(
  step~ : Double = 4.0,
  epoch~ : Double = 1.0,
  lr~ : Double = 0.05,
  with_tensors~ : Bool = true,
  with_step~ : Bool = true,
  with_optimizer~ : Bool = true,
) -> String {
  let fields : Array[(String, @json.Json)] = [
    ("format", @json.Json::string("mtorch-training/1")),
    ("epoch", @json.Json::number(epoch)),
    ("lr", @json.Json::number(lr)),
  ]
  if with_step {
    fields.push(("step", @json.Json::number(step)))
  }
  if with_tensors {
    fields.push(("tensors", @json.Json::array([])))
  }
  if with_optimizer {
    fields.push(("optimizer", @json.Json::string("{}")))
  }
  sprint33_doc(fields)
}

///|
fn sprint33_model() -> &@nn.Module raise @core.TorchError {
  @nn.Sequential::new([@nn.Linear::new(2, 2, seed=5180)])
}

///|
test "the document must be an object carrying this tag" {
  let not_object = try {
    ignore(peek("[]"))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(not_object, "IoError: training state must be a json object")
  let no_tag = try {
    ignore(peek("{}"))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(no_tag, "IoError: training state has no format tag")
  let wrong = try {
    ignore(peek("{\"format\":\"mtorch-training/9\"}"))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    wrong, "IoError: training state format mtorch-training/9 is not mtorch-training/1",
  )
}

///|
test "peek names the field it could not find" {
  let no_tensors = try {
    ignore(peek(sprint33_good(with_tensors=false)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(no_tensors, "IoError: training state has no tensor list")
  // With the tensor list present, `step` is the next thing read, and it has to be
  // a number: a missing one and a string one are the same refusal.
  let no_step = try {
    ignore(peek(sprint33_good(with_step=false)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(no_step, "IoError: training state has no numeric field step")
  let string_step = try {
    ignore(
      peek(
        sprint33_doc([
          ("format", @json.Json::string("mtorch-training/1")),
          ("tensors", @json.Json::array([])),
          ("step", @json.Json::string("4")),
          ("epoch", @json.Json::number(1.0)),
          ("lr", @json.Json::number(0.05)),
          ("optimizer", @json.Json::string("{}")),
        ]),
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(string_step, "IoError: training state has no numeric field step")
  let no_optimizer = try {
    ignore(peek(sprint33_good(with_optimizer=false)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    no_optimizer, "IoError: training state has no string field optimizer",
  )
}

///|
test "peek refuses a document that records impossible counters" {
  let bad_step = try {
    ignore(peek(sprint33_good(step=-3.0)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(bad_step, "InvalidArgument: training state records -3 steps")
  let bad_epoch = try {
    ignore(peek(sprint33_good(epoch=-2.0)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(bad_epoch, "InvalidArgument: training state records -2 epochs")
  let bad_lr = try {
    ignore(peek(sprint33_good(lr=0.0)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(bad_lr, "InvalidArgument: training state records lr=0")
  // A good document reads back its own numbers.
  let state = peek(sprint33_good(step=7.0, epoch=3.0, lr=0.02))
  assert_eq(state.step(), 7)
  assert_eq(state.epoch(), 3)
  assert_eq(state.lr(), 0.02)
  assert_eq(state.tensors(), 0)
}

///|
test "save refuses a negative epoch before it writes anything" {
  let model = sprint33_model()
  let opt = @optim.SGD::new(model.parameters(), 0.1)
  let err = try {
    ignore(
      save(model, (opt : &@optim.OptimizerState), step=1, epoch=-1, lr=0.1),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "InvalidArgument: training epoch must not be negative")
  // epoch 0 is a legitimate first save, so the guard is about the sign only.
  let payload = save(
    model,
    (opt : &@optim.OptimizerState),
    step=0,
    epoch=0,
    lr=0.1,
  )
  assert_eq(peek(payload).epoch(), 0)
}

///|
test "the nested optimizer payload loads into an optimizer on its own" {
  let model = sprint33_model()
  let params = model.parameters()
  let opt = @optim.SGD::new(params, 0.1)
  opt.step()
  let payload = save(
    model,
    (opt : &@optim.OptimizerState),
    step=1,
    epoch=0,
    lr=0.1,
  )
  let state = peek(payload)
  // The inner payload is the optimizer's own document, not a re-wrapping: a fresh
  // optimizer can consume it directly, which is what lets a caller restore the
  // moments without going through `load`.
  let fresh = @optim.SGD::new(params, 0.1)
  fresh.load_state_json(state.optimizer_state())
  assert_eq(fresh.steps, 1)
  // Restoring the whole document lands on the same step count.
  let target = @optim.SGD::new(params, 0.1)
  let restored = load(model, (target : &@optim.OptimizerState), payload)
  assert_eq(restored.step(), 1)
  assert_eq(target.steps, 1)
}

///|
test "a document without a curve or a schedule says so instead of returning empty" {
  let model = sprint33_model()
  let opt = @optim.SGD::new(model.parameters(), 0.1)
  let payload = save(
    model,
    (opt : &@optim.OptimizerState),
    step=2,
    epoch=1,
    lr=0.05,
  )
  let no_history = try {
    ignore(load_history(payload))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(no_history, "IoError: training state has no history section")
  let plan = @optim.ReduceLROnPlateau::new(0.05, factor=0.5, patience=1)
  let no_plateau = try {
    load_plateau(payload, plan)
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(no_plateau, "IoError: training state has no plateau section")
}

///|
test "both optional sections travel in the same document and come back" {
  let model = sprint33_model()
  let opt = @optim.SGD::new(model.parameters(), 0.1)
  let bare = save(
    model,
    (opt : &@optim.OptimizerState),
    step=9,
    epoch=2,
    lr=0.025,
  )
  let curve = History::new()
  ignore(curve.append(loss=0.7, metric=0.5))
  ignore(curve.append(loss=0.4, metric=0.8))
  let plan = @optim.ReduceLROnPlateau::new(0.05, factor=0.5, patience=1)
  let with_sections = save(
    model,
    (opt : &@optim.OptimizerState),
    step=9,
    epoch=2,
    lr=0.025,
    history=curve,
    plateau=plan,
  )
  assert_true(with_sections.length() > bare.length())
  // The curve reads back as itself, metrics included, so the reader is not
  // silently dropping the optional column.
  let read_back = load_history(with_sections)
  assert_eq(read_back.length(), 2)
  assert_eq(read_back.loss_at(0), 0.7)
  assert_true(read_back.metric_at(0) == Some(0.5))
  assert_true(read_back.metric_at(1) == Some(0.8))
  // The schedule is written into the object the loop already holds, so the
  // reference driving the next epoch is the one that gets the restored rate.
  let restored_plan = @optim.ReduceLROnPlateau::new(
    0.05,
    factor=0.5,
    patience=1,
  )
  load_plateau(with_sections, restored_plan)
  assert_eq(restored_plan.current, 0.05)
  assert_eq(restored_plan.reductions(), 0)
}
