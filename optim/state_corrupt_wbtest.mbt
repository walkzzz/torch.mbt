///|
/// A checkpoint that has been edited by hand, or written by another tool, must be
/// refused with a message that names the field: every one of these payloads is
/// plausible enough that a silent acceptance would show up much later as a run
/// that trains strangely.  These are the branches the round-trip tests never
/// reach, because a round trip only ever hands the loader its own output.
fn bad_argument(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
}

///|
fn broken_payload(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.IoError(msg) => msg
    _ => "wrong error type"
  }
}

///|
fn adam_payload(extra : String) -> String {
  "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"adam\",\"steps\":1,\"lr\":0.001," +
  "\"beta1\":0.9,\"beta2\":0.999,\"eps\":1e-08,\"weight_decay\":0.0," +
  extra +
  "}"
}

///|
test "a payload that is not a json object is refused before any field is read" {
  let p = @tensor.ones([1])
  let opt = Adam::new([p])
  assert_eq(
    broken_payload(() => opt.load_state_json("[]")),
    "optimizer state must be a json object",
  )
  let not_json = broken_payload(() => opt.load_state_json("{\"format\":"))
  assert_true(not_json.has_prefix("invalid optimizer state json:"))
}

///|
test "a payload without a format tag or with a foreign one is refused" {
  let p = @tensor.ones([1])
  let opt = Adam::new([p])
  assert_eq(
    broken_payload(() => opt.load_state_json("{}")),
    "optimizer state has no format tag",
  )
  assert_eq(
    broken_payload(() => {
      opt.load_state_json("{\"format\":\"mtorch-optimizer/2\"}")
    }),
    "optimizer state format mtorch-optimizer/2 is not mtorch-optimizer/1",
  )
}

///|
/// AdamW state loaded into plain Adam would silently change what weight decay
/// means, so the kind is compared before any moment is copied.
test "state written by another optimizer kind is refused" {
  let p = @tensor.ones([1])
  let opt = Adam::new([p])
  let payload = adam_payload("\"m\":[[1.0]],\"v\":[[1.0]]")
  let as_sgd = payload.replace(old="\"kind\":\"adam\"", new="\"kind\":\"sgd\"")
  assert_eq(
    bad_argument(() => opt.load_state_json(as_sgd)),
    "optimizer state is sgd but this optimizer is adam",
  )
}

///|
test "a hyperparameter that does not match the live optimizer is named" {
  let p = @tensor.ones([1])
  let opt = Adam::new([p])
  let payload = adam_payload("\"m\":[[1.0]],\"v\":[[1.0]]")
  let other_beta = payload.replace(old="\"beta1\":0.9", new="\"beta1\":0.8")
  assert_eq(
    bad_argument(() => opt.load_state_json(other_beta)),
    "optimizer state beta1=0.8 does not match this optimizer's 0.9",
  )
}

///|
test "buffers that do not match the parameters are refused at three depths" {
  let p = @tensor.ones([2])
  let opt = Adam::new([p])
  // A scalar where a row belongs.
  assert_eq(
    broken_payload(() => {
      opt.load_state_json(adam_payload("\"m\":[1.0],\"v\":[[1.0,2.0]]"))
    }),
    "optimizer state buffer m must be an array of arrays",
  )
  // A string where a number belongs.
  assert_eq(
    broken_payload(() => {
      opt.load_state_json(
        adam_payload("\"m\":[[\"1.0\",2.0]],\"v\":[[1.0,2.0]]"),
      )
    }),
    "optimizer state buffer m holds a non-number",
  )
  // The right shape with the wrong number of rows.
  assert_eq(
    bad_argument(() => opt.load_state_json(adam_payload("\"m\":[],\"v\":[]"))),
    "optimizer state has 0 entries under m but there are 1 parameters",
  )
  // The right row count with the wrong row length: this is the case a shape check
  // on the row count alone would let through.
  assert_eq(
    bad_argument(() => {
      opt.load_state_json(adam_payload("\"m\":[[1.0]],\"v\":[[1.0,2.0]]"))
    }),
    "optimizer state m[0] has 1 values but the parameter has 2",
  )
}

///|
/// A negative step count would make the bias correction `1 - beta^t` divide by a
/// negative number; the value is only ever written by `step`, so it is evidence
/// of an edited file.
test "a negative step count is refused" {
  let p = @tensor.ones([2])
  let opt = Adam::new([p])
  let payload = adam_payload("\"m\":[[1.0,2.0]],\"v\":[[1.0,2.0]]").replace(
    old="\"steps\":1",
    new="\"steps\":-1",
  )
  let msg = bad_argument(() => opt.load_state_json(payload))
  assert_true(msg.has_prefix("optimizer state records"))
}

///|
test "lr_scale payloads are checked in all four ways they can disagree" {
  let a = @tensor.ones([1])
  let b = @tensor.ones([1])
  let scaled = Adam::new([a, b], lr_scale=[0.5, 1.0])
  let buffers = "\"m\":[[1.0],[1.0]],\"v\":[[1.0],[1.0]]"
  // Not an array at all.
  assert_eq(
    broken_payload(() => {
      scaled.load_state_json(adam_payload(buffers + ",\"lr_scale\":1"))
    }),
    "optimizer state lr_scale must be an array",
  )
  // An array holding something that is not a number.
  assert_eq(
    broken_payload(() => {
      scaled.load_state_json(
        adam_payload(buffers + ",\"lr_scale\":[\"x\",1.0]"),
      )
    }),
    "optimizer state lr_scale holds a non-number",
  )
  // The wrong number of entries for this optimizer's parameters.
  assert_eq(
    bad_argument(() => {
      scaled.load_state_json(adam_payload(buffers + ",\"lr_scale\":[0.5]"))
    }),
    "optimizer state has 1 lr_scale entries for 2 parameters",
  )
  // A payload written before scales existed, restored into a scaled optimizer.
  assert_eq(
    bad_argument(() => scaled.load_state_json(adam_payload(buffers))),
    "optimizer state predates lr_scale but this optimizer uses 0.5 at index 0",
  )
  // The same length, the same positions, a different ratio.
  assert_eq(
    bad_argument(() => {
      scaled.load_state_json(adam_payload(buffers + ",\"lr_scale\":[0.25,1.0]"))
    }),
    "optimizer state lr_scale[0]=0.25 does not match this optimizer's 0.5",
  )
}

///|
test "a negative square average is refused rather than rooted" {
  let p = @tensor.ones([1])
  let opt = RMSprop::new([p])
  let payload = "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"rmsprop\",\"steps\":1,\"lr\":0.01," +
    "\"alpha\":0.99,\"eps\":1e-08,\"weight_decay\":0.0,\"momentum\":0.0," +
    "\"square_avg\":[[-1.0]],\"momentum_buffer\":[[0.0]]}"
  assert_eq(
    bad_argument(() => opt.load_state_json(payload)),
    "optimizer state square_avg[0][0] is negative",
  )
}

///|
/// Nesterov changes the direction of the update, not just its size, so a payload
/// taken from the other configuration cannot be reused.
test "sgd state taken with nesterov is refused by a plain sgd" {
  let p = @tensor.ones([1])
  let opt = SGD::new([p], 0.1)
  let payload = "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"sgd\",\"steps\":1,\"lr\":0.1," +
    "\"momentum\":0.0,\"weight_decay\":0.0,\"nesterov\":\"true\",\"velocity\":[[1.0]]}"
  assert_eq(
    bad_argument(() => opt.load_state_json(payload)),
    "optimizer state was taken with nesterov=true",
  )
}
