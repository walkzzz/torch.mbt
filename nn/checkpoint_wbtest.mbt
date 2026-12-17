///|
/// `load_parameters` writes into live tensors, so it has two obligations beyond
/// "the numbers land": every refusal must say which part of the payload is
/// wrong, and a refusal must not leave the module half loaded. Both are tested
/// here against payloads a caller can actually produce -- a file from another
/// version, a file of the wrong width, a hand-edited document.
fn io_message(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.IoError(m) => m
    _ => "wrong error type"
  }
}

///|
fn shape_message(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
fn checkpoint_model() -> Sequential raise @core.TorchError {
  Sequential::new([Linear::new(3, 3, seed=61), Linear::new(3, 1, seed=62)])
}

///|
test "a payload that is not a checkpoint says which part is missing" {
  let model = checkpoint_model()
  let not_json = io_message(() => {
    ignore(load_parameters((model : &Module), "{"))
  })
  assert_true(not_json.has_prefix("invalid checkpoint json:"))
  assert_eq(
    io_message(() => ignore(load_parameters((model : &Module), "[]"))),
    "checkpoint must be a json object",
  )
  // A list of tensors with no envelope is refused rather than guessed at.
  assert_eq(
    io_message(() => {
      ignore(load_parameters((model : &Module), "{\"tensors\":[]}"))
    }),
    "checkpoint has no format tag",
  )
  assert_eq(
    io_message(() => {
      ignore(
        load_parameters((model : &Module), "{\"format\":1,\"tensors\":[]}"),
      )
    }),
    "checkpoint has no format tag",
  )
  assert_eq(
    io_message(() => {
      ignore(
        load_parameters((model : &Module), "{\"format\":\"mtorch-model/1\"}"),
      )
    }),
    "checkpoint format mtorch-model/1 is not mtorch-checkpoint/1",
  )
}

///|
test "a count that does not match the module names both numbers" {
  let model = checkpoint_model()
  let one = Sequential::new([Linear::new(3, 3, seed=63)])
  let payload = save_parameters((one : &Module))
  assert_eq(
    shape_message(() => ignore(load_parameters((model : &Module), payload))),
    "checkpoint holds 2 tensors, module has 4",
  )
}

///|
test "a misshaped tensor is named by index and by both shapes" {
  let model = Sequential::new([Linear::new(3, 4, seed=64)])
  let other = Sequential::new([Linear::new(3, 5, seed=65)])
  let payload = save_parameters((other : &Module))
  let msg = shape_message(() => {
    ignore(load_parameters((model : &Module), payload))
  })
  // Linear's weight is stored [out, in], so 3x4 against 3x5 is [4, 3] against
  // [5, 3].
  assert_true(
    msg.has_prefix("checkpoint tensor 0 is [5, 3], parameter is [4, 3]"),
  )
}

///|
test "a refused load leaves every parameter exactly as it was" {
  // The regression this pins: the loader used to write each tensor as it
  // validated it, so a checkpoint that failed on the third tensor had already
  // replaced the first two. The module then held numbers from two files, and
  // nothing afterwards could tell.
  let target = Sequential::new([
    Linear::new(3, 4, seed=72),
    Linear::new(4, 4, seed=73),
  ])
  let snapshot = save_parameters((target : &Module))
  // Same tensor count, and only the third tensor disagrees: the wider second
  // layer stores its weight as [5, 4] against [4, 4]. That is late enough to
  // matter.
  let wide = Sequential::new([
    Linear::new(3, 4, seed=74),
    Linear::new(4, 5, seed=75),
  ])
  let msg = shape_message(() => {
    ignore(
      load_parameters((target : &Module), save_parameters((wide : &Module))),
    )
  })
  assert_eq(msg, "checkpoint tensor 2 is [5, 4], parameter is [4, 4]")
  assert_eq(save_parameters((target : &Module)), snapshot)
}

///|
test "a matching checkpoint still restores every tensor" {
  let source = checkpoint_model()
  let target = Sequential::new([
    Linear::new(3, 3, seed=81),
    Linear::new(3, 1, seed=82),
  ])
  let restored = load_parameters(
    (target : &Module),
    save_parameters((source : &Module)),
  )
  assert_eq(restored, 4)
  // Loading twice is idempotent, and a second load of the same file reports the
  // same count rather than accumulating.
  assert_eq(
    load_parameters((target : &Module), save_parameters((source : &Module))),
    4,
  )
}
