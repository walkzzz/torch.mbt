///|
/// A training document has to survive the trip back. The `lr` field is written
/// as a JSON number, and JSON numbers cannot carry `NaN` or `±inf`, so the
/// writer emits the string sentinels `"NaN"` / `"Infinity"` instead — and the
/// reader `document_number` only accepts `Json::Number`. A non-finite rate
/// therefore produced a checkpoint that the same library could not open again:
/// `save` wrote it, `peek` refused it.
///
/// `save` tested `lr <= 0.0`, which a `NaN` passes (every comparison against a
/// `NaN` is false), and `+inf` passes it too. The range is now written
/// positively and bounded above, so a document can only be written with a rate
/// the reader can take back.

///|
fn s90_model() -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(4, 6, seed=0),
    @nn.Linear::new(6, 2, seed=1),
  ])
}

///|
fn s90_error(f : () -> String raise @core.TorchError) -> String {
  try {
    ignore(f())
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.ShapeMismatch(m) => "ShapeMismatch: " + m
    @core.IoError(m) => "IoError: " + m
    _ => "other"
  }
}

///|
test "save refuses a rate it could not write back" {
  let model = s90_model()
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  let nan = 0.0 / 0.0
  let inf = 1.0 / 0.0
  let seen : Array[String] = []
  for lr in [nan, inf, -inf, 0.0, -1.0] {
    seen.push(
      s90_error(() => {
        ignore(
          save(
            (model : &@nn.Module),
            (opt : &@optim.OptimizerState),
            step=1,
            epoch=0,
            lr~,
          ),
        )
        ""
      }),
    )
  }
  assert_eq(seen, [
    "InvalidArgument: training learning rate must be finite and positive", "InvalidArgument: training learning rate must be finite and positive",
    "InvalidArgument: training learning rate must be finite and positive", "InvalidArgument: training learning rate must be finite and positive",
    "InvalidArgument: training learning rate must be finite and positive",
  ])
}

///|
test "a finite rate still round-trips, and the sentinel stays unreadable" {
  let model = s90_model()
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  let rates = [0.1, 1.0e-4, 3.0]
  let seen : Array[Double] = []
  for lr in rates {
    let payload = save(
      (model : &@nn.Module),
      (opt : &@optim.OptimizerState),
      step=1,
      epoch=0,
      lr~,
    )
    seen.push(peek(payload).lr())
  }
  assert_eq(seen, rates)
  // The document a non-finite rate used to produce is still refused on the way
  // back, with the reader's own message. This is the half that always worked;
  // it is pinned so the writer's guard cannot be "fixed" by loosening the reader.
  let poisoned = "{\"format\":\"mtorch-training/1\",\"step\":1,\"epoch\":0," +
    "\"lr\":\"NaN\",\"tensors\":[],\"optimizer\":\"\"}"
  let back = s90_error(() => {
    ignore(peek(poisoned))
    ""
  })
  assert_eq(back, "IoError: training state has no numeric field lr")
}
