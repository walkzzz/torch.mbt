///|
/// S64: the optimizer's moments have to survive the same round trip as the weights.
///
/// Adam's `m` and `v` are plain `Double` buffers, not tensors, so they are written
/// as bare JSON numbers — and `stringify` writes a non-finite number as the string
/// `"NaN"` / `"Infinity"`. `state_buffers` only accepted `Number`, so a run whose
/// moments went non-finite could not restore them, while the document it wrote was
/// well formed and said exactly what happened. Resume is the path that matters
/// here: after a divergence the moments are the only record of it.

///|
fn nonfinite_param() -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
}

///|
test "moments that went non-finite survive a state round trip" {
  let p = nonfinite_param()
  let adam = Adam::new([p], lr=1.0e-3)
  p.set_grad([0.0 / 0.0, 0.5])
  adam.step()
  let payload = adam.state_json()
  let q = nonfinite_param()
  let restored = Adam::new([q], lr=1.0e-3)
  restored.load_state_json(payload)
  assert_eq(restored.steps, 1)
  assert_true(restored.m[0][0] != restored.m[0][0])
  assert_true(restored.v[0][0] != restored.v[0][0])
  assert_true(restored.m[0][1] == restored.m[0][1])
  // The weight that took the NaN gradient carries it too; the other one is finite.
  assert_true(p.data[0] != p.data[0])
  assert_true(p.data[1] == p.data[1])
}

///|
test "a velocity buffer that went non-finite survives an SGD round trip" {
  let p = nonfinite_param()
  let sgd = SGD::new([p], 1.0e-2, momentum=0.9)
  p.set_grad([1.0 / 0.0, 1.0])
  sgd.step()
  let payload = sgd.state_json()
  let q = nonfinite_param()
  let restored = SGD::new([q], 1.0e-2, momentum=0.9)
  restored.load_state_json(payload)
  assert_true(restored.velocity[0][0] == 1.0 / 0.0)
  assert_true(restored.velocity[0][1] == restored.velocity[0][1])
}

///|
test "a buffer entry that is neither a number nor a sentinel is still refused" {
  let p = nonfinite_param()
  let adam = Adam::new([p], lr=1.0e-3)
  let payload = adam
    .state_json()
    .replace(old="\"m\":[[0,0]]", new="\"m\":[[\"oops\",0]]")
  assert_true(payload.contains("\"oops\""))
  let message = try {
    let q = nonfinite_param()
    let restored = Adam::new([q], lr=1.0e-3)
    restored.load_state_json(payload)
    "no error"
  } catch {
    @core.IoError(m) => m
    _ => "other error"
  }
  assert_eq(message, "optimizer state buffer m holds a non-number")
}
