///|
/// S177: a fractional counter used to load as its floor — `"steps": 1.9` became
/// step 1, `"seen": 2.7` became seen 2, with no error. `to_int()` truncates, and
/// the range check that 0.1.330–0.1.332 added only covered saturation.
///
/// The three readers now share `@core.count_fits_int32`, and the refusals reuse
/// the sentences each of them already had, so nothing new has to be learned to
/// read them.
fn s177_adam(steps : String) -> String {
  "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"adam\",\"steps\":" +
  steps +
  ",\"lr\":0.001,\"beta1\":0.9,\"beta2\":0.999,\"eps\":1e-08,\"weight_decay\":0.0," +
  "\"m\":[[0.0]],\"v\":[[1.0]]}"
}

///|
test "a fractional optimizer step is refused rather than truncated" {
  let p = @tensor.ones([1], requires_grad=true)
  let opt = Adam::new([p])
  let r = optim_error(() => opt.load_state_json(s177_adam("1.9")))
  assert_true(r == "optimizer state records 1.9 steps")
  // Nothing was written: the counter is still where it was.
  assert_true(opt.steps == 0)
  // The integral value next to it still loads, so the check is about the
  // fraction and not about the field.
  let ok = optim_error(() => opt.load_state_json(s177_adam("3")))
  assert_true(ok == "no error")
  assert_true(opt.steps == 3)
}

///|
test "a fractional plateau counter is refused too" {
  let sched = ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
  let doc = sched.state_json().replace(old="\"seen\":0,", new="\"seen\":2.7,")
  let restored = ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
  let r = optim_error(() => restored.load_state_json(doc))
  assert_true(r == "plateau state records seen=2.7")
  assert_true(restored.seen() == 0)
}
