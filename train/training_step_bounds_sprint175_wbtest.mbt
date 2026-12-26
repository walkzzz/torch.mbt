///|
/// S175: the two counters in a training document are `Int32` on the way out, and
/// the reader held each one to `x < 0.0` as its whole range check. That passes
/// `+inf` (every comparison against an infinity is decided, and `+inf < 0.0` is
/// false) and it passes every finite number above 2^31. `to_int()` then saturates
/// both to 2147483647:
///
/// ```
/// "step": 1e999   -> accepted, peeked step = 2147483647
/// "step": 3e9     -> accepted, peeked step = 2147483647
/// "epoch": 1e999  -> accepted, peeked epoch = 2147483647
/// "step": -5      -> refused
/// ```
///
/// The run then resumes at a position it never reached, and every schedule
/// reading that position — `WarmupCosineLR`'s `step / total`, `StepLR`'s
/// `step / step_size` — computes from it.
///
/// This is the same shape as the optimizer's own step counter fixed in 0.1.330;
/// the two files judge the same quantity and only one of them was repaired.
fn s175_model() -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([@nn.Linear::new(4, 2, seed=0)])
}

///|
fn s175_payload(step : String, epoch : String) -> String raise @core.TorchError {
  let model = s175_model()
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=0,
    epoch=0,
    lr=0.1,
  )
  .replace(old="\"step\":0", new="\"step\":" + step)
  .replace(old="\"epoch\":0", new="\"epoch\":" + epoch)
}

///|
fn s175_error(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "other error"
  }
}

///|
test "an infinite counter is refused rather than saturated" {
  let inf_step = s175_error(() => ignore(peek(s175_payload("1e999", "0"))))
  assert_true(inf_step == "training state records Infinity steps")
  let inf_epoch = s175_error(() => ignore(peek(s175_payload("0", "1e999"))))
  assert_true(inf_epoch == "training state records Infinity epochs")
}

///|
/// A number above 2^31 is finite, non-negative, and still cannot be a counter —
/// the `to_int()` that follows saturates it exactly like an infinity.
test "a finite counter above what an Int32 holds is refused too" {
  let big = s175_error(() => ignore(peek(s175_payload("3e9", "0"))))
  assert_true(big == "training state records 3000000000 steps")
  // Negatives keep their original sentence, so the new bound did not replace it.
  let negative = s175_error(() => ignore(peek(s175_payload("-5", "0"))))
  assert_true(negative == "training state records -5 steps")
}

///|
test "the largest counter an Int32 holds is still legal" {
  let doc = s175_payload("2147483647", "0")
  let state = peek(doc)
  assert_true(state.step() == 2147483647)
  assert_true(state.epoch() == 0)
  // One past it is the bound; the comparison is strict on the upper side.
  let over = s175_error(() => ignore(peek(s175_payload("2147483648", "0"))))
  assert_true(over == "training state records 2147483648 steps")
}
