///|
/// S174: `check_buffer_layout` counted the numbers in a restored buffer and never
/// looked at them. RMSprop had one value judge of its own (`square_avg` must not
/// be negative); Adam's `v` — the same second moment under a different name — had
/// none, so `"v":[[-1.0]]` was accepted and the next step wrote `NaN` into the
/// parameter.
///
/// The step counter had the mirror-image gap: `steps < 0.0` let `1e999` through,
/// `+inf < 0.0` is false, and `inf.to_int()` saturates to 2147483647 — a
/// checkpoint claiming two billion steps, after which Adam's bias correction sits
/// at 1 forever.
///
/// What is judged here is **sign only**, and that line is the point: S64
/// (`optim/nonfinite_state_wbtest.mbt`) pins the other half — after a divergence
/// the moments are the only record of it and must survive the round trip, so
/// `"NaN"` / `"Infinity"` stay readable. A negative moment cannot come out of
/// `step` at all, since squared gradients only ever add.
fn adam_v(v : String, steps : String) -> String {
  "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"adam\",\"steps\":" +
  steps +
  ",\"lr\":0.001,\"beta1\":0.9,\"beta2\":0.999,\"eps\":1e-08,\"weight_decay\":0.0," +
  "\"m\":[[0.0,0.0]],\"v\":[[" +
  v +
  ",1.0]]}"
}

///|
fn adam_m(m : String) -> String {
  "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"adam\",\"steps\":1,\"lr\":0.001," +
  "\"beta1\":0.9,\"beta2\":0.999,\"eps\":1e-08,\"weight_decay\":0.0," +
  "\"m\":[[" +
  m +
  ",0.0]],\"v\":[[1.0,1.0]]}"
}

///|
test "a negative second moment is refused by Adam as well as RMSprop" {
  let p = @tensor.ones([2], requires_grad=true)
  let bad = optim_error(() => {
    Adam::new([p]).load_state_json(adam_v("-1.0", "1"))
  })
  assert_true(bad == "optimizer state v[0][0] is negative")
  // The same sentence RMSprop already used for `square_avg`, now from one place.
  let rms = RMSprop::new([p])
  let payload = "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"rmsprop\",\"steps\":1," +
    "\"lr\":0.01,\"alpha\":0.99,\"eps\":1e-08,\"weight_decay\":0.0,\"momentum\":0.0," +
    "\"square_avg\":[[-1.0,1.0]],\"momentum_buffer\":[[0.0,0.0]]}"
  let same = optim_error(() => rms.load_state_json(payload))
  assert_true(same == "optimizer state square_avg[0][0] is negative")
}

///|
/// The first moment is signed: a negative `m` is an ordinary gradient direction,
/// so the sign check must not leak onto it.
test "a negative first moment is still ordinary" {
  let p = @tensor.ones([2], requires_grad=true)
  let opt = Adam::new([p])
  let r = optim_error(() => opt.load_state_json(adam_m("-0.5")))
  assert_true(r == "no error")
  assert_true(opt.m[0][0] == -0.5)
}

///|
test "a step count that an Int32 cannot hold is refused" {
  let p = @tensor.ones([2], requires_grad=true)
  let inf_steps = optim_error(() => {
    Adam::new([p]).load_state_json(adam_v("1.0", "1e999"))
  })
  assert_true(inf_steps == "optimizer state records Infinity steps")
  // Negatives keep the sentence they had, so the new bound did not replace it.
  let neg_steps = optim_error(() => {
    Adam::new([p]).load_state_json(adam_v("1.0", "-1"))
  })
  assert_true(neg_steps == "optimizer state records -1 steps")
}

///|
/// The other side of the line, pinned so a later `finite` check does not quietly
/// break S64: a diverged moment stays readable, and resuming from it keeps
/// producing the state it already reached rather than a fresh `NaN` out of
/// nowhere.
test "a diverged moment stays readable" {
  let p = @tensor.ones([2], requires_grad=true)
  let opt = Adam::new([p])
  let r = optim_error(() => opt.load_state_json(adam_v("1e999", "1")))
  assert_true(r == "no error")
  assert_true(opt.v[0][0] == 1.0 / 0.0)
  // `sqrt(inf)` is inf, so the update is zero: the parameter stays where it is.
  p.set_grad([1.0, 1.0])
  opt.step()
  assert_true(p.data[0] == 1.0)
}
