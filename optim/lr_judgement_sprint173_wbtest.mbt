///|
/// S173: a learning rate is the one hyperparameter a checkpoint is allowed to
/// change, and it was the one the restore path never judged.
///
/// Every other field goes through `require_close` — restoring `momentum`,
/// `weight_decay`, `eps`, `beta1`, `beta2` or `lr_scale` into an optimizer built
/// with different values is refused. `lr` is read straight in, because a schedule
/// moves it during training. Being movable is not the same as being unchecked:
///
/// ```
/// SGD::new(lr = -0.5)                  -> refused
/// load_state_json({"lr": -0.5})        -> accepted, next step 1.0 -> 1.5 on grad +1.0
/// load_state_json({"lr": 0.0})         -> accepted, parameter frozen
/// load_state_json({"lr": 1e999})       -> accepted, parameter becomes -inf
/// ```
///
/// The second half is the constructor's own gap: `!(lr > 0.0)` is true for
/// `+inf`, so all seven places that judged a rate let an infinite one through.
fn sgd_state(lr : String) -> String {
  "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"sgd\",\"steps\":1,\"lr\":" +
  lr +
  ",\"momentum\":0.0,\"weight_decay\":0.0,\"nesterov\":\"false\",\"velocity\":[[0.0]]}"
}

///|
fn adam_state(lr : String) -> String {
  "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"adam\",\"steps\":1,\"lr\":" +
  lr +
  ",\"beta1\":0.9,\"beta2\":0.999,\"eps\":1e-08,\"weight_decay\":0.0," +
  "\"m\":[[0.0]],\"v\":[[0.0]]}"
}

///|
fn rmsprop_state(lr : String) -> String {
  "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"rmsprop\",\"steps\":1,\"lr\":" +
  lr +
  ",\"alpha\":0.99,\"eps\":1e-08,\"weight_decay\":0.0,\"momentum\":0.0," +
  "\"square_avg\":[[0.0]],\"momentum_buffer\":[[0.0]]}"
}

///|
test "a restored learning rate is judged, in all three optimizers" {
  let expected = "optimizer state records lr=-0.5, which is not a usable learning rate"
  let p = @tensor.ones([1], requires_grad=true)
  let bad_sgd = optim_error(() => {
    SGD::new([p], 0.1).load_state_json(sgd_state("-0.5"))
  })
  assert_true(bad_sgd == expected)
  let bad_adam = optim_error(() => {
    Adam::new([p]).load_state_json(adam_state("-0.5"))
  })
  assert_true(bad_adam == expected)
  let bad_rms = optim_error(() => {
    RMSprop::new([p]).load_state_json(rmsprop_state("-0.5"))
  })
  assert_true(bad_rms == expected)
  // Infinity is refused on the same line, and reported as the value it is.
  let inf_sgd = optim_error(() => {
    SGD::new([p], 0.1).load_state_json(sgd_state("1e999"))
  })
  assert_true(
    inf_sgd ==
    "optimizer state records lr=Infinity, which is not a usable learning rate",
  )
}

///|
/// `0.0` is legal here even though the constructors refuse it: a cosine
/// schedule with `min_lr = 0` ends at zero, and resuming from that point is a
/// state the run really was in.
test "a restored rate of zero is legal, a negative one is not" {
  let p = @tensor.ones([1], requires_grad=true)
  let opt = SGD::new([p], 0.1)
  opt.load_state_json(sgd_state("0.0"))
  p.set_grad([1.0])
  opt.step()
  // Frozen, not reversed: the parameter is where it was.
  assert_true(p.data[0] == 1.0)
  // The same gradient at a positive rate moves it, so the line above is about
  // the rate and not about the step being skipped.
  let live = SGD::new([p], 0.5)
  p.set_grad([1.0])
  live.step()
  assert_true(p.data[0] == 0.5)
}

///|
test "an infinite learning rate is refused everywhere a rate enters" {
  let p = @tensor.ones([1], requires_grad=true)
  let inf = 1.0 / 0.0
  let sgd_ctor = optim_error(() => ignore(SGD::new([p], inf)))
  assert_true(sgd_ctor == "SGD learning rate must be finite")
  let adam_ctor = optim_error(() => ignore(Adam::new([p], lr=inf)))
  assert_true(adam_ctor == "Adam learning rate must be finite")
  let adamw_ctor = optim_error(() => ignore(adamw([p], lr=inf)))
  assert_true(adamw_ctor == "AdamW learning rate must be finite")
  let rms_ctor = optim_error(() => ignore(RMSprop::new([p], lr=inf)))
  assert_true(rms_ctor == "RMSprop learning rate must be finite")
  // The setter is judged as strictly as construction: a schedule computing `inf`
  // should stop here, not inside the first parameter update.
  let sgd_set = optim_error(() => SGD::new([p], 0.1).set_learning_rate(inf))
  assert_true(sgd_set == "SGD learning rate must be finite")
  let adam_set = optim_error(() => Adam::new([p]).set_learning_rate(inf))
  assert_true(adam_set == "Adam learning rate must be finite")
  let rms_set = optim_error(() => RMSprop::new([p]).set_learning_rate(inf))
  assert_true(rms_set == "RMSprop learning rate must be finite")
  // Zero and negatives keep their original sentence — the finite check was added
  // beside the positive one, not in place of it.
  let zero = optim_error(() => ignore(SGD::new([p], 0.0)))
  assert_true(zero == "SGD learning rate must be positive")
  let negative = optim_error(() => ignore(SGD::new([p], -0.5)))
  assert_true(negative == "SGD learning rate must be positive")
}
