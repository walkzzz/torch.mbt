///|
/// A training document has to survive the trip that matters: build, train, save,
/// rebuild, load, keep training, and land on the same numbers as a run that was
/// never interrupted.
///
/// The tests drive the optimizers with injected gradients rather than a real
/// loss: what is under test is the document, and a forward pass would only add a
/// dependency on `ops` for no extra coverage of the serialization path.

///|
fn tiny_model(seed : Int32) -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(4, 6, seed~),
    @nn.ReLU::new(),
    @nn.Linear::new(6, 2, seed=seed + 1),
  ])
}

///|
fn poke_grads(model : &@nn.Module, value : Double) -> Unit {
  for p in model.parameters() {
    p.set_grad(Array::make(p.numel(), value))
  }
}

///|
fn param_values(model : &@nn.Module) -> Array[Double] {
  let out : Array[Double] = []
  for p in model.parameters() {
    for v in p.data {
      out.push(v)
    }
  }
  out
}

///|
fn gap_between(a : Array[Double], b : Array[Double]) -> Double {
  let mut gap = 0.0
  for i in 0..<a.length() {
    gap = gap + (a[i] - b[i]).abs()
  }
  gap
}

///|
test "a saved document restores parameters and metadata" {
  let model = tiny_model(7)
  let opt = @optim.Adam::new(model.params(), lr=0.02)
  for _ in 0..<3 {
    poke_grads((model : &@nn.Module), 0.5)
    opt.step()
    opt.zero_grad()
  }
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=3,
    epoch=1,
    lr=0.02,
  )
  let state = peek(payload)
  assert_true(state.step() == 3)
  assert_true(state.epoch() == 1)
  assert_true((state.lr() - 0.02).abs() < 1.0e-15)
  assert_true(state.tensors() == model.params().length())
  // A freshly built module starts elsewhere; the document must move it to the
  // saved point exactly, not approximately.
  let restored = tiny_model(99)
  let restored_opt = @optim.Adam::new(restored.params(), lr=0.02)
  let loaded = load(
    (restored : &@nn.Module),
    (restored_opt : &@optim.OptimizerState),
    payload,
  )
  assert_true(loaded.step() == 3)
  assert_true(
    gap_between(
      param_values((model : &@nn.Module)),
      param_values((restored : &@nn.Module)),
    ) ==
    0.0,
  )
}

///|
test "a resumed run continues identically to one that never stopped" {
  let straight = tiny_model(21)
  let straight_opt = @optim.RMSprop::new(
    straight.params(),
    lr=0.02,
    momentum=0.5,
  )
  let broken = tiny_model(21)
  let broken_opt = @optim.RMSprop::new(broken.params(), lr=0.02, momentum=0.5)
  // Four steps before the interruption, two after.
  for _ in 0..<4 {
    poke_grads((straight : &@nn.Module), 0.3)
    straight_opt.step()
    straight_opt.zero_grad()
    poke_grads((broken : &@nn.Module), 0.3)
    broken_opt.step()
    broken_opt.zero_grad()
  }
  let payload = save(
    (broken : &@nn.Module),
    (broken_opt : &@optim.OptimizerState),
    step=4,
    epoch=0,
    lr=0.02,
  )
  // Tear the second run down completely: new module, new optimizer, same seed.
  let resumed = tiny_model(21)
  let resumed_opt = @optim.RMSprop::new(resumed.params(), lr=0.02, momentum=0.5)
  let state = load(
    (resumed : &@nn.Module),
    (resumed_opt : &@optim.OptimizerState),
    payload,
  )
  assert_true(state.step() == 4)
  for _ in 0..<2 {
    poke_grads((straight : &@nn.Module), 0.3)
    straight_opt.step()
    straight_opt.zero_grad()
    poke_grads((resumed : &@nn.Module), 0.3)
    resumed_opt.step()
    resumed_opt.zero_grad()
  }
  assert_true(
    gap_between(
      param_values((straight : &@nn.Module)),
      param_values((resumed : &@nn.Module)),
    ) ==
    0.0,
  )
}

///|
test "peeking leaves the model alone" {
  let model = tiny_model(11)
  let opt = @optim.SGD::new(model.params(), 0.05)
  poke_grads((model : &@nn.Module), 0.1)
  opt.step()
  opt.zero_grad()
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=1,
    epoch=0,
    lr=0.05,
  )
  let untouched = tiny_model(12)
  let before = param_values((untouched : &@nn.Module))
  let state = peek(payload)
  assert_true(state.tensors() == untouched.params().length())
  let after = param_values((untouched : &@nn.Module))
  assert_true(gap_between(before, after) == 0.0)
}

///|
test "loading into a module of a different size fails before writing" {
  let model = tiny_model(3)
  let opt = @optim.SGD::new(model.params(), 0.1)
  poke_grads((model : &@nn.Module), 0.2)
  opt.step()
  opt.zero_grad()
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=1,
    epoch=0,
    lr=0.1,
  )
  // Four tensors versus two: the count check has to fire, not the shape check of
  // the first tensor, so the message names the real problem.
  let small = @nn.Linear::new(4, 2, seed=1)
  let small_opt = @optim.SGD::new((small : &@nn.Module).parameters(), 0.1)
  let untouched = param_values((small : &@nn.Module))
  let message = try {
    load((small : &@nn.Module), (small_opt : &@optim.OptimizerState), payload)
    |> ignore
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(message.contains("4 tensors"))
  // Nothing was written: the small module still holds its own weights.
  assert_true(
    gap_between(untouched, param_values((small : &@nn.Module))) == 0.0,
  )
}

///|
test "a document from another optimizer kind is rejected" {
  let model = tiny_model(5)
  let adam = @optim.Adam::new(model.params(), lr=0.01)
  poke_grads((model : &@nn.Module), 0.4)
  adam.step()
  adam.zero_grad()
  let payload = save(
    (model : &@nn.Module),
    (adam : &@optim.OptimizerState),
    step=1,
    epoch=0,
    lr=0.01,
  )
  let other = tiny_model(5)
  let sgd = @optim.SGD::new(other.params(), 0.1)
  let message = try {
    load((other : &@nn.Module), (sgd : &@optim.OptimizerState), payload)
    |> ignore
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(message.contains("rmsprop") || message.contains("adam"))
}

///|
test "impossible metadata and foreign formats are rejected" {
  let model = tiny_model(2)
  let opt = @optim.SGD::new(model.params(), 0.1)
  let negative_step = try {
    save(
      (model : &@nn.Module),
      (opt : &@optim.OptimizerState),
      step=-1,
      epoch=0,
      lr=0.1,
    )
    |> ignore
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(negative_step.contains("negative"))
  let zero_lr = try {
    save(
      (model : &@nn.Module),
      (opt : &@optim.OptimizerState),
      step=0,
      epoch=0,
      lr=0.0,
    )
    |> ignore
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(zero_lr.contains("positive"))
  let foreign = try {
    peek("{\"format\":\"mtorch-checkpoint/1\",\"tensors\":[]}") |> ignore
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(foreign.contains("mtorch-training/1"))
  let broken = try {
    peek("not json") |> ignore
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(broken.contains("invalid"))
}
