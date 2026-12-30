///|
/// S298: `Adagrad` — the fourth optimizer, and the one whose accumulator is a
/// *sum* rather than a decayed average.
///
/// What each case pins, and why it is not a restatement of the code:
///   * the first step is `lr * g / (sqrt(g²) + eps)`, so with `g = 1` it moves by
///     `~lr` — the rate behaves as a step size, not a multiplier;
///   * the same gradient twice moves *less* the second time (`1/sqrt(2)` of it):
///     that shrinkage is the whole difference from RMSprop, and a coordinate that
///     saw no gradient must not shrink at all;
///   * `lr_decay` divides the rate by `1 + (step - 1) * lr_decay`, so with
///     `lr_decay = 1` the second step is exactly half the first;
///   * `initial_accumulator_value` seeds the accumulator, so the first step is
///     smaller than the same step from zero;
///   * `weight_decay` enters the gradient and is accumulated with it, while
///     `exempt_rank = 1` keeps a rank-1 bias out of the decay entirely;
///   * `lr_scale` scales the step per parameter;
///   * a state round trip resumes bit for bit, and a payload that disagrees with
///     the live optimizer is refused instead of applied.
///
/// The closed forms below are written with `1.0e-10` eps, the constructor default,
/// because the epsilon is inside the denominator and a test that dropped it would
/// agree with the code only by luck.

///|
fn s298_param(v : Double) -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data([v], [1], dtype=@core.F64, requires_grad=true)
}

///|
fn s298_close(a : Double, b : Double) -> Bool {
  (a - b).abs() < 1.0e-9
}

///|
test "first step moves by the rate when the gradient is one" {
  let p = s298_param(1.0)
  p.set_grad([1.0])
  let opt = Adagrad::new([p], lr=0.1)
  opt.step()
  // 1 - 0.1 * 1 / (sqrt(1) + 1e-10)
  assert_true(s298_close(p.data[0], 0.9))
  assert_eq(opt.learning_rate(), 0.1)
  assert_eq(opt.params().length(), 1)
}

///|
test "the accumulator makes the same gradient shrink step by step" {
  let p = s298_param(1.0)
  let opt = Adagrad::new([p], lr=0.1)
  let mut expected = 1.0
  for k in 1..<5 {
    p.set_grad([1.0])
    opt.step()
    expected = expected - 0.1 / k.to_double().sqrt()
    assert_true(s298_close(p.data[0], expected))
  }
}

///|
test "the accumulator keeps the square of the gradient, not the gradient" {
  // A gradient of 1 makes `g * g` and `g` the same number, which is why the case
  // above cannot tell them apart. With `g = 2` the second move is `lr * 2 / sqrt(8)`
  // if the accumulator squares (`sqrt(2)` after one step of 2 would be wrong on the
  // first step already), and `lr * 2 / 2` if it does not.
  let p = s298_param(1.0)
  let opt = Adagrad::new([p], lr=0.1)
  p.set_grad([2.0])
  opt.step()
  // acc = 4, so the first move is `0.1 * 2 / sqrt(4) = 0.1` — the whole rate.
  assert_true(s298_close(1.0 - p.data[0], 0.1))
  p.set_grad([2.0])
  opt.step()
  // acc = 8, so the second move is `0.1 * 2 / sqrt(8)` = half a rate.
  assert_true(s298_close(p.data[0], 0.9 - 0.2 / 8.0.sqrt()))
}

///|
test "a vanishing gradient still moves by the rate" {
  // `eps` sits outside the root, so `1e-6` against `eps = 1e-10` is still a full
  // step; inside the root it would be `sqrt(1e-12 + 1e-10)`, ten times smaller and
  // the coordinate would crawl instead of move. This is the case that separates the
  // two placements, and the reason PyTorch puts eps outside.
  let p = s298_param(1.0)
  let opt = Adagrad::new([p], lr=0.1)
  let g = 1.0e-6
  p.set_grad([g])
  opt.step()
  let travelled = 1.0 - p.data[0]
  assert_true(s298_close(travelled, 0.1 * (g / (g.abs() + 1.0e-10))))
  assert_true(travelled > 0.09)
}

///|
test "a coordinate with no gradient neither moves nor shrinks its rate" {
  let moving = s298_param(1.0)
  let still = s298_param(1.0)
  let opt = Adagrad::new([moving, still], lr=0.1)
  for _ in 0..<3 {
    moving.set_grad([1.0])
    opt.step()
  }
  assert_eq(still.data[0], 1.0)
  // 1 - 0.1 * (1/sqrt(1) + 1/sqrt(2) + 1/sqrt(3))
  assert_true(
    s298_close(
      moving.data[0],
      1.0 - 0.1 * (1.0 + 1.0 / 2.0.sqrt() + 1.0 / 3.0.sqrt()),
    ),
  )
}

///|
test "lr_decay halves the second step" {
  let p = s298_param(1.0)
  let opt = Adagrad::new([p], lr=0.1, lr_decay=1.0)
  p.set_grad([1.0])
  opt.step()
  let after_first = p.data[0]
  p.set_grad([1.0])
  opt.step()
  // step 2: clr = 0.1 / 2, accumulator = 2, so the move is 0.05 / sqrt(2).
  let second_move = after_first - p.data[0]
  assert_true(s298_close(second_move, 0.05 / 2.0.sqrt()))
}

///|
test "the decay counter advances even on a call with no gradients" {
  let p = s298_param(1.0)
  let opt = Adagrad::new([p], lr=0.1, lr_decay=0.5)
  for _ in 0..<2 {
    opt.step()
  }
  // Two gradient-free calls still move the shared counter (PyTorch keeps the count
  // per parameter instead, so a frozen parameter there resumes at its old rate).
  // Pinned here because it is a choice, not an accident: the third call divides by
  // 1 + 2 * 0.5, so one step of gradient 1 moves by 0.1 / 2.
  p.set_grad([1.0])
  opt.step()
  assert_true(s298_close(p.data[0], 0.95))
}

///|
test "the starting accumulator shrinks the first step" {
  let cold = s298_param(1.0)
  let warm = s298_param(1.0)
  let cold_opt = Adagrad::new([cold], lr=0.1)
  let warm_opt = Adagrad::new([warm], lr=0.1, initial_accumulator_value=9.0)
  cold.set_grad([1.0])
  warm.set_grad([1.0])
  cold_opt.step()
  warm_opt.step()
  // sqrt(9 + 1) = sqrt(10) against sqrt(1): the warm start moves ~3.16x less.
  assert_true(s298_close(warm.data[0], 1.0 - 0.1 / 10.0.sqrt()))
  assert_true(warm.data[0] > cold.data[0])
}

///|
test "weight decay is accumulated with the gradient and honours exempt_rank" {
  let w = @tensor.Tensor::from_data(
    [1.0],
    [1],
    dtype=@core.F64,
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [1.0],
    [1],
    dtype=@core.F64,
    requires_grad=true,
  )
  let decayed = Adagrad::new([w], lr=0.1, weight_decay=0.1)
  w.set_grad([0.0])
  decayed.step()
  // g = 0.1 * 1 = 0.1, acc = 0.01, move = 0.1 * 0.1 / (0.1 + 1e-10) = 0.1.
  assert_true(s298_close(w.data[0], 0.9))
  let exempt = Adagrad::new([b], lr=0.1, weight_decay=0.1, exempt_rank=1)
  b.set_grad([0.0])
  exempt.step()
  // Rank-1 parameters are left out of the decay, so a zero gradient is a zero
  // step — the accumulator stays at zero and nothing drifts.
  assert_eq(b.data[0], 1.0)
}

///|
test "lr_scale scales one parameter's step and not the other's" {
  let fast = s298_param(1.0)
  let slow = s298_param(1.0)
  let opt = Adagrad::new([fast, slow], lr=0.1, lr_scale=[1.0, 0.5])
  fast.set_grad([1.0])
  slow.set_grad([1.0])
  opt.step()
  assert_true(s298_close(fast.data[0], 0.9))
  assert_true(s298_close(slow.data[0], 0.9 + 0.05))
  opt.set_learning_rate(0.2)
  assert_eq(opt.learning_rate(), 0.2)
}

///|
test "a state round trip resumes bit for bit" {
  let run = s298_param(1.0)
  let resumed = s298_param(1.0)
  let opt = Adagrad::new([run], lr=0.1, lr_decay=0.25, weight_decay=0.01)
  let opt2 = Adagrad::new([resumed], lr=0.1, lr_decay=0.25, weight_decay=0.01)
  for _ in 0..<3 {
    run.set_grad([1.0])
    opt.step()
  }
  let payload = opt.state_json()
  // The declared state is what a training loop persists through, and it has to be
  // the same document the inherent method writes.
  let via_trait : &OptimizerState = opt
  assert_eq(via_trait.dump_state(), payload)
  opt2.load_state_json(payload)
  // Optimizer state carries the accumulator, the step count and the rate; the
  // parameter values themselves live in the module checkpoint, so a resume has to
  // bring both. Restoring only the optimizer leaves the parameter at its initial
  // value, which is what the first version of this test measured.
  resumed.data[0] = run.data[0]
  for _ in 0..<3 {
    run.set_grad([1.0])
    resumed.set_grad([1.0])
    opt.step()
    opt2.step()
  }
  assert_eq(run.data[0], resumed.data[0])
  assert_eq(opt.learning_rate(), opt2.learning_rate())
}

///|
test "the constructor refuses rates that cannot be used" {
  let p = s298_param(1.0)
  assert_eq(
    optim_error(() => ignore(Adagrad::new([p], lr=0.0))),
    "Adagrad learning rate must be positive",
  )
  assert_eq(
    optim_error(() => ignore(Adagrad::new([p], lr=0.1, lr_decay=-1.0))),
    "Adagrad learning rate decay must not be negative",
  )
  assert_eq(
    optim_error(() => ignore(Adagrad::new([p], lr=0.1, weight_decay=-0.1))),
    "Adagrad weight decay must not be negative",
  )
  assert_eq(
    optim_error(() => ignore(Adagrad::new([p], lr=0.1, eps=0.0))),
    "Adagrad epsilon must be positive",
  )
  assert_eq(
    optim_error(() => {
      ignore(Adagrad::new([p], lr=0.1, initial_accumulator_value=-1.0))
    }),
    "Adagrad initial accumulator value must not be negative",
  )
  let nan = 0.0 / 0.0
  assert_eq(
    optim_error(() => ignore(Adagrad::new([p], lr=nan))),
    "Adagrad learning rate must be positive",
  )
  assert_eq(
    optim_error(() => ignore(Adagrad::new([p], lr=0.1, eps=nan))),
    "Adagrad epsilon must be positive",
  )
}

///|
test "a payload that disagrees with the live optimizer is refused" {
  let p = s298_param(1.0)
  let opt = Adagrad::new([p], lr=0.1)
  let foreign = Adagrad::new([s298_param(1.0)], lr=0.1, lr_decay=0.5)
  assert_eq(
    optim_error(() => opt.load_state_json(foreign.state_json())),
    "optimizer state lr_decay=0.5 does not match this optimizer's 0",
  )
  let sgd_like = "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"sgd\",\"steps\":1,\"lr\":0.1,\"momentum\":0.0,\"weight_decay\":0.0,\"nesterov\":\"false\",\"velocity\":[[0.0]]}"
  assert_eq(
    optim_error(() => opt.load_state_json(sgd_like)),
    "optimizer state is sgd but this optimizer is adagrad",
  )
  let negative = "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"adagrad\",\"steps\":1,\"lr\":0.1,\"lr_decay\":0.0,\"weight_decay\":0.0,\"eps\":1e-10,\"sum_squares\":[[-1.0]]}"
  assert_eq(
    optim_error(() => opt.load_state_json(negative)),
    "optimizer state sum_squares[0][0] is negative",
  )
  let short = "{\"format\":\"mtorch-optimizer/1\",\"kind\":\"adagrad\",\"steps\":1,\"lr\":0.1,\"lr_decay\":0.0,\"weight_decay\":0.0,\"eps\":1e-10,\"sum_squares\":[]}"
  assert_eq(
    optim_error(() => opt.load_state_json(short)),
    "optimizer state has 0 entries under sum_squares but there are 1 parameters",
  )
}
