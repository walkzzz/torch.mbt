///|
/// S188: S187 opened `nn.Module` and left the rule it produced — "a trait that a
/// public API takes as `&T` has to be `pub(open)`". Three more traits take that
/// position and were all `pub`: `Optimizer` (every `fit` entry point takes one),
/// `OptimizerState` (checkpointing "the optimizer" without naming it), `LrSchedule`
/// (`fit(..., schedule=)`). So a user could not write LAMB, Adafactor, or a rate
/// rule of their own; they could only pick one of the four declared in `optim`.
///
/// This file defines all three from `train`, which is what "opened" means, and runs
/// `fit` with them so the door is not merely unlocked but walked through.
struct S188Opt {
  params : Array[@tensor.Tensor]
  lr : Array[Double]
  steps : Array[Int32]
  seen : Array[Int32]
  dumped : Array[String]
}

///|
pub impl @optim.Optimizer for S188Opt with fn step(self) {
  for p in self.params {
    match p.grad {
      None => ()
      Some(g) => {
        self.seen[0] = self.seen[0] + 1
        for i in 0..<p.numel() {
          p.data[i] = p.data[i] - self.lr[0] * g[i]
        }
      }
    }
  }
  self.steps[0] = self.steps[0] + 1
}

///|
pub impl @optim.Optimizer for S188Opt with fn learning_rate(self) -> Double {
  self.lr[0]
}

///|
pub impl @optim.Optimizer for S188Opt with fn set_learning_rate(self, lr) -> Unit {
  self.lr[0] = lr
}

///|
pub impl @optim.OptimizerState for S188Opt with fn dump_state(self) -> String {
  "s188:\{self.steps[0]}"
}

///|
pub impl @optim.OptimizerState for S188Opt with fn restore_state(self, payload) -> Unit raise @core.TorchError {
  self.dumped.push(payload)
}

///|
/// A rate rule of the user's own: epoch 0 gets 0.5, then 0.1 less per epoch. The
/// values are chosen so "did the write-back happen" is answerable from the
/// optimizer's own field (0.4 after two epochs) rather than from a loss curve.
struct S188Plan {
  bias : Double
}

///|
pub impl @optim.LrSchedule for S188Plan with fn rate_at(self, step) -> Double {
  0.5 + self.bias - 0.1 * step.to_double()
}

///|
fn s188_fixture() -> (@nn.Linear, @tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let model = @nn.Linear::new(2, 2, seed=188)
  let xs = @tensor.Tensor::from_data([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [
    4, 2,
  ])
  let ys = @tensor.Tensor::from_data([0.0, 0.0, 1.0, 1.0], [4])
  (model, xs, ys)
}

///|
test "fit drives an optimizer defined outside the optim package" {
  let (model, xs, ys) = s188_fixture()
  let m : &@nn.Module = model
  let opt = {
    params: m.parameters(),
    lr: [0.5],
    steps: [0],
    seen: [0],
    dumped: [],
  }
  let optimizer : &@optim.Optimizer = opt
  let before = m.parameters()[0].data[0]
  let plan : S188Plan = { bias: 0.0, }
  let schedule : &@optim.LrSchedule = plan
  ignore(fit(m, optimizer, xs, ys, epochs=2, batch_size=4, schedule~))
  // One step per epoch: the fixture has four rows and the batch holds all of them.
  assert_true(opt.steps[0] == 2)
  // `fit` writes each epoch's rate back through `set_learning_rate`; epoch 1 is the
  // last one run, so the optimizer is left holding 0.5 - 0.1 * 1.
  assert_true(opt.lr[0] == 0.4)
  // Four `Some` hits over two epochs = both parameters carried a gradient each time.
  // Without this the other assertions would also hold for a step that never saw one.
  assert_true(opt.seen[0] == 4)
  // And the step actually moved a parameter, so the assertions above are not
  // describing an optimizer that was accepted and never called.
  assert_true(m.parameters()[0].data[0] != before)
}

///|
test "checkpointing an optimizer defined outside the optim package" {
  let (model, _, _) = s188_fixture()
  let m : &@nn.Module = model
  let opt = {
    params: m.parameters(),
    lr: [0.1],
    steps: [0],
    seen: [0],
    dumped: [],
  }
  let state : &@optim.OptimizerState = opt
  assert_true(state.dump_state() == "s188:0")
  state.restore_state("payload")
  assert_true(opt.dumped.length() == 1)
}
