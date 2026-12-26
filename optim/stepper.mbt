///|
/// An optimizer that can take a step, as a trait.
///
/// The three optimizers already had `step()` as an inherent method, which is all
/// a caller who names the type needs. Code that writes one training loop for any
/// optimizer -- `train.train_epoch` is the first such caller -- needs a value it
/// can step without knowing which one it is.
///
/// The learning rate is part of the same trait because a scheduler has to reach it:
/// `train.fit` advances one schedule by writing each epoch's rate back through here,
/// which it can do without knowing which optimizer it holds.
///
/// Kept separate from `OptimizerState` on purpose: a checkpoint and a step are
/// different requirements, and a future optimizer that is stateless should be
/// able to implement `step` without pretending to have state to dump.
/// `pub(open)` rather than `pub`, for the reason S187 found on `nn.Module`: every
/// `fit` entry point takes `&Optimizer`, so a trait only this package can implement
/// makes "bring your own optimizer" a closed door — LAMB, Adafactor, or a stepped
/// rule with a custom update that is not one of the four declared here.
pub(open) trait Optimizer {
  fn step(Self) -> Unit
  fn learning_rate(Self) -> Double
  fn set_learning_rate(Self, Double) -> Unit
}

///|
pub impl Optimizer for SGD with fn step(self) {
  self.step()
}

///|
pub impl Optimizer for SGD with fn learning_rate(self) {
  self.lr
}

///|
pub impl Optimizer for SGD with fn set_learning_rate(self, rate) {
  self.lr = rate
}

///|
pub impl Optimizer for Adam with fn step(self) {
  self.step()
}

///|
pub impl Optimizer for Adam with fn learning_rate(self) {
  self.lr
}

///|
pub impl Optimizer for Adam with fn set_learning_rate(self, rate) {
  self.lr = rate
}

///|
pub impl Optimizer for RMSprop with fn step(self) {
  self.step()
}

///|
pub impl Optimizer for RMSprop with fn learning_rate(self) {
  self.lr
}

///|
pub impl Optimizer for RMSprop with fn set_learning_rate(self, rate) {
  self.lr = rate
}
