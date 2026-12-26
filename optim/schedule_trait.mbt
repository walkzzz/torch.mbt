///|
/// A learning-rate schedule as one operation: the rate at a given step.
///
/// The five schedules in this package already answer that with an inherent `lr`,
/// which is enough when the caller names the type. A training driver that takes a
/// schedule as an argument cannot name it, so the operation goes in a trait and the
/// concrete schedules implement it.
///
/// Being a pure function of the step is what makes this safe to hand to a driver:
/// there is no hidden internal counter to fall out of sync with the epoch actually
/// being run, so a resumed run that restarts at epoch 12 gets epoch 12's rate.
/// `pub(open)` for the S187 reason: `fit(..., schedule=)` takes one, so a closed
/// trait would limit every run to the rules declared here.
pub(open) trait LrSchedule {
  fn rate_at(Self, Int32) -> Double
}

///|
pub impl LrSchedule for StepLR with fn rate_at(self, step) {
  self.lr(step)
}

///|
pub impl LrSchedule for ExponentialLR with fn rate_at(self, step) {
  self.lr(step)
}

///|
pub impl LrSchedule for CosineAnnealingLR with fn rate_at(self, step) {
  self.lr(step)
}

///|
pub impl LrSchedule for LinearWarmup with fn rate_at(self, step) {
  self.lr(step)
}

///|
pub impl LrSchedule for WarmupCosineLR with fn rate_at(self, step) {
  self.lr(step)
}
