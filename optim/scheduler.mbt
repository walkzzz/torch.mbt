///|
/// Learning-rate schedules.
///
/// A schedule is a pure `epoch -> learning rate` object: it holds no reference
/// to an optimizer, so the same schedule drives `SGD` and `Adam` alike and the
/// value can be inspected or logged without touching training state. Callers
/// push it into the optimizer each epoch:
///
/// ```mbt
/// let sched = StepLR::new(0.1, step_size=30, gamma=0.1)
/// opt.set_learning_rate(sched.lr(epoch))
/// ```
///
/// This mirrors the split in the reference implementation, where the scheduler
/// is a function of the epoch counter rather than a wrapper around the
/// optimizer.

///|
/// Decay by `gamma` every `step_size` epochs.
pub struct StepLR {
  base : Double
  step_size : Int32
  gamma : Double
}

///|
/// `base` in `(0, inf)`, `step_size >= 1`, `gamma` in `(0, 1]`.
pub fn StepLR::new(
  base : Double,
  step_size~ : Int32,
  gamma~ : Double = 0.1,
) -> StepLR raise @core.TorchError {
  if base <= 0.0 {
    raise @core.InvalidArgument("StepLR base learning rate must be positive")
  }
  if step_size < 1 {
    raise @core.InvalidArgument("StepLR step_size must be at least 1")
  }
  if gamma <= 0.0 || gamma > 1.0 {
    raise @core.InvalidArgument("StepLR gamma must be in (0, 1]")
  }
  { base, step_size, gamma, }
}

///|
/// Learning rate at `epoch`, counting from zero: `base * gamma^(epoch / step_size)`
/// with integer division, so epochs `0..step_size-1` share the base rate.
pub fn StepLR::lr(self : StepLR, epoch : Int32) -> Double {
  if epoch <= 0 {
    return self.base
  }
  let k = epoch / self.step_size
  self.base * @math.pow(self.gamma, k.to_double())
}

///|
/// Decay by `gamma` every epoch.
pub struct ExponentialLR {
  base : Double
  gamma : Double
}

///|
/// `base` in `(0, inf)`, `gamma` in `(0, 1]`.
pub fn ExponentialLR::new(
  base : Double,
  gamma~ : Double,
) -> ExponentialLR raise @core.TorchError {
  if base <= 0.0 {
    raise @core.InvalidArgument(
      "ExponentialLR base learning rate must be positive",
    )
  }
  if gamma <= 0.0 || gamma > 1.0 {
    raise @core.InvalidArgument("ExponentialLR gamma must be in (0, 1]")
  }
  { base, gamma, }
}

///|
/// `base * gamma^epoch`.
pub fn ExponentialLR::lr(self : ExponentialLR, epoch : Int32) -> Double {
  if epoch <= 0 {
    return self.base
  }
  self.base * @math.pow(self.gamma, epoch.to_double())
}

///|
/// Cosine annealing from `base` down to `min_lr` over `t_max` epochs.
pub struct CosineAnnealingLR {
  base : Double
  t_max : Int32
  min_lr : Double
}

///|
/// `base` in `(0, inf)`, `t_max >= 1`, `min_lr` in `[0, base]`.
pub fn CosineAnnealingLR::new(
  base : Double,
  t_max~ : Int32,
  min_lr~ : Double = 0.0,
) -> CosineAnnealingLR raise @core.TorchError {
  if base <= 0.0 {
    raise @core.InvalidArgument(
      "CosineAnnealingLR base learning rate must be positive",
    )
  }
  if t_max < 1 {
    raise @core.InvalidArgument("CosineAnnealingLR t_max must be at least 1")
  }
  if min_lr < 0.0 || min_lr > base {
    raise @core.InvalidArgument("CosineAnnealingLR min_lr must be in [0, base]")
  }
  { base, t_max, min_lr, }
}

///|
/// `min_lr + (base - min_lr) * (1 + cos(pi * epoch / t_max)) / 2`.
///
/// Epochs past `t_max` stay at `min_lr` instead of climbing back up: the
/// single-cycle form is what training loops here use, and clamping keeps the
/// rate from jumping if a loop runs longer than planned.
pub fn CosineAnnealingLR::lr(self : CosineAnnealingLR, epoch : Int32) -> Double {
  if epoch <= 0 {
    return self.base
  }
  let e = if epoch > self.t_max { self.t_max } else { epoch }
  let phase = @math.PI * e.to_double() / self.t_max.to_double()
  self.min_lr + (self.base - self.min_lr) * (1.0 + @math.cos(phase)) / 2.0
}
