///|
/// Drops the learning rate when the monitored metric stops improving.
///
/// The other schedules in this package are pure `epoch -> rate` functions, and
/// that is a good property: the same schedule can drive any optimizer and the rate
/// at any epoch can be recomputed. This one cannot be, because what it reacts to is
/// the metric the run actually produced -- a number no epoch counter knows.
///
/// It is therefore a small state machine, and the state is deliberately readable:
/// the best metric seen, how many epochs in a row failed to beat it, and how many
/// reductions have happened. A caller that logs those numbers can explain every
/// rate change after the fact, which is the difference between a schedule that
/// helps and one that hides a bug.
///
/// The rate is floored at `min_lr`: once there, further bad epochs change nothing
/// and are not counted as new reductions, so `reductions` stays a count of actual
/// changes rather than of attempts.
pub struct ReduceLROnPlateau {
  base : Double
  factor : Double
  patience : Int32
  min_lr : Double
  cooldown : Int32
  mut current : Double
  mut best : Double
  mut bad : Int32
  mut cooldown_left : Int32
  mut seen : Int32
  mut reductions : Int32
}

///|
/// `base` in `(0, inf)`, `factor` in `(0, 1)`, `patience >= 0`, `cooldown >= 0`,
/// `min_lr` in `[0, base)`.
pub fn ReduceLROnPlateau::new(
  base : Double,
  factor~ : Double = 0.1,
  patience~ : Int32 = 2,
  min_lr~ : Double = 0.0,
  cooldown~ : Int32 = 0,
) -> ReduceLROnPlateau raise @core.TorchError {
  if !(base > 0.0) {
    raise @core.InvalidArgument("plateau base learning rate must be positive")
  }
  if !(factor > 0.0 && factor < 1.0) {
    raise @core.InvalidArgument("plateau factor must be in (0, 1)")
  }
  if patience < 0 {
    raise @core.InvalidArgument("plateau patience must not be negative")
  }
  if cooldown < 0 {
    raise @core.InvalidArgument("plateau cooldown must not be negative")
  }
  // Same positive form as the two cosine schedules: an out-of-range test lets
  // `NaN` through, and a `NaN` floor makes `current` (and every rate after it)
  // `NaN` as soon as the schedule reduces to it.
  if !(min_lr >= 0.0 && min_lr < base) {
    raise @core.InvalidArgument(
      "plateau min_lr must be in [0, base), got \{min_lr}",
    )
  }
  {
    base,
    factor,
    patience,
    min_lr,
    cooldown,
    current: base,
    best: 0.0,
    bad: 0,
    cooldown_left: 0,
    seen: 0,
    reductions: 0,
  }
}

///|
/// Feeds one epoch's metric and returns the rate to use from now on.
///
/// The first call is the baseline: without it every run would spend its first
/// epoch counting a non-improvement against itself and could reduce the rate
/// before seeing any evidence.
pub fn ReduceLROnPlateau::observe(
  self : ReduceLROnPlateau,
  metric : Double,
) -> Double {
  self.seen = self.seen + 1
  if self.seen == 1 {
    self.best = metric
    return self.current
  }
  if metric < self.best {
    self.best = metric
    self.bad = 0
    // A new best ends any cooldown early: the run is making progress again, so
    // waiting out the remaining epochs would only delay a rate that is working.
    self.cooldown_left = 0
    return self.current
  }
  if self.cooldown_left > 0 {
    self.cooldown_left = self.cooldown_left - 1
    return self.current
  }
  self.bad = self.bad + 1
  if self.bad > self.patience {
    self.reduce()
  }
  self.current
}

///|
/// Applies one reduction, unless the rate already sits at the floor.
fn ReduceLROnPlateau::reduce(self : ReduceLROnPlateau) -> Unit {
  if self.current <= self.min_lr {
    // Already at the floor: counting this as a reduction would claim a change
    // that did not happen.
    self.bad = 0
    return
  }
  let next = self.current * self.factor
  self.current = if next < self.min_lr { self.min_lr } else { next }
  self.reductions = self.reductions + 1
  self.bad = 0
  self.cooldown_left = self.cooldown
}

///|
pub fn ReduceLROnPlateau::lr(self : ReduceLROnPlateau) -> Double {
  self.current
}

///|
pub fn ReduceLROnPlateau::base_lr(self : ReduceLROnPlateau) -> Double {
  self.base
}

///|
pub fn ReduceLROnPlateau::best_metric(self : ReduceLROnPlateau) -> Double {
  self.best
}

///|
pub fn ReduceLROnPlateau::bad_epochs(self : ReduceLROnPlateau) -> Int32 {
  self.bad
}

///|
pub fn ReduceLROnPlateau::seen(self : ReduceLROnPlateau) -> Int32 {
  self.seen
}

///|
/// How many times the rate actually changed, which is not the same as how many
/// times the patience ran out: reductions refused at the floor are not counted.
pub fn ReduceLROnPlateau::reductions(self : ReduceLROnPlateau) -> Int32 {
  self.reductions
}

///|
/// Back to the base rate with no history, so the same object can drive a second
/// run instead of starting it below a rate the first run had already abandoned.
pub fn ReduceLROnPlateau::reset(self : ReduceLROnPlateau) -> Unit {
  self.current = self.base
  self.best = 0.0
  self.bad = 0
  self.cooldown_left = 0
  self.seen = 0
  self.reductions = 0
}
