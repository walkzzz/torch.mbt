///|
/// Stops a run when the monitored loss stops improving.
///
/// The training loop in this library is written by the caller, so there is no
/// framework to hang a callback on; what a caller actually needs is a decision
/// they can ask for once per epoch. `update` takes the epoch's loss and answers
/// whether to stop, which keeps the loop honest: nothing is stopped behind the
/// caller's back, and the counter that justified the decision stays readable.
///
/// Improvement means strictly better than the best so far by more than
/// `min_delta`, so a loss that wobbles in the last digits does not count as
/// progress. Patience counts consecutive non-improving epochs, and the epoch
/// that sets a new best resets the count to zero.
pub struct EarlyStopping {
  patience : Int32
  min_delta : Double
  mut best : Double
  mut bad_epochs : Int32
  mut stopped : Bool
  mut seen : Int32
}

///|
pub fn EarlyStopping::new(
  patience~ : Int32 = 3,
  min_delta~ : Double = 0.0,
) -> EarlyStopping raise @core.TorchError {
  if patience <= 0 {
    raise @core.InvalidArgument(
      "early stopping patience must be positive, got \{patience}",
    )
  }
  if !(min_delta >= 0.0) {
    raise @core.InvalidArgument(
      "early stopping min_delta must not be negative, got \{min_delta}",
    )
  }
  { patience, min_delta, best: 0.0, bad_epochs: 0, stopped: false, seen: 0, }
}

///|
/// Feeds one epoch's loss and returns whether training should stop.
///
/// A stopped instance keeps answering `true`: a loop that ignores the first
/// answer must not be able to train on silently.
pub fn EarlyStopping::update(self : EarlyStopping, loss : Double) -> Bool {
  if self.stopped {
    return true
  }
  self.seen = self.seen + 1
  if self.seen == 1 {
    // The first loss is the baseline by definition; without this every run would
    // spend its first epoch counting a non-improvement against itself.
    self.best = loss
    return false
  }
  if loss < self.best - self.min_delta {
    self.best = loss
    self.bad_epochs = 0
    return false
  }
  self.bad_epochs = self.bad_epochs + 1
  if self.bad_epochs >= self.patience {
    self.stopped = true
  }
  self.stopped
}

///|
pub fn EarlyStopping::best(self : EarlyStopping) -> Double {
  self.best
}

///|
pub fn EarlyStopping::bad_epochs(self : EarlyStopping) -> Int32 {
  self.bad_epochs
}

///|
pub fn EarlyStopping::seen(self : EarlyStopping) -> Int32 {
  self.seen
}

///|
pub fn EarlyStopping::stopped(self : EarlyStopping) -> Bool {
  self.stopped
}

///|
/// Forgets everything, so the same policy object can drive a second run without
/// carrying the first run's baseline into it.
pub fn EarlyStopping::reset(self : EarlyStopping) -> Unit {
  self.best = 0.0
  self.bad_epochs = 0
  self.stopped = false
  self.seen = 0
}
