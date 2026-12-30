///|
/// An optimizer that can hand its whole training state to a string and take it
/// back.
///
/// The three optimizers already had `state_json` / `load_state_json` as inherent
/// methods, but code that wants to checkpoint "the optimizer" without naming it
/// needs one type to talk to. The trait sits beside the inherent methods rather
/// than replacing them, so existing callers keep their direct calls.
/// `pub(open)` for the S187 reason: a caller checkpointing the whole optimizer
/// hands back what an entry point gave it, so a trait only this package can
/// implement would limit checkpointing to the four declared optimizers.
pub(open) trait OptimizerState {
  fn dump_state(Self) -> String
  fn restore_state(Self, String) -> Unit raise @core.TorchError
}

///|
pub impl OptimizerState for SGD with fn dump_state(self) {
  self.state_json()
}

///|
pub impl OptimizerState for SGD with fn restore_state(self, payload) {
  self.load_state_json(payload)
}

///|
pub impl OptimizerState for Adam with fn dump_state(self) {
  self.state_json()
}

///|
pub impl OptimizerState for Adam with fn restore_state(self, payload) {
  self.load_state_json(payload)
}

///|
pub impl OptimizerState for RMSprop with fn dump_state(self) {
  self.state_json()
}

///|
pub impl OptimizerState for RMSprop with fn restore_state(self, payload) {
  self.load_state_json(payload)
}

///|
pub impl OptimizerState for Adagrad with fn dump_state(self) {
  self.state_json()
}

///|
pub impl OptimizerState for Adagrad with fn restore_state(self, payload) {
  self.load_state_json(payload)
}
