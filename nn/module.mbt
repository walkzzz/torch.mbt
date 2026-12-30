///|
/// Base trait for all neural network modules.
///
/// `pub(open)` rather than `pub`: every training entry point (`fit`, `evaluate`,
/// `confusion_matrix`, ...) takes `&Module`, so a trait that only this package can
/// implement would make "bring your own module" a closed door — a user writing a
/// residual block or a custom head would be stuck composing the layers declared
/// here. S187 found this while trying to build a test double and getting
/// `Cannot implement trait 'Module' because it is readonly`.
pub(open) trait Module {
  fn forward(Self, @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError
  fn parameters(Self) -> Array[@tensor.Tensor]

  ///|
  /// Names of the tensors `parameters()` returns, in the same order, so
  /// `parameter_names()[i]` names `parameters()[i]`.
  ///
  /// This is on the trait rather than a free function on purpose: only a
  /// container knows it owns children, so only it can turn a child's `"weight"`
  /// into `"0.weight"`. A caller-side pass over the flat array could not tell two
  /// `Linear` layers apart, and the keys would collide on the first model built
  /// out of more than one layer. No default implementation: MoonBit traits do not
  /// support one, so every module states its own names.
  fn parameter_names(Self) -> Array[String]
  fn set_training(Self, Bool) -> Unit
  fn name(Self) -> String
}

///|
/// Number of trainable tensors in a module.
pub fn count_parameters(model : &Module) -> Int32 {
  let mut total = 0
  for p in model.parameters() {
    total = total + p.numel()
  }
  total
}

///|
pub fn zeros_grad(model : &Module) -> Unit {
  for p in model.parameters() {
    p.zero_grad()
  }
}

///|
/// Adds one path segment in front of every name: `weight` under `0` becomes
/// `0.weight`. Containers use it to build a path, leaves never do.
fn prefix_names(prefix : String, names : Array[String]) -> Array[String] {
  names.map(n => "\{prefix}.\{n}")
}
