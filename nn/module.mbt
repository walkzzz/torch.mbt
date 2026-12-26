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
