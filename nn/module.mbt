///|
/// Base trait for all neural network modules.
pub trait Module {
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
