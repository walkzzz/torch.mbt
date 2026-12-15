///|
/// Toggles gradient tracking on an existing tensor.
///
/// `requires_grad` is declared `mut`, but mutation is confined to the owning
/// package, so callers outside `tensor` need an explicit entry point. Freezing a
/// pretrained layer is exactly that use: the parameter object stays the same
/// (so checkpoints and optimizer references stay valid) and only its
/// participation in autograd changes.
pub fn Tensor::set_requires_grad(self : Tensor, flag : Bool) -> Unit {
  self.requires_grad = flag
}
