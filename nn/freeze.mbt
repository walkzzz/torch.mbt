///|
/// Freezing, unfreezing and the trainable-size count.
///
/// Fine-tuning differs from training from scratch only in which parameters are
/// allowed to move. That permission lives in `requires_grad`, the same flag the
/// autograd tape and the optimizers already read, so nothing here needs a new
/// mechanism: a frozen parameter simply never becomes a parent of a tracked
/// output, `backward` never reaches it, and an optimizer never finds a gradient
/// to apply.

///|
/// Stops every parameter of a module from participating in autograd.
///
/// `parameters()` is left untouched, so checkpointing and optimizer construction
/// keep working: the frozen tensors are still saved and still handed to the
/// optimizer, they just never receive a gradient.
pub fn freeze(model : &Module) -> Unit {
  for p in model.parameters() {
    p.set_requires_grad(false)
  }
}

///|
/// Re-enables autograd for every parameter of a module.
pub fn unfreeze(model : &Module) -> Unit {
  for p in model.parameters() {
    p.set_requires_grad(true)
  }
}

///|
/// Number of parameters that still require a gradient.
///
/// After `freeze` this is the size a fine-tuning job is actually paying to
/// train, which is what makes the difference visible in a report.
pub fn count_trainable_parameters(model : &Module) -> Int32 {
  let mut total = 0
  for p in model.parameters() {
    if p.requires_grad {
      total = total + p.numel()
    }
  }
  total
}
