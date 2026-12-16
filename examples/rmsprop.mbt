///|
/// The same MLP, trained with RMSprop instead of SGD or Adam.
///
/// The optimizers differ in what a step *means*: SGD's step is proportional to
/// the gradient, Adam normalises by the second moment too but also removes the
/// bias of a fresh average, RMSprop simply divides by the running RMS. On this
/// problem the practical consequence is that RMSprop needs a rate that looks
/// like a step size (~1e-2) rather than a multiplier (~1e-1), which is exactly
/// what the first-update test in `optim/rmsprop_wbtest.mbt` pins down.
pub struct RMSpropReport {
  initial_loss : Double
  final_loss : Double
  /// Weight of the first parameter before and after training: a cheap check that
  /// the update actually moved the parameters rather than only the loss.
  first_weight_before : Double
  first_weight_after : Double
  steps : Int32
}

///|
pub fn train_mlp_rmsprop(
  steps~ : Int32 = 100,
  lr~ : Double = 0.02,
  momentum~ : Double = 0.0,
  batch_size~ : Int32 = 16,
  seed~ : Int32 = 1,
) -> RMSpropReport raise @core.TorchError {
  let in_features = 16
  let hidden = 32
  let out_features = 4
  let (x, y) = make_dataset(batch_size, in_features, out_features, seed)
  let model = make_model(in_features, hidden, out_features, seed)
  let params = model.params()
  let opt = @optim.RMSprop::new(params, lr~, momentum~)
  let before = params[0].data[0]
  let mut initial = 0.0
  let mut last = 0.0
  for step in 0..<steps {
    let loss = @ops.mse_loss(model.apply(x), y)
    if step == 0 {
      initial = loss.data[0]
    }
    last = loss.data[0]
    opt.zero_grad()
    loss.backward()
    opt.step()
  }
  {
    initial_loss: initial,
    final_loss: last,
    first_weight_before: before,
    first_weight_after: params[0].data[0],
    steps,
  }
}
