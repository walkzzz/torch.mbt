///|
/// The same MLP as `train_mlp`, trained under a warmup-then-cosine schedule.
///
/// The schedulers have their own unit tests; what this adds is the interaction:
/// a small first rate must still produce a usable update (a schedule that
/// starts at zero would spend the first epoch doing nothing), and the decay
/// must carry the run to a low loss rather than stalling halfway. Both are
/// properties of the loop, not of `lr(epoch)`.
pub struct WarmupReport {
  initial_loss : Double
  final_loss : Double
  /// Rate used on the last step, to show the decay actually reached the floor.
  final_lr : Double
  /// Largest loss seen after step 0. A warmup that starts too small shows up
  /// here as a flat or rising curve, not as a worse final loss.
  worst_loss : Double
  steps : Int32
}

///|
pub fn train_mlp_warmup(
  steps~ : Int32 = 60,
  warmup~ : Int32 = 8,
  batch_size~ : Int32 = 16,
  lr~ : Double = 0.1,
  seed~ : Int32 = 1,
) -> WarmupReport raise @core.TorchError {
  let in_features = 16
  let hidden = 32
  let out_features = 4
  let (x, y) = make_dataset(batch_size, in_features, out_features, seed)
  let model = make_model(in_features, hidden, out_features, seed)
  let opt = @optim.SGD::new(model.params(), lr, momentum=0.9)
  let sched = @optim.WarmupCosineLR::new(
    lr,
    warmup~,
    t_max=steps,
    min_lr=lr * 0.01,
  )
  let mut initial = 0.0
  let mut last = 0.0
  let mut worst = 0.0
  let mut last_lr = 0.0
  for step in 0..<steps {
    last_lr = sched.lr(step)
    opt.set_learning_rate(last_lr)
    let loss = @ops.mse_loss(model.apply(x), y)
    if step == 0 {
      initial = loss.data[0]
    }
    last = loss.data[0]
    if step > 0 && last > worst {
      worst = last
    }
    opt.zero_grad()
    loss.backward()
    opt.step()
  }
  {
    initial_loss: initial,
    final_loss: last,
    final_lr: last_lr,
    worst_loss: worst,
    steps,
  }
}
