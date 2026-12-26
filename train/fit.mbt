///|
/// Trains `model` for `epochs` epochs and returns the curve.
///
/// `train_epoch` covers one epoch; a training run is that call in a loop plus
/// somewhere to put the numbers. Doing the loop by hand leaves two easy mistakes:
/// every epoch reusing the same shuffle seed, and a curve whose row numbers drift
/// away from the epochs actually run. Both are fixed here -- the seed advances
/// with the row index, and `History` row `i` is always epoch `i`.
///
/// Passing `history` continues an existing curve (for example one restored with
/// `resume_run`); the epochs appended continue its numbering rather than
/// restarting at zero.
///
/// `seed` decides the **data order** only (each epoch shuffles with
/// `base + row`). It does not reach into the model: a stochastic layer owns its
/// own stream, so a `Dropout` built with `Dropout::new(p)` draws a fresh one per
/// instance and two runs of the same seeded fit will diverge. To replay a model,
/// seed the layers too -- `Dropout::new(p, seed=…)` uses the same convention as
/// `Linear::new`. `train/dropout_repro_sprint194_wbtest.mbt` pins both halves:
/// unseeded diverges, seeded replays to the bit.
///
/// Passing `schedule` advances a learning-rate schedule in lockstep with those row
/// numbers: before epoch `i` the optimizer's rate is set to `schedule.rate_at(i)`.
/// The schedule is a pure function of the step, so a fit that continues at row 12
/// gets epoch 12's rate instead of starting the schedule over.
pub fn fit(
  model : &@nn.Module,
  optimizer : &@optim.Optimizer,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  epochs~ : Int32,
  batch_size~ : Int32 = 32,
  seed? : Int32,
  drop_last~ : Bool = false,
  history? : History,
  schedule? : &@optim.LrSchedule,
  clip_norm~ : Double = 0.0,
  on_nonfinite~ : NonfiniteGrad = NonfiniteGrad::Step,
) -> History raise @core.TorchError {
  if epochs < 0 {
    raise @core.InvalidArgument(
      "fit epochs must be non-negative, got \{epochs}",
    )
  }
  let curve = match history {
    Some(existing) => existing
    None => History::new()
  }
  for _ in 0..<epochs {
    let index = curve.length()
    match schedule {
      Some(plan) => optimizer.set_learning_rate(plan.rate_at(index))
      None => ()
    }
    let report = if seed is Some(base) {
      train_epoch(
        model,
        optimizer,
        inputs,
        targets,
        batch_size~,
        seed=base + index,
        drop_last~,
        epoch=index,
        clip_norm~,
        on_nonfinite~,
      )
    } else {
      train_epoch(
        model,
        optimizer,
        inputs,
        targets,
        batch_size~,
        drop_last~,
        epoch=index,
        clip_norm~,
        on_nonfinite~,
      )
    }
    ignore(curve.append(loss=report.loss(), metric=report.accuracy()))
  }
  curve
}
