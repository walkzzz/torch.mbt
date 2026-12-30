///|
/// Adagrad (Duchi, Hazan and Singer, 2011): divide each coordinate's step by the
/// square root of the *sum* of its squared gradients so far.
///
/// The difference from RMSprop is the accumulator, not the spirit. RMSprop decays
/// its square average so that old gradients stop counting; Adagrad never forgets,
/// so every coordinate's effective rate only ever shrinks — monotonically, and at
/// a rate set by how much gradient that coordinate has already seen. The method is
/// therefore at its best on sparse features (a rare token, a one-hot column) and
/// at its worst late in a long run, which is what `lr_decay` and the schedule
/// surface are for.
///
/// The `1 + (step - 1) * lr_decay` divisor follows PyTorch: with `lr_decay = 0`
/// the rate is constant and the shrinking comes entirely from the accumulator;
/// with `lr_decay > 0` the rate itself falls off as `1 / step`. `step` counts
/// calls to `step()`, starting at 1 for the first call.
///
/// The epsilon sits outside the square root, as in PyTorch, so a coordinate whose
/// gradient is always zero moves by exactly zero instead of drifting with
/// `sqrt(0)`'s zero denominator.
pub struct Adagrad {
  params : Array[@tensor.Tensor]
  mut lr : Double
  lr_decay : Double
  weight_decay : Double
  eps : Double
  decay_skip : Array[Bool]
  lr_scale : Array[Double]
  sum_squares : Array[Array[Double]]
  mut steps : Int32
}

///|
pub fn Adagrad::new(
  params : Array[@tensor.Tensor],
  lr~ : Double = 1.0e-2,
  lr_decay~ : Double = 0.0,
  weight_decay~ : Double = 0.0,
  eps~ : Double = 1.0e-10,
  initial_accumulator_value~ : Double = 0.0,
  exempt_rank~ : Int32 = -1,
  lr_scale~ : Array[Double] = [],
) -> Adagrad raise @core.TorchError {
  // Positive form, as in `optim/sgd.mbt`: `NaN` compares false against every
  // bound, so an "out of range" test would let it through and poison the
  // accumulator on the first step.
  judge_learning_rate(lr, "Adagrad")
  if !(lr_decay >= 0.0) {
    raise @core.InvalidArgument(
      "Adagrad learning rate decay must not be negative",
    )
  }
  if !(weight_decay >= 0.0) {
    raise @core.InvalidArgument("Adagrad weight decay must not be negative")
  }
  if !(eps > 0.0) {
    raise @core.InvalidArgument("Adagrad epsilon must be positive")
  }
  // A negative starting accumulator would make `sqrt(sum_squares)` imaginary in
  // the first step — the update would be `NaN` — and a `NaN` one would keep every
  // later step `NaN`. PyTorch refuses both; the positive form catches `NaN` too.
  if !(initial_accumulator_value >= 0.0) {
    raise @core.InvalidArgument(
      "Adagrad initial accumulator value must not be negative",
    )
  }
  let sum_squares : Array[Array[Double]] = []
  for p in params {
    sum_squares.push(Array::make(p.numel(), initial_accumulator_value))
  }
  {
    params,
    lr,
    lr_decay,
    weight_decay,
    eps,
    decay_skip: decay_skip_mask(params, exempt_rank~),
    lr_scale: lr_scale_or_ones(params, lr_scale),
    sum_squares,
    steps: 0,
  }
}

///|
pub fn Adagrad::learning_rate(self : Adagrad) -> Double {
  self.lr
}

///|
pub fn Adagrad::set_learning_rate(
  self : Adagrad,
  lr : Double,
) -> Unit raise @core.TorchError {
  judge_learning_rate(lr, "Adagrad")
  self.lr = lr
}

///|
pub fn Adagrad::params(self : Adagrad) -> Array[@tensor.Tensor] {
  self.params
}

///|
pub fn Adagrad::zero_grad(self : Adagrad) -> Unit {
  for p in self.params {
    p.zero_grad()
  }
}

///|
pub fn Adagrad::step(self : Adagrad) -> Unit {
  self.steps = self.steps + 1
  // The decayed rate is computed once per step, not once per coordinate: the
  // divisor depends on the step count only, and a coordinate whose gradient is
  // absent must not advance it.
  let clr = self.lr / (1.0 + (self.steps - 1).to_double() * self.lr_decay)
  for pi in 0..<self.params.length() {
    let p = self.params[pi]
    match p.grad {
      None => ()
      Some(g) => {
        let acc = self.sum_squares[pi]
        let lr = clr * self.lr_scale[pi]
        for i in 0..<p.numel() {
          // L2 regularization enters the gradient, so it is accumulated along
          // with it — the same convention RMSprop takes, and the reason
          // `exempt_rank` exists: decaying a bias into an accumulator would
          // shrink its rate forever for a reason the gradient never caused.
          let grad = if self.weight_decay != 0.0 && !self.decay_skip[pi] {
            g[i] + self.weight_decay * p.data[i]
          } else {
            g[i]
          }
          acc[i] = acc[i] + grad * grad
          p.data[i] = p.dtype.cast_value(
            p.data[i] - lr * grad / (acc[i].sqrt() + self.eps),
          )
        }
        p.mark_modified()
      }
    }
  }
}
