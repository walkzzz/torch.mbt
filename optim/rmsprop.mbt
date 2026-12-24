///|
/// RMSprop (Hinton, 2012): scale each coordinate's step by the running RMS of
/// its own gradient.
///
/// The point of the method is the normalisation, not the decay: after a few
/// steps the square average tracks `g²`, so the update is roughly `lr` per
/// coordinate whatever the gradient's magnitude happens to be. That makes the
/// first step's size independent of the loss scale — which is why the first
/// update here looks large compared with SGD at the same `lr`, and why the rate
/// has to be chosen as a step size rather than as a multiplier.
///
/// The epsilon sits outside the square root, as in PyTorch, so a coordinate
/// whose gradient is always zero moves by exactly zero instead of drifting.
pub struct RMSprop {
  params : Array[@tensor.Tensor]
  mut lr : Double
  alpha : Double
  eps : Double
  weight_decay : Double
  momentum : Double
  decay_skip : Array[Bool]
  lr_scale : Array[Double]
  square_avg : Array[Array[Double]]
  momentum_buffer : Array[Array[Double]]
  mut steps : Int32
}

///|
pub fn RMSprop::new(
  params : Array[@tensor.Tensor],
  lr~ : Double = 1.0e-2,
  alpha~ : Double = 0.99,
  eps~ : Double = 1.0e-8,
  weight_decay~ : Double = 0.0,
  momentum~ : Double = 0.0,
  exempt_rank~ : Int32 = -1,
  lr_scale~ : Array[Double] = [],
) -> RMSprop raise @core.TorchError {
  // 正向写法（见 `optim/sgd.mbt`）：`NaN` 与任何数的比较都为 false，所以
  // 「越界才报错」的形式会让它整条通过。五条边界本身不变。
  if !(lr > 0.0) {
    raise @core.InvalidArgument("RMSprop learning rate must be positive")
  }
  if !(alpha >= 0.0 && alpha < 1.0) {
    raise @core.InvalidArgument("RMSprop alpha must be in [0, 1)")
  }
  if !(eps > 0.0) {
    raise @core.InvalidArgument("RMSprop epsilon must be positive")
  }
  if !(weight_decay >= 0.0) {
    raise @core.InvalidArgument("RMSprop weight decay must not be negative")
  }
  if !(momentum >= 0.0 && momentum < 1.0) {
    raise @core.InvalidArgument("RMSprop momentum must be in [0, 1)")
  }
  let square_avg : Array[Array[Double]] = []
  let momentum_buffer : Array[Array[Double]] = []
  for p in params {
    square_avg.push(Array::make(p.numel(), 0.0))
    momentum_buffer.push(Array::make(p.numel(), 0.0))
  }
  {
    params,
    lr,
    alpha,
    eps,
    weight_decay,
    momentum,
    decay_skip: decay_skip_mask(params, exempt_rank~),
    lr_scale: lr_scale_or_ones(params, lr_scale),
    square_avg,
    momentum_buffer,
    steps: 0,
  }
}

///|
pub fn RMSprop::learning_rate(self : RMSprop) -> Double {
  self.lr
}

///|
pub fn RMSprop::set_learning_rate(
  self : RMSprop,
  lr : Double,
) -> Unit raise @core.TorchError {
  if !(lr > 0.0) {
    raise @core.InvalidArgument("RMSprop learning rate must be positive")
  }
  self.lr = lr
}

///|
pub fn RMSprop::params(self : RMSprop) -> Array[@tensor.Tensor] {
  self.params
}

///|
pub fn RMSprop::zero_grad(self : RMSprop) -> Unit {
  for p in self.params {
    p.zero_grad()
  }
}

///|
pub fn RMSprop::step(self : RMSprop) -> Unit {
  self.steps = self.steps + 1
  for pi in 0..<self.params.length() {
    let p = self.params[pi]
    match p.grad {
      None => ()
      Some(g) => {
        let avg = self.square_avg[pi]
        let buf = self.momentum_buffer[pi]
        let lr = self.lr * self.lr_scale[pi]
        for i in 0..<p.numel() {
          // L2 regularization enters the gradient, so it is normalised along with
          // it; there is no decoupled variant here because that is AdamW's job.
          let grad = if self.weight_decay != 0.0 && !self.decay_skip[pi] {
            g[i] + self.weight_decay * p.data[i]
          } else {
            g[i]
          }
          avg[i] = self.alpha * avg[i] + (1.0 - self.alpha) * grad * grad
          let update = grad / (avg[i].sqrt() + self.eps)
          if self.momentum != 0.0 {
            buf[i] = self.momentum * buf[i] + update
            p.data[i] = p.dtype.cast_value(p.data[i] - lr * buf[i])
          } else {
            p.data[i] = p.dtype.cast_value(p.data[i] - lr * update)
          }
        }
      }
    }
  }
}
