///|
/// Stochastic gradient descent with optional momentum, weight decay and Nesterov.
pub struct SGD {
  params : Array[@tensor.Tensor]
  mut lr : Double
  momentum : Double
  weight_decay : Double
  nesterov : Bool
  decay_skip : Array[Bool]
  lr_scale : Array[Double]
  velocity : Array[Array[Double]]
  mut steps : Int32
}

///|
pub fn SGD::new(
  params : Array[@tensor.Tensor],
  lr : Double,
  momentum~ : Double = 0.0,
  weight_decay~ : Double = 0.0,
  nesterov~ : Bool = false,
  exempt_rank~ : Int32 = -1,
  lr_scale~ : Array[Double] = [],
) -> SGD raise @core.TorchError {
  // Ranges are written positively -- `!(x > 0)` rather than `x <= 0` -- because
  // every comparison against `NaN` is false, so a "reject if out of range" test
  // lets it through. A `NaN` rate makes the first `p = p - lr * v` write `NaN`
  // into every parameter, and a `NaN` momentum does the same one step later
  // through the velocity buffer; neither is noticeable afterwards, so both are
  // refused here. The bounds themselves are unchanged: `0.0 < lr` and
  // `0.0 <= momentum < 1.0`.
  if !(lr > 0.0) {
    raise @core.InvalidArgument("SGD learning rate must be positive")
  }
  if !(momentum >= 0.0 && momentum < 1.0) {
    raise @core.InvalidArgument("SGD momentum must be in [0, 1)")
  }
  if nesterov && momentum == 0.0 {
    raise @core.InvalidArgument(
      "Nesterov momentum requires a non-zero momentum",
    )
  }
  // The fourth knob, and the only one this constructor did not judge. `Adam`,
  // `AdamW` and `RMSprop` have all refused a negative (or NaN) decay for a
  // while; `SGD` accepted it and computed `grad + weight_decay * p`, which for
  // `-0.5` is a pull *away* from zero. Measured on a parameter of 1.0 with a
  // zero gradient, one step at `lr = 1.0` and `weight_decay = -0.5` ends at 1.5:
  // the "regulariser" grew the weight by 50%. `NaN` is worse — it passes
  // `!= 0.0`, then writes `NaN` into every parameter on the first step, and a
  // NaN loss afterwards looks like a data problem.
  if !(weight_decay >= 0.0) {
    raise @core.InvalidArgument("SGD weight decay must not be negative")
  }
  let lr_scale = lr_scale_or_ones(params, lr_scale)
  let velocity : Array[Array[Double]] = []
  for p in params {
    velocity.push(Array::make(p.numel(), 0.0))
  }
  {
    params,
    lr,
    momentum,
    weight_decay,
    nesterov,
    decay_skip: decay_skip_mask(params, exempt_rank~),
    lr_scale,
    velocity,
    steps: 0,
  }
}

///|
pub fn SGD::learning_rate(self : SGD) -> Double {
  self.lr
}

///|
pub fn SGD::set_learning_rate(
  self : SGD,
  lr : Double,
) -> Unit raise @core.TorchError {
  // The same positive form as the constructor: a live rate of `NaN` would be
  // just as poisonous as a `NaN` one at construction.
  if !(lr > 0.0) {
    raise @core.InvalidArgument("SGD learning rate must be positive")
  }
  self.lr = lr
}

///|
pub fn SGD::zero_grad(self : SGD) -> Unit {
  for p in self.params {
    p.zero_grad()
  }
}

///|
pub fn SGD::step(self : SGD) -> Unit {
  self.steps = self.steps + 1
  for pi in 0..<self.params.length() {
    let p = self.params[pi]
    match p.grad {
      None => ()
      Some(g) => {
        let vel = self.velocity[pi]
        let lr = self.lr * self.lr_scale[pi]
        for i in 0..<p.numel() {
          let mut grad = g[i]
          if self.weight_decay != 0.0 && !self.decay_skip[pi] {
            grad = grad + self.weight_decay * p.data[i]
          }
          if self.momentum != 0.0 {
            vel[i] = self.momentum * vel[i] + grad
            grad = if self.nesterov {
              grad + self.momentum * vel[i]
            } else {
              vel[i]
            }
          }
          p.data[i] = p.dtype.cast_value(p.data[i] - lr * grad)
        }
      }
    }
  }
}

///|
/// Sum of squares of a tensor, the canonical convex test objective.
pub fn quadratic_loss(
  w : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  @ops.mul(w, w)
}

///|
/// Scales gradients in place so that their global L2 norm is at most `max_norm`.
///
/// Non-finite gradients are **not** rescaled: an infinite norm cannot be pulled
/// under a finite budget by any finite factor, so the scale would be `0` and every
/// element would come out `NaN` (infinite ones) or `0` (finite ones) — clipping
/// would fail in exactly the case it exists for, and would take the finite part of
/// the same tensor down with it. Such gradients are left as they are and the
/// returned norm reports `inf` (or `NaN`), which is the caller's signal to drop the
/// step, zero the gradients or stop.
pub fn clip_grad_norm(
  params : Array[@tensor.Tensor],
  max_norm : Double,
) -> Double raise @core.TorchError {
  // NaN-safe form: `x <= 0.0` is false for NaN, so it would pass.
  if !(max_norm > 0.0) {
    raise @core.InvalidArgument("clip_grad_norm requires a positive max_norm")
  }
  let mut total = 0.0
  for p in params {
    match p.grad {
      Some(g) =>
        for v in g {
          total = total + v * v
        }
      None => ()
    }
  }
  let norm = total.sqrt()
  // `NaN > max_norm` already falls through; only a finite norm above budget can be
  // scaled without manufacturing `inf * 0`.
  if norm > max_norm && !norm.is_inf() {
    let scale = max_norm / (norm + 1.0e-6)
    for p in params {
      match p.grad {
        Some(g) =>
          for i in 0..<g.length() {
            g[i] = g[i] * scale
          }
        None => ()
      }
    }
  }
  norm
}

///|
/// L2 norm of each parameter's gradient, in the same order as `params`.
/// Parameters without a gradient report `0.0`.
pub fn grad_norms(params : Array[@tensor.Tensor]) -> Array[Double] {
  let out : Array[Double] = []
  for p in params {
    let mut total = 0.0
    match p.grad {
      Some(g) =>
        for v in g {
          total = total + v * v
        }
      None => ()
    }
    out.push(total.sqrt())
  }
  out
}

///|
/// Per-parameter gradient clipping.
///
/// Each parameter's gradient is scaled down independently so that no single
/// tensor exceeds `max_norm`, then the reported value is the norm of the clipped
/// vector, `sqrt(sum_i min(norm_i, max_norm)^2)`. One exploding layer is capped
/// without shrinking every other layer's update along with it, which is what the
/// global variant does.
///
/// As in `clip_grad_norm`, a non-finite norm is not scaled and is accounted for at
/// its real value, so the reported number never claims a clip that did not happen.
pub fn clip_grad_norm_per_param(
  params : Array[@tensor.Tensor],
  max_norm : Double,
) -> Double raise @core.TorchError {
  // NaN-safe form: `x <= 0.0` is false for NaN, so it would pass.
  if !(max_norm > 0.0) {
    raise @core.InvalidArgument("clip_grad_norm requires a positive max_norm")
  }
  let norms = grad_norms(params)
  let mut total = 0.0
  for i, norm in norms {
    if norm > max_norm {
      if norm.is_inf() {
        // 按实际范数记账（inf），不谎报成 max_norm。
        total = total + norm * norm
      } else {
        total = total + max_norm * max_norm
        let scale = max_norm / (norm + 1.0e-6)
        match params[i].grad {
          Some(g) =>
            for j in 0..<g.length() {
              g[j] = g[j] * scale
            }
          None => ()
        }
      }
    } else {
      total = total + norm * norm
    }
  }
  total.sqrt()
}

///|
/// Clamps every gradient element into `[-max_value, max_value]`.
pub fn clip_grad_value(
  params : Array[@tensor.Tensor],
  max_value : Double,
) -> Unit raise @core.TorchError {
  // NaN-safe form, as in `clip_grad_norm`.
  if !(max_value > 0.0) {
    raise @core.InvalidArgument("clip_grad_value requires a positive max_value")
  }
  for p in params {
    match p.grad {
      Some(g) =>
        for i in 0..<g.length() {
          if g[i] > max_value {
            g[i] = max_value
          } else if g[i] < -max_value {
            g[i] = -max_value
          }
        }
      None => ()
    }
  }
}
