///|
/// Adam optimizer (Kingma & Ba, 2015). With `decoupled_decay` enabled it behaves
/// as AdamW (Loshchilov & Hutter, 2019).
pub struct Adam {
  params : Array[@tensor.Tensor]
  mut lr : Double
  beta1 : Double
  beta2 : Double
  eps : Double
  weight_decay : Double
  decoupled_decay : Bool
  decay_skip : Array[Bool]
  lr_scale : Array[Double]
  m : Array[Array[Double]]
  v : Array[Array[Double]]
  mut steps : Int32
}

///|
pub fn Adam::new(
  params : Array[@tensor.Tensor],
  lr~ : Double = 1.0e-3,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.999,
  eps~ : Double = 1.0e-8,
  weight_decay~ : Double = 0.0,
  exempt_rank~ : Int32 = -1,
  lr_scale~ : Array[Double] = [],
) -> Adam raise @core.TorchError {
  // 正向写法（见 `optim/sgd.mbt`），外加两条此前完全没查的 `eps` 与
  // `weight_decay`：`step` 里算的是 `update = lr * m_hat / (sqrt(v_hat) + eps)`，
  // 负的 `eps` 会让分母变成 0（除零得 `inf`）或变号（更新反向），而负的
  // `weight_decay` 在 L2 一支里等于把权重推向增长、在 decoupled 一支里等于加法。
  // 两个都只在构造时能挡住。
  judge_learning_rate(lr, "Adam")
  if !(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0) {
    raise @core.InvalidArgument("Adam betas must be in [0, 1)")
  }
  if !(eps > 0.0) {
    raise @core.InvalidArgument("Adam epsilon must be positive")
  }
  if !(weight_decay >= 0.0) {
    raise @core.InvalidArgument("Adam weight decay must not be negative")
  }
  {
    params,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    decoupled_decay: false,
    decay_skip: decay_skip_mask(params, exempt_rank~),
    lr_scale: lr_scale_or_ones(params, lr_scale),
    m: zeros_like_params(params),
    v: zeros_like_params(params),
    steps: 0,
  }
}

///|
/// AdamW: Adam with decoupled weight decay.
pub fn adamw(
  params : Array[@tensor.Tensor],
  lr~ : Double = 1.0e-3,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.999,
  eps~ : Double = 1.0e-8,
  weight_decay~ : Double = 1.0e-2,
  exempt_rank~ : Int32 = -1,
  lr_scale~ : Array[Double] = [],
) -> Adam raise @core.TorchError {
  judge_learning_rate(lr, "AdamW")
  if !(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0) {
    raise @core.InvalidArgument("AdamW betas must be in [0, 1)")
  }
  if !(eps > 0.0) {
    raise @core.InvalidArgument("AdamW epsilon must be positive")
  }
  if !(weight_decay >= 0.0) {
    raise @core.InvalidArgument("AdamW weight decay must not be negative")
  }
  {
    params,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    decoupled_decay: true,
    decay_skip: decay_skip_mask(params, exempt_rank~),
    lr_scale: lr_scale_or_ones(params, lr_scale),
    m: zeros_like_params(params),
    v: zeros_like_params(params),
    steps: 0,
  }
}

///|
fn zeros_like_params(params : Array[@tensor.Tensor]) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = []
  for p in params {
    out.push(Array::make(p.numel(), 0.0))
  }
  out
}

///|
pub fn Adam::learning_rate(self : Adam) -> Double {
  self.lr
}

///|
pub fn Adam::set_learning_rate(
  self : Adam,
  lr : Double,
) -> Unit raise @core.TorchError {
  judge_learning_rate(lr, "Adam")
  self.lr = lr
}

///|
pub fn Adam::zero_grad(self : Adam) -> Unit {
  for p in self.params {
    p.zero_grad()
  }
}

///|
pub fn Adam::step(self : Adam) -> Unit {
  self.steps = self.steps + 1
  let t = self.steps.to_double()
  let bias1 = 1.0 - @math.pow(self.beta1, t)
  let bias2 = 1.0 - @math.pow(self.beta2, t)
  for pi in 0..<self.params.length() {
    let p = self.params[pi]
    match p.grad {
      None => ()
      Some(g) => {
        let m = self.m[pi]
        let v = self.v[pi]
        let lr = self.lr * self.lr_scale[pi]
        for i in 0..<p.numel() {
          let grad = g[i]
          m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * grad
          v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * grad * grad
          let m_hat = m[i] / bias1
          let v_hat = v[i] / bias2
          let denom = v_hat.sqrt() + self.eps
          let mut update = lr * m_hat / denom
          if self.weight_decay != 0.0 && !self.decay_skip[pi] {
            update = if self.decoupled_decay {
              // Decoupled decay shrinks the weights independently of the moments.
              update + lr * self.weight_decay * p.data[i]
            } else {
              // L2 regularization folds into the (bias-corrected) gradient.
              lr * (m_hat + self.weight_decay * p.data[i]) / denom
            }
          }
          p.data[i] = p.dtype.cast_value(p.data[i] - update)
        }
        // The buffer moved, so any graph built against the old weights must be
        // refused rather than differentiated against numbers it never read.
        p.mark_modified()
      }
    }
  }
}
