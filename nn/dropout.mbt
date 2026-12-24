///|
/// Inverted dropout: scales survivors by `1 / (1 - p)` during training.
pub struct Dropout {
  p : Double
  mut training : Bool
  // One stream per layer, advanced by each draw. `Rand::chacha8()` builds a
  // *fixed* stream, so constructing one per call would hand every forward pass
  // the same mask -- a dropout that never moves.
  rng : @random.Rand
}

///|
pub fn Dropout::new(p : Double) -> Dropout raise @core.TorchError {
  // 正向写法（见 `optim/sgd.mbt`）：`p < 0.0 || p >= 1.0` 对 `NaN` 两侧都是
  // `false`，于是 `Dropout::new(NaN)` 会构造成功，遮罩比较 `rand >= NaN` 恒假，
  // 整层静默丢弃全部元素——不报错，只是"什么都没留下"。
  if !(p >= 0.0 && p < 1.0) {
    raise @core.InvalidArgument("dropout probability must be in [0, 1)")
  }
  { p, training: true, rng: @random.Rand::chacha8(), }
}

///|
pub fn Dropout::train(self : Dropout, flag : Bool) -> Unit {
  self.training = flag
}

///|
pub fn Dropout::apply(
  self : Dropout,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if !self.training || self.p == 0.0 {
    return x
  }
  let mask_data = Array::make(x.numel(), 0.0)
  for i in 0..<x.numel() {
    let keep = self.rng.double(min=0.0, max=1.0) >= self.p
    mask_data[i] = if keep { 1.0 / (1.0 - self.p) } else { 0.0 }
  }
  let mask = @tensor.Tensor::from_data(mask_data, x.shape)
  @ops.mul(x, mask)
}

///|
pub impl Module for Dropout with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for Dropout with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for Dropout with fn set_training(self, flag) {
  self.training = flag
}

///|
pub impl Module for Dropout with fn name(self) {
  "Dropout(p=\{self.p})"
}
