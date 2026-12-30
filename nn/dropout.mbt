///|
/// Inverted dropout: scales survivors by `1 / (1 - p)` during training.
pub struct Dropout {
  p : Double
  mut training : Bool
  // One stream per layer, advanced by each draw. `Rand::chacha8()` builds a
  // *fixed* stream, so constructing one per call would hand every forward pass
  // the same mask -- a dropout that never moves. S193: a fixed stream is also the
  // same for every *layer* built without a seed, so two `Dropout(0.5)` layers used
  // to drop exactly the same positions; `new` now derives a distinct stream per
  // instance unless the caller passes `seed`.
  rng : @random.Rand
}

///|
/// `seed ~= -1` (the default) derives a fresh stream per instance, which is what
/// makes two layers independent. Pass `seed >= 0` to reproduce a specific mask
/// sequence -- the same convention as `Linear::new`, so a seeded model can be
/// rebuilt exactly and an unseeded one has independent layers.
pub fn Dropout::new(
  p : Double,
  seed~ : Int32 = -1,
) -> Dropout raise @core.TorchError {
  // 正向写法（见 `optim/sgd.mbt`）：`p < 0.0 || p >= 1.0` 对 `NaN` 两侧都是
  // `false`，于是 `Dropout::new(NaN)` 会构造成功，遮罩比较 `rand >= NaN` 恒假，
  // 整层静默丢弃全部元素——不报错，只是"什么都没留下"。
  if !(p >= 0.0 && p < 1.0) {
    raise @core.InvalidArgument("dropout probability must be in [0, 1)")
  }
  // Negating the counter keeps the derived key in the negative half, where no
  // explicit `seed >= 0` can reach it: a caller-passed seed and a derived one
  // never land on the same stream by accident.
  let key = if seed >= 0 { seed } else { -1 - @core.fresh_id() }
  {
    p,
    training: true,
    rng: @random.Rand::chacha8(seed=@tensor.seed_bytes(key)),
  }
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

///|
pub impl Module for Dropout with fn parameter_names(self) {
  ignore(self)
  []
}
