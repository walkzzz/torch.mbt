///|
/// Inverted dropout: scales survivors by `1 / (1 - p)` during training.
pub struct Dropout {
  p : Double
  mut training : Bool
}

///|
pub fn Dropout::new(p : Double) -> Dropout raise @core.TorchError {
  if p < 0.0 || p >= 1.0 {
    raise @core.InvalidArgument("dropout probability must be in [0, 1)")
  }
  { p, training: true, }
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
  let rng = @random.Rand::chacha8()
  for i in 0..<x.numel() {
    let keep = rng.double(min=0.0, max=1.0) >= self.p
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
/// Lookup table: indices -> embedding vectors.
pub struct Embedding {
  weight : @tensor.Tensor
  num_embeddings : Int32
  dim : Int32
}

///|
pub fn Embedding::new(
  num_embeddings : Int32,
  dim : Int32,
  seed~ : Int32 = -1,
) -> Embedding raise @core.TorchError {
  let bound = 1.0 / dim.to_double().sqrt()
  {
    weight: @tensor.uniform(
      [num_embeddings, dim],
      -bound,
      bound,
      requires_grad=true,
      seed~,
    ),
    num_embeddings,
    dim,
  }
}

///|
pub fn Embedding::apply(
  self : Embedding,
  indices : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  // The gather (forward + scatter-add backward) lives in `ops` so the IR can
  // execute exactly the same code path instead of re-deriving it.
  @ops.embedding_gather(self.weight, indices)
}

///|
pub impl Module for Embedding with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for Embedding with fn parameters(self) {
  [self.weight]
}

///|
pub impl Module for Embedding with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for Embedding with fn name(self) {
  "Embedding(\{self.num_embeddings}, \{self.dim})"
}
