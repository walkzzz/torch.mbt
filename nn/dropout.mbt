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
  let n = indices.numel()
  let out_shape = Array::make(indices.rank() + 1, 0)
  for i in 0..<indices.rank() {
    out_shape[i] = indices.shape[i]
  }
  out_shape[indices.rank()] = self.dim
  let data = Array::make(n * self.dim, 0.0)
  let idx = Array::make(n, 0)
  for i in 0..<n {
    let row = indices.data[i].to_int()
    if row < 0 || row >= self.num_embeddings {
      raise @core.IndexOutOfBounds(
        "embedding index \{row} outside [0, \{self.num_embeddings})",
      )
    }
    idx[i] = row
    for d in 0..<self.dim {
      data[i * self.dim + d] = self.weight.data[row * self.dim + d]
    }
  }
  @tensor.tracked_output(
    data,
    out_shape,
    self.weight.dtype,
    self.weight.device,
    [self.weight],
    fn(g) {
      let gw = Array::make(self.weight.numel(), 0.0)
      for i in 0..<n {
        for d in 0..<self.dim {
          gw[idx[i] * self.dim + d] = gw[idx[i] * self.dim + d] +
            g[i * self.dim + d]
        }
      }
      @tensor.acc_grad(self.weight, gw)
    },
  )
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
