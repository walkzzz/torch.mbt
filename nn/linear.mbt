///|
/// Fully connected layer `y = x W^T + b`.
pub struct Linear {
  weight : @tensor.Tensor
  bias : @tensor.Tensor?
  in_features : Int32
  out_features : Int32
}

///|
pub fn Linear::new(
  in_features : Int32,
  out_features : Int32,
  bias~ : Bool = true,
  seed~ : Int32 = -1,
  init~ : Init = Default,
) -> Linear raise @core.TorchError {
  // Feature counts are judged here, at construction, because a zero passes every
  // later gate: `[out, 0]` is an empty tensor, so `Init::fans` divides fine,
  // `numel` is 0 (legal), and `matmul` computes `[N, 0] @ [0, out]` into an
  // output that is *just the bias broadcast*. The network trains, the shapes all
  // check out, and every gradient is zero — a typo becomes a silent constant.
  if in_features < 1 {
    raise @core.InvalidArgument("Linear in_features must be positive")
  }
  if out_features < 1 {
    raise @core.InvalidArgument("Linear out_features must be positive")
  }
  let (fan_in, fan_out) = Init::fans([out_features, in_features])
  let weight = init.tensor(
    [out_features, in_features],
    fan_in~,
    fan_out~,
    requires_grad=true,
    seed~,
  )
  let b = if bias {
    Some(
      init.tensor(
        [out_features],
        fan_in~,
        fan_out~,
        requires_grad=true,
        seed=bias_seed_of(seed),
      ),
    )
  } else {
    None
  }
  { weight, bias: b, in_features, out_features, }
}

///|
pub fn Linear::apply(
  self : Linear,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() < 1 || x.shape[x.rank() - 1] != self.in_features {
    raise @core.ShapeMismatch(
      "Linear expects last dim \{self.in_features}, got \{@core.shape_to_str(x.shape)}",
    )
  }
  let flat = x.reshape([-1, self.in_features])
  // `linear_transposed` takes the weight in the layout this layer stores it, so the
  // decode route never materialises `self.weight.t()`; see that function for the
  // measurement and for the two rules that keep it bit-for-bit the same answer.
  let y = @ops.linear_transposed(flat, self.weight, self.bias)
  let out_shape = Array::make(x.rank(), 0)
  for i in 0..<(x.rank() - 1) {
    out_shape[i] = x.shape[i]
  }
  out_shape[x.rank() - 1] = self.out_features
  y.reshape(out_shape)
}

///|
pub fn Linear::weight(self : Linear) -> @tensor.Tensor {
  self.weight
}

///|
pub fn Linear::bias_tensor(self : Linear) -> @tensor.Tensor? {
  self.bias
}

///|
pub impl Module for Linear with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for Linear with fn parameters(self) {
  match self.bias {
    Some(b) => [self.weight, b]
    None => [self.weight]
  }
}

///|
pub impl Module for Linear with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for Linear with fn name(self) {
  "Linear(\{self.in_features}, \{self.out_features})"
}

///|
pub impl Module for Linear with fn parameter_names(self) {
  match self.bias {
    Some(_) => ["weight", "bias"]
    None => ["weight"]
  }
}
