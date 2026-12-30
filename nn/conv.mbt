///|
/// 2-D convolution layer.
pub struct Conv2d {
  weight : @tensor.Tensor
  bias : @tensor.Tensor?
  stride : Int32
  padding : Int32
}

///|
pub fn Conv2d::new(
  in_channels : Int32,
  out_channels : Int32,
  kernel_size : Int32,
  stride~ : Int32 = 1,
  padding~ : Int32 = 0,
  bias~ : Bool = true,
  seed~ : Int32 = -1,
  init~ : Init = Default,
) -> Conv2d raise @core.TorchError {
  // Same judgement, same place, as `MaxPool2d::new` / `AvgPool2d::new`: a layer
  // that cannot mean anything should not exist. `kernel_size = 0` was the worst
  // of the five — it constructed, and `apply` **succeeded** with an output
  // *larger* than the input (`padded_h - 0 + 1`), filled with the bias alone,
  // because an empty kernel accumulates nothing. A typo turned into a layer that
  // trains and learns nothing. `stride = 0` and `padding < 0` were refused by
  // `@ops.conv2d` at apply time, which is one call too late and under a message
  // that names the op rather than the layer that was built wrong.
  if in_channels < 1 {
    raise @core.InvalidArgument("Conv2d in_channels must be positive")
  }
  if out_channels < 1 {
    raise @core.InvalidArgument("Conv2d out_channels must be positive")
  }
  if kernel_size < 1 {
    raise @core.InvalidArgument("Conv2d kernel must be positive")
  }
  if stride < 1 {
    raise @core.InvalidArgument("Conv2d stride must be positive")
  }
  if padding < 0 {
    raise @core.InvalidArgument("Conv2d padding must not be negative")
  }
  let fan_in = in_channels * kernel_size * kernel_size
  let fan_out = out_channels * kernel_size * kernel_size
  let weight = init.tensor(
    [out_channels, in_channels, kernel_size, kernel_size],
    fan_in~,
    fan_out~,
    requires_grad=true,
    seed~,
  )
  let b = if bias {
    Some(
      init.tensor(
        [out_channels],
        fan_in~,
        fan_out~,
        requires_grad=true,
        seed=bias_seed_of(seed),
      ),
    )
  } else {
    None
  }
  { weight, bias: b, stride, padding, }
}

///|
pub fn Conv2d::apply(
  self : Conv2d,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  @ops.conv2d(
    x,
    self.weight,
    self.bias,
    stride=self.stride,
    padding=self.padding,
  )
}

///|
/// The kernel, shaped `[out_channels, in_channels, k, k]`.
///
/// Exposed because deploying a trained layer means moving its kernel into a
/// document, and the export path has to read it without the layer's help.
pub fn Conv2d::weight(self : Conv2d) -> @tensor.Tensor {
  self.weight
}

///|
/// The bias, if the layer was built with one.
pub fn Conv2d::bias_tensor(self : Conv2d) -> @tensor.Tensor? {
  self.bias
}

///|
pub fn Conv2d::stride(self : Conv2d) -> Int32 {
  self.stride
}

///|
pub fn Conv2d::padding(self : Conv2d) -> Int32 {
  self.padding
}

///|
pub impl Module for Conv2d with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for Conv2d with fn parameters(self) {
  match self.bias {
    Some(b) => [self.weight, b]
    None => [self.weight]
  }
}

///|
pub impl Module for Conv2d with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for Conv2d with fn name(self) {
  "Conv2d(k=\{self.weight.shape[2]}, s=\{self.stride}, p=\{self.padding})"
}

///|
pub impl Module for Conv2d with fn parameter_names(self) {
  match self.bias {
    Some(_) => ["weight", "bias"]
    None => ["weight"]
  }
}
