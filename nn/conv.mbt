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
        seed=if seed < 0 { -1 } else { seed + 1 },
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
