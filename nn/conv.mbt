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
