///|
/// 2-D max pooling layer. Like `torch.nn.MaxPool2d` with a square kernel and an
/// optional square stride that defaults to the kernel size.
pub struct MaxPool2d {
  kernel : Int32
  stride : Int32
}

///|
pub fn MaxPool2d::new(
  kernel_size : Int32,
  stride~ : Int32 = 0,
) -> MaxPool2d raise @core.TorchError {
  if kernel_size < 1 {
    raise @core.InvalidArgument("MaxPool2d kernel must be positive")
  }
  if stride < 0 {
    raise @core.InvalidArgument("MaxPool2d stride must be non-negative")
  }
  { kernel: kernel_size, stride, }
}

///|
pub fn MaxPool2d::apply(
  self : MaxPool2d,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  @ops.max_pool2d(x, self.kernel, stride=self.stride)
}

///|
pub impl Module for MaxPool2d with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for MaxPool2d with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for MaxPool2d with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for MaxPool2d with fn name(self) {
  let s = if self.stride == 0 { self.kernel } else { self.stride }
  "MaxPool2d(k=\{self.kernel}, s=\{s})"
}

///|
/// 2-D average pooling layer with `count_include_pad` semantics (no padding).
pub struct AvgPool2d {
  kernel : Int32
  stride : Int32
}

///|
pub fn AvgPool2d::new(
  kernel_size : Int32,
  stride~ : Int32 = 0,
) -> AvgPool2d raise @core.TorchError {
  if kernel_size < 1 {
    raise @core.InvalidArgument("AvgPool2d kernel must be positive")
  }
  if stride < 0 {
    raise @core.InvalidArgument("AvgPool2d stride must be non-negative")
  }
  { kernel: kernel_size, stride, }
}

///|
pub fn AvgPool2d::apply(
  self : AvgPool2d,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  @ops.avg_pool2d(x, self.kernel, stride=self.stride)
}

///|
pub impl Module for AvgPool2d with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for AvgPool2d with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for AvgPool2d with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for AvgPool2d with fn name(self) {
  let s = if self.stride == 0 { self.kernel } else { self.stride }
  "AvgPool2d(k=\{self.kernel}, s=\{s})"
}

///|
pub impl Module for MaxPool2d with fn parameter_names(self) {
  ignore(self)
  []
}

///|
pub impl Module for AvgPool2d with fn parameter_names(self) {
  ignore(self)
  []
}
