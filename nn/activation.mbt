///|
pub struct ReLU {
  placeholder : Unit
}

///|
pub fn ReLU::new() -> ReLU {
  { placeholder: (), }
}

///|
pub struct Sigmoid {
  placeholder : Unit
}

///|
pub fn Sigmoid::new() -> Sigmoid {
  { placeholder: (), }
}

///|
pub struct Tanh {
  placeholder : Unit
}

///|
pub fn Tanh::new() -> Tanh {
  { placeholder: (), }
}

///|
pub struct SoftmaxLayer {
  dim : Int32
}

///|
pub fn SoftmaxLayer::new(dim~ : Int32 = -1) -> SoftmaxLayer {
  { dim, }
}

///|
pub impl Module for ReLU with fn forward(self, x) {
  ignore(self)
  @ops.relu(x)
}

///|
pub impl Module for ReLU with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for ReLU with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for ReLU with fn name(self) {
  ignore(self)
  "ReLU"
}

///|
pub impl Module for Sigmoid with fn forward(self, x) {
  ignore(self)
  @ops.sigmoid(x)
}

///|
pub impl Module for Sigmoid with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for Sigmoid with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for Sigmoid with fn name(self) {
  ignore(self)
  "Sigmoid"
}

///|
pub impl Module for Tanh with fn forward(self, x) {
  ignore(self)
  @ops.tanh(x)
}

///|
pub impl Module for Tanh with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for Tanh with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for Tanh with fn name(self) {
  ignore(self)
  "Tanh"
}

///|
pub impl Module for SoftmaxLayer with fn forward(self, x) {
  @ops.softmax(x, dim=self.dim)
}

///|
pub impl Module for SoftmaxLayer with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for SoftmaxLayer with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for SoftmaxLayer with fn name(self) {
  "Softmax(dim=\{self.dim})"
}

///|
/// GELU (tanh approximation), the default activation of most transformer stacks.
pub struct GELU {
  placeholder : Unit
}

///|
pub fn GELU::new() -> GELU {
  { placeholder: (), }
}

///|
/// SiLU / Swish: `x * sigmoid(x)`.
pub struct SiLU {
  placeholder : Unit
}

///|
pub fn SiLU::new() -> SiLU {
  { placeholder: (), }
}

///|
/// Leaky ReLU, with the negative slope carried on the module so it can be read
/// back out of a saved description.
pub struct LeakyReLU {
  slope : Double
}

///|
pub fn LeakyReLU::new(slope~ : Double = 0.01) -> LeakyReLU {
  { slope, }
}

///|
pub fn LeakyReLU::slope(self : LeakyReLU) -> Double {
  self.slope
}

///|
pub impl Module for GELU with fn forward(self, x) {
  ignore(self)
  @ops.gelu(x)
}

///|
pub impl Module for GELU with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for GELU with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for GELU with fn name(self) {
  ignore(self)
  "GELU"
}

///|
pub impl Module for SiLU with fn forward(self, x) {
  ignore(self)
  @ops.silu(x)
}

///|
pub impl Module for SiLU with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for SiLU with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for SiLU with fn name(self) {
  ignore(self)
  "SiLU"
}

///|
pub impl Module for LeakyReLU with fn forward(self, x) {
  @ops.leaky_relu(x, slope=self.slope)
}

///|
pub impl Module for LeakyReLU with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for LeakyReLU with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for LeakyReLU with fn name(self) {
  "LeakyReLU(slope=\{self.slope})"
}

///|
/// Flattens every dimension except the batch dimension.
pub struct Flatten {
  start_dim : Int32
}

///|
pub fn Flatten::new(start_dim~ : Int32 = 1) -> Flatten {
  { start_dim, }
}

///|
pub impl Module for Flatten with fn forward(self, x) {
  x.flatten_from(self.start_dim)
}

///|
pub impl Module for Flatten with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for Flatten with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for Flatten with fn name(self) {
  ignore(self)
  "Flatten"
}

///|
pub impl Module for ReLU with fn parameter_names(self) {
  ignore(self)
  []
}

///|
pub impl Module for Sigmoid with fn parameter_names(self) {
  ignore(self)
  []
}

///|
pub impl Module for Tanh with fn parameter_names(self) {
  ignore(self)
  []
}

///|
pub impl Module for SoftmaxLayer with fn parameter_names(self) {
  ignore(self)
  []
}

///|
pub impl Module for GELU with fn parameter_names(self) {
  ignore(self)
  []
}

///|
pub impl Module for SiLU with fn parameter_names(self) {
  ignore(self)
  []
}

///|
pub impl Module for LeakyReLU with fn parameter_names(self) {
  ignore(self)
  []
}

///|
pub impl Module for Flatten with fn parameter_names(self) {
  ignore(self)
  []
}
