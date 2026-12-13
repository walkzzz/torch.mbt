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
