///|
/// A module that hands its input back unchanged.
///
/// It exists so that optional parts of an architecture can be filled without
/// branching: a residual branch that is switched off and an `Identity` pass have
/// the same shape, the same zero parameter count and the same position in a
/// `Sequential` description, so swapping one for the other changes nothing that
/// a checkpoint or a printed summary can see.
pub struct Identity {
  mut training : Bool
}

///|
pub fn Identity::new() -> Identity {
  { training: false, }
}

///|
pub fn Identity::apply(self : Identity, x : @tensor.Tensor) -> @tensor.Tensor {
  ignore(self)
  x
}

///|
pub impl Module for Identity with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for Identity with fn parameters(self) {
  ignore(self)
  []
}

///|
pub impl Module for Identity with fn set_training(self, flag) {
  self.training = flag
}

///|
pub impl Module for Identity with fn name(self) {
  ignore(self)
  "Identity"
}

///|
pub impl Module for Identity with fn parameter_names(self) {
  ignore(self)
  []
}
