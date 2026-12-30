///|
/// Runs modules in sequence.
pub struct Sequential {
  modules : Array[&Module]
}

///|
pub fn Sequential::new(modules : Array[&Module]) -> Sequential {
  { modules, }
}

///|
pub fn Sequential::push(self : Sequential, layer : &Module) -> Unit {
  self.modules.push(layer)
}

///|
pub fn Sequential::length(self : Sequential) -> Int32 {
  self.modules.length()
}

///|
pub fn Sequential::describe(self : Sequential) -> String {
  let buf = StringBuilder()
  buf.write_string("Sequential(\n")
  for i, m in self.modules {
    buf.write_string("  (\{i}): \{m.name()}\n")
  }
  buf.write_string(")")
  buf.to_string()
}

///|
pub fn Sequential::params(self : Sequential) -> Array[@tensor.Tensor] {
  let params : Array[@tensor.Tensor] = []
  for m in self.modules {
    for p in m.parameters() {
      params.push(p)
    }
  }
  params
}

///|
pub fn Sequential::apply(
  self : Sequential,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let mut current = x
  for m in self.modules {
    current = m.forward(current)
  }
  current
}

///|
pub impl Module for Sequential with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for Sequential with fn parameters(self) {
  self.params()
}

///|
pub impl Module for Sequential with fn set_training(self, flag) {
  for m in self.modules {
    m.set_training(flag)
  }
}

///|
pub impl Module for Sequential with fn name(self) {
  ignore(self)
  "Sequential"
}

///|
pub impl Module for Sequential with fn parameter_names(self) {
  let out : Array[String] = []
  for i, m in self.modules {
    for n in prefix_names(i.to_string(), m.parameter_names()) {
      out.push(n)
    }
  }
  out
}
