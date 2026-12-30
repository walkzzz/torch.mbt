///|
/// An indexable stack of modules.
///
/// `Sequential` can only be run from the front, which is enough for a plain
/// feed-forward stack but not for the two things architectures actually ask for:
/// routing a tensor to the *n*-th block (residual towers, per-layer probing) and
/// keeping the blocks addressable after construction. `ModuleList` keeps the
/// modules in an array, so `apply_at` reaches one block and `apply` still runs
/// them in order when the stack really is sequential.
///
/// Order is the only thing shared with the caller: parameter order follows the
/// list, so a checkpoint written before an insertion will not line up afterwards.
pub struct ModuleList {
  modules : Array[&Module]
}

///|
pub fn ModuleList::new(modules : Array[&Module]) -> ModuleList {
  { modules, }
}

///|
pub fn ModuleList::push(self : ModuleList, layer : &Module) -> Unit {
  self.modules.push(layer)
}

///|
pub fn ModuleList::length(self : ModuleList) -> Int32 {
  self.modules.length()
}

///|
pub fn ModuleList::get(
  self : ModuleList,
  index : Int32,
) -> &Module raise @core.TorchError {
  if index < 0 || index >= self.modules.length() {
    raise @core.InvalidArgument(
      "module list index \{index} out of range for \{self.modules.length()} modules",
    )
  }
  self.modules[index]
}

///|
pub fn ModuleList::set_at(
  self : ModuleList,
  index : Int32,
  layer : &Module,
) -> Unit raise @core.TorchError {
  if index < 0 || index >= self.modules.length() {
    raise @core.InvalidArgument(
      "module list index \{index} out of range for \{self.modules.length()} modules",
    )
  }
  self.modules[index] = layer
}

///|
pub fn ModuleList::describe(self : ModuleList) -> String {
  let buf = StringBuilder()
  buf.write_string("ModuleList(\n")
  for i, m in self.modules {
    buf.write_string("  (\{i}): \{m.name()}\n")
  }
  buf.write_string(")")
  buf.to_string()
}

///|
pub fn ModuleList::params(self : ModuleList) -> Array[@tensor.Tensor] {
  let params : Array[@tensor.Tensor] = []
  for m in self.modules {
    for p in m.parameters() {
      params.push(p)
    }
  }
  params
}

///|
/// Runs the whole list in order.
pub fn ModuleList::apply(
  self : ModuleList,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let mut current = x
  for m in self.modules {
    current = m.forward(current)
  }
  current
}

///|
/// Runs a single block, which is what makes the list different from a stack.
pub fn ModuleList::apply_at(
  self : ModuleList,
  index : Int32,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  self.get(index).forward(x)
}

///|
pub impl Module for ModuleList with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for ModuleList with fn parameters(self) {
  self.params()
}

///|
pub impl Module for ModuleList with fn set_training(self, flag) {
  for m in self.modules {
    m.set_training(flag)
  }
}

///|
pub impl Module for ModuleList with fn name(self) {
  ignore(self)
  "ModuleList"
}

///|
pub impl Module for ModuleList with fn parameter_names(self) {
  let out : Array[String] = []
  for i, m in self.modules {
    for n in prefix_names(i.to_string(), m.parameter_names()) {
      out.push(n)
    }
  }
  out
}
