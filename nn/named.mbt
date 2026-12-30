///|
/// Parameters keyed by their path inside the module: `"0.weight"`, `"2.bias"`.
///
/// The key comes from `Module::parameter_names`, not from `Tensor::name`. A
/// tensor label is a debugging string that nothing keeps unique, so a model built
/// out of two `Linear` layers would otherwise produce two `"weight"` entries and
/// a checkpoint written that way could not be told apart slot by slot. A path is
/// what makes `load_state_dict` order-independent: the entry says where it goes,
/// instead of relying on `parameters()` returning the same order it did when the
/// checkpoint was written.
///
/// Raises if the module reports a different number of names than tensors, if a
/// name is empty, or if two names collide. All three are bugs in that module, and
/// all three would otherwise turn into a checkpoint that loads into the wrong
/// slot without anyone noticing.
pub fn named_parameters(
  model : &Module,
) -> Array[(String, @tensor.Tensor)] raise @core.TorchError {
  let params = model.parameters()
  let names = model.parameter_names()
  if names.length() != params.length() {
    raise @core.InvalidArgument(
      "module '\{model.name()}' reports \{names.length()} parameter names for \{params.length()} parameters",
    )
  }
  let out : Array[(String, @tensor.Tensor)] = []
  for i, name in names {
    if name.length() == 0 {
      raise @core.InvalidArgument(
        "module '\{model.name()}' leaves parameter \{i} unnamed",
      )
    }
    for j, entry in out {
      if entry.0 == name {
        raise @core.InvalidArgument(
          "module '\{model.name()}' names two parameters '\{name}' (slots \{j} and \{i})",
        )
      }
    }
    out.push((name, params[i]))
  }
  out
}

///|
/// The same list as `named_parameters`, under the name checkpoints use.
///
/// A separate entry point rather than an alias so the two can be documented in
/// their own terms: `state_dict` is the save/load surface, and `named_parameters`
/// is the enumeration a caller iterates. They are the same data today, and
/// `state_dict` is what `save_state`/`load_state` are built on.
pub fn state_dict(
  model : &Module,
) -> Array[(String, @tensor.Tensor)] raise @core.TorchError {
  named_parameters(model)
}

///|
/// Copies named entries into a module's live parameters, in place.
///
/// The lookup is by key, so the payload does not have to be in `parameters()`
/// order: entries are matched by name and a saved model keeps loading after an
/// unrelated layer is inserted elsewhere in the stack. What is *not* tolerated is
/// a key that does not line up: a missing name, an extra name, a duplicated name
/// and a shape that differs from the parameter is each a `TorchError`, and all
/// checks run before any parameter is written — the tensors are live, so a
/// half-applied load would leave the model in a state no caller asked for.
///
/// dtypes may differ, the way `load_parameters` allows it: values go through
/// `DType::cast_value` into the parameter's dtype.
///
/// Returns the number of parameters restored.
pub fn load_state_dict(
  model : &Module,
  entries : Array[(String, @tensor.Tensor)],
) -> Int32 raise @core.TorchError {
  let params = model.parameters()
  let names = model.parameter_names()
  if names.length() != params.length() {
    raise @core.InvalidArgument(
      "module '\{model.name()}' reports \{names.length()} parameter names for \{params.length()} parameters",
    )
  }
  if entries.length() != names.length() {
    raise @core.ShapeMismatch(
      "state dict holds \{entries.length()} entries, module '\{model.name()}' has \{names.length()} parameters",
    )
  }
  for i, entry in entries {
    for j, other in entries {
      if i > j && other.0 == entry.0 {
        raise @core.InvalidArgument(
          "state dict holds two entries named '\{entry.0}'",
        )
      }
    }
  }
  // Resolve every slot first, then write: see the doc comment above.
  let landed : Array[@tensor.Tensor] = []
  for i, name in names {
    let mut hit : @tensor.Tensor? = None
    for entry in entries {
      if entry.0 == name {
        hit = Some(entry.1)
      }
    }
    match hit {
      None =>
        raise @core.InvalidArgument("state dict has no entry for '\{name}'")
      Some(tensor) => {
        let target = params[i]
        if tensor.shape != target.shape {
          raise @core.ShapeMismatch(
            "state dict entry '\{name}' is \{@core.shape_to_str(tensor.shape)}, parameter is \{@core.shape_to_str(target.shape)}",
          )
        }
        landed.push(tensor)
      }
    }
  }
  let mut restored = 0
  for i, target in params {
    let tensor = landed[i]
    for j in 0..<target.numel() {
      target.data[j] = target.dtype.cast_value(tensor.data[j])
    }
    target.mark_modified()
    restored = restored + 1
  }
  restored
}
