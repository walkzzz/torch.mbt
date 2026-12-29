///|
/// Format tag stored in every checkpoint so a payload from a different caller
/// fails with a clear message instead of a confusing shape error.
let checkpoint_format : String = "mtorch-checkpoint/1"

///|
/// Serializes every parameter of a module into one JSON document.
///
/// The payload is a flat list in `parameters()` order, so restoring means the
/// same module definition in the same order — which is exactly the guarantee a
/// compiled model needs. Parameters keep their own serialized form (dtype,
/// device, shape, data), so nothing about the tensor representation is
/// duplicated here.
pub fn save_parameters(model : &Module) -> String {
  let tensors : Array[@json.Json] = []
  for p in model.parameters() {
    tensors.push(@tensor.Tensor::to_json(p))
  }
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string(checkpoint_format))
  obj.set("tensors", @json.Json::array(tensors))
  @json.Json::object(obj).stringify()
}

///|
/// Copies a checkpoint back into an existing module, in place.
///
/// Loading is validating by construction: the tensor count has to match, every
/// shape has to match the parameter it lands in, and the format tag has to be
/// the one this module writes. Parameters are written in place, so optimizer
/// state that already points at them stays valid — that is what makes this
/// usable for resuming a run rather than only for inference.
///
/// The dtype in the payload does not have to equal the parameter's: a value is
/// converted into the parameter's dtype on the way in, the way `copy_` does in
/// PyTorch, so a checkpoint trained in `f32` can be deployed into an `f16`
/// module. That conversion goes through `DType::cast_value`, because that is what
/// keeps a tensor's `data` inside the set of numbers its `dtype` can represent.
/// Writing the payload's `Double` straight in would leave an `f16` parameter
/// holding an `f32` value; saving that back out and loading it again rounds it,
/// so the round trip would not be a fixed point.
///
/// Returns the number of tensors restored.
pub fn load_parameters(
  model : &Module,
  payload : String,
) -> Int32 raise @core.TorchError {
  let parsed = @json.parse(payload) catch {
    e => raise @core.IoError("invalid checkpoint json: \{e.to_string()}")
  }
  let obj = if parsed is Object(fields) {
    fields
  } else {
    raise @core.IoError("checkpoint must be a json object")
  }
  let tag = obj.get("format")
  let tag_text = if tag is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("checkpoint has no format tag")
  }
  if tag_text != checkpoint_format {
    raise @core.IoError(
      "checkpoint format \{tag_text} is not \{checkpoint_format}",
    )
  }
  let raw = obj.get("tensors")
  let items = if raw is Some(@json.Json::Array(xs)) {
    xs
  } else {
    raise @core.IoError("checkpoint has no tensor list")
  }
  let params = model.parameters()
  if items.length() != params.length() {
    raise @core.ShapeMismatch(
      "checkpoint holds \{items.length()} tensors, module has \{params.length()}",
    )
  }
  // Validate every tensor before writing any of them: the tensors are live
  // parameters, so a checkpoint whose third tensor is misshaped would otherwise
  // leave the module holding the first two from the new file and the rest from
  // the old one -- a state no caller asked for and none can detect afterwards.
  let loaded : Array[@tensor.Tensor] = []
  for i, item in items {
    let tensor = @tensor.deserialize(item.stringify())
    let target = params[i]
    if tensor.shape != target.shape {
      raise @core.ShapeMismatch(
        "checkpoint tensor \{i} is \{@core.shape_to_str(tensor.shape)}, parameter is \{@core.shape_to_str(target.shape)}",
      )
    }
    loaded.push(tensor)
  }
  let mut restored = 0
  for i, target in params {
    let tensor = loaded[i]
    for j in 0..<target.numel() {
      target.data[j] = target.dtype.cast_value(tensor.data[j])
    }
    target.mark_modified()
    restored = restored + 1
  }
  restored
}
