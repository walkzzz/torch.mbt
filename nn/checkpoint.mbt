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
  let mut restored = 0
  for i, item in items {
    let loaded = @tensor.deserialize(item.stringify())
    let target = params[i]
    if loaded.shape != target.shape {
      raise @core.ShapeMismatch(
        "checkpoint tensor \{i} is \{@core.shape_to_str(loaded.shape)}, parameter is \{@core.shape_to_str(target.shape)}",
      )
    }
    for j in 0..<target.numel() {
      target.data[j] = loaded.data[j]
    }
    restored = restored + 1
  }
  restored
}
