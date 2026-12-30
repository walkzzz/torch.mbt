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

///|
/// Magic bytes of the module-state binary. Eight ASCII bytes, so `find` on a
/// payload, a hex dump and the length arithmetic all agree where the header ends.
let state_bin_magic : String = "MTORCHST"

///|
/// The magic as bytes: `Bytes::to_unchecked_string` is unsafe on a slice of a
/// file, so the envelope is compared byte for byte.
let state_bin_magic_bytes : Bytes = @utf8.encode(state_bin_magic)

///|
/// Binary module-state version.
let state_bin_version : Int32 = 1

///|
/// Serializes a module into one binary payload: the named half of G06 plus G13.
///
/// Every parameter is written by `Tensor::to_bytes`, prefixed by its path from
/// `state_dict`. That makes the file self-describing rather than positional — the
/// reader matches by name, so a layer inserted somewhere else in the stack does
/// not shuffle the payload into the wrong slots, which is exactly what the JSON
/// checkpoint cannot survive.
///
/// Layout (integers little-endian): `magic` (8) · `version` (i32) ·
/// `entry count` (i32) · per entry: `name length` (i32) · `name` (utf-8) ·
/// `payload length` (i32) · `Tensor::to_bytes` payload.
///
/// The payload is the deliverable, not a file: this repository has no file IO, so
/// writing these bytes to a path is the caller's step. `load_state` is its
/// inverse and takes the same `Bytes`.
pub fn save_state(model : &Module) -> Bytes raise @core.TorchError {
  let entries = state_dict(model)
  let buf = Buffer::Buffer()
  buf.write_string_utf8(state_bin_magic)
  buf.write_int_le(state_bin_version)
  buf.write_int_le(entries.length())
  for _, entry in entries {
    let payload = @tensor.Tensor::to_bytes(entry.1)
    buf.write_int_le(entry.0.length())
    buf.write_string_utf8(entry.0)
    buf.write_int_le(payload.length())
    buf.write_bytesview(payload.clamped_view())
  }
  buf.to_bytes()
}

///|
/// Restores a payload written by `save_state` into a live module.
///
/// Parsing is length-checked at every field against the bytes that actually
/// arrived, so a truncated payload, a trailing byte and a header from another
/// version each fail with an `IoError` naming the field — never a shape error
/// from somewhere further in. Only once the whole payload parses does the
/// module get touched, and that step goes through `load_state_dict`, which
/// validates names and shapes before writing anything.
///
/// Returns the number of parameters restored.
pub fn load_state(
  model : &Module,
  data : Bytes,
) -> Int32 raise @core.TorchError {
  let view = data.clamped_view()
  let total = view.length()
  if total < 8 {
    raise @core.IoError(
      "not a module state: \{total} bytes is shorter than the 8-byte magic",
    )
  }
  if !view.clamped_view(start=0, end=8).equal_to_bytes(state_bin_magic_bytes) {
    raise @core.IoError(
      "not a module state: expected magic '\{state_bin_magic}'",
    )
  }
  let mut at : Int32 = 8
  if total < at + 8 {
    raise @core.IoError(
      "module state is truncated before the version and entry count",
    )
  }
  let version = @tensor.binary_read_int(view, at)
  at = at + 4
  if version != state_bin_version {
    raise @core.IoError(
      "module state version \{version} is not \{state_bin_version}",
    )
  }
  let count = @tensor.binary_read_int(view, at)
  at = at + 4
  if count < 0 {
    raise @core.IoError("module state has negative entry count \{count}")
  }
  let entries : Array[(String, @tensor.Tensor)] = []
  for _ in 0..<count {
    if total < at + 4 {
      raise @core.IoError("module state is truncated before an entry name")
    }
    let name_len = @tensor.binary_read_int(view, at)
    at = at + 4
    if name_len < 0 {
      raise @core.IoError("module state has negative name length \{name_len}")
    }
    if total < at + name_len {
      raise @core.IoError(
        "module state is truncated: an entry name needs \{name_len} bytes",
      )
    }
    let name = @utf8.decode(view.clamped_view(start=at, end=at + name_len)) catch {
      _ => raise @core.IoError("module state entry name is not valid utf-8")
    }
    at = at + name_len
    if total < at + 4 {
      raise @core.IoError("module state is truncated before an entry payload")
    }
    let payload_len = @tensor.binary_read_int(view, at)
    at = at + 4
    if payload_len < 0 {
      raise @core.IoError(
        "module state has negative payload length \{payload_len}",
      )
    }
    if total < at + payload_len {
      raise @core.IoError(
        "module state is truncated: entry '\{name}' needs \{payload_len} bytes",
      )
    }
    let payload = view.clamped_view(start=at, end=at + payload_len).to_owned()
    at = at + payload_len
    entries.push((name, @tensor.Tensor::from_bytes(payload)))
  }
  if at != total {
    raise @core.IoError(
      "module state has \{total - at} unused bytes after \{count} entries",
    )
  }
  load_state_dict(model, entries)
}
