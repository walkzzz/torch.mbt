///|
/// Human readable summary, e.g. `Tensor<f32>[2, 3] cpu requires_grad`.
pub fn Tensor::describe(self : Tensor) -> String {
  let grad = if self.requires_grad { " requires_grad" } else { "" }
  "Tensor<\{self.dtype.to_str()}>\{@core.shape_to_str(self.shape)} \{self.device.to_str()}\{grad}"
}

///|
/// Preview of the flattened data, truncated to 16 values.
pub fn Tensor::to_string(self : Tensor) -> String {
  let buf = StringBuilder()
  buf.write_string(self.describe())
  buf.write_string(" data=[")
  let limit = if self.data.length() < 16 { self.data.length() } else { 16 }
  for i in 0..<limit {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(format_number(self.data[i]))
  }
  if self.data.length() > limit {
    buf.write_string(", ...")
  }
  buf.write_string("]")
  buf.to_string()
}

///|
fn format_number(x : Double) -> String {
  if x == x.to_int().to_double() && x.abs() < 1.0e15 {
    return x.to_int().to_string()
  }
  // Four significant decimals are enough for debugging output.
  let scaled = (x * 10000.0).round() / 10000.0
  scaled.to_string()
}

///|
pub fn Tensor::to_json(self : Tensor) -> @json.Json {
  let obj : Map[String, @json.Json] = Map([])
  obj.set("dtype", @json.Json::string(self.dtype.to_str()))
  obj.set("device", @json.Json::string(self.device.to_str()))
  let shape_arr : Array[@json.Json] = []
  for d in self.shape {
    shape_arr.push(@json.Json::number(d.to_double()))
  }
  obj.set("shape", @json.Json::array(shape_arr))
  let data_arr : Array[@json.Json] = []
  for v in self.data {
    data_arr.push(@json.Json::number(v))
  }
  obj.set("data", @json.Json::array(data_arr))
  obj.set("checksum", @json.Json::number(self.sum_all()))
  @json.Json::object(obj)
}

///|
pub fn Tensor::serialize(self : Tensor) -> String {
  self.to_json().stringify()
}

///|
fn dtype_from_str(s : String) -> @core.DType raise @core.TorchError {
  match s {
    "f32" => @core.F32
    "f16" => @core.F16
    "bf16" => @core.BF16
    "i32" => @core.I32
    "i64" => @core.I64
    "bool" => @core.BOOL
    _ => raise @core.InvalidArgument("unknown dtype '\{s}'")
  }
}

///|
fn device_from_str(s : String) -> @core.Device raise @core.TorchError {
  match s {
    "cpu" => @core.CPU
    "wasm" => @core.WASM
    _ => raise @core.InvalidArgument("unknown device '\{s}'")
  }
}

///|
fn require_field(
  obj : Map[String, @json.Json],
  key : String,
) -> @json.Json raise @core.TorchError {
  match obj.get(key) {
    Some(v) => v
    None => raise @core.IoError("missing field '\{key}' in serialized tensor")
  }
}

///|
/// Inverse of `serialize`. Verifies the checksum recorded at save time.
pub fn deserialize(input : String) -> Tensor raise @core.TorchError {
  let parsed = @json.parse(input) catch {
    e => raise @core.IoError("invalid tensor json: \{e.to_string()}")
  }
  let obj = if parsed is Object(m) {
    m
  } else {
    raise @core.IoError("serialized tensor must be a json object")
  }
  let dtype_json = require_field(obj, "dtype")
  let dtype_str = if dtype_json is String(s) {
    s
  } else {
    raise @core.IoError("dtype must be a string")
  }
  let device_json = require_field(obj, "device")
  let device_str = if device_json is String(s) {
    s
  } else {
    raise @core.IoError("device must be a string")
  }
  let shape_field = require_field(obj, "shape")
  let shape_json = if shape_field is Array(a) {
    a
  } else {
    raise @core.IoError("shape must be an array")
  }
  let shape : Array[Int32] = []
  for v in shape_json {
    if v is Number(n, ..) {
      shape.push(n.to_int())
    } else {
      raise @core.IoError("shape entries must be numbers")
    }
  }
  let data_field = require_field(obj, "data")
  let data_json = if data_field is Array(a) {
    a
  } else {
    raise @core.IoError("data must be an array")
  }
  let data : Array[Double] = []
  for v in data_json {
    if v is Number(n, ..) {
      data.push(n)
    } else {
      raise @core.IoError("data entries must be numbers")
    }
  }
  let tensor = Tensor::from_data(
    data,
    shape,
    dtype=dtype_from_str(dtype_str),
    device=device_from_str(device_str),
  )
  let checksum_field = require_field(obj, "checksum")
  let checksum = if checksum_field is Number(c, ..) {
    c
  } else {
    tensor.sum_all()
  }
  let diff = (checksum - tensor.sum_all()).abs()
  if diff > 1.0e-3 * (1.0 + checksum.abs()) {
    raise @core.IoError("checksum mismatch on load: tensor is corrupted")
  }
  tensor
}

///|
pub fn Tensor::save_tensor(self : Tensor) -> String {
  self.serialize()
}

///|
pub fn load_tensor(input : String) -> Tensor raise @core.TorchError {
  deserialize(input)
}
