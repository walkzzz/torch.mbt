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
  obj.set("fingerprint", @json.Json::number(fingerprint_of(self.data)))
  @json.Json::object(obj)
}

///|
pub fn Tensor::serialize(self : Tensor) -> String {
  self.to_json().stringify()
}

///|
fn dtype_from_str(s : String) -> @core.DType raise @core.TorchError {
  match s {
    "f64" => @core.F64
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
/// Device ordinal after the colon, or `None` when the tail is not a plain
/// non-negative decimal that fits `Int32`.
///
/// `Device::to_str` writes the ordinal as `to_string()` of an `Int32`, so the
/// inverse has to accept exactly what that produces -- digits, no sign, no
/// padding, no whitespace. Accepting more than the writer emits would let a
/// hand-edited `"cuda: 0"` or `"cuda:+0"` load as something the library would
/// never have written.
fn ordinal_after_colon(rest : String) -> Int32? {
  if rest.length() == 0 || rest.length() > 10 {
    return None
  }
  let mut acc = 0
  for c in rest {
    if c < '0' || c > '9' {
      return None
    }
    let digit = c.to_int() - 48
    // `2147483647` is the largest ordinal. The bound is checked *before* the
    // multiply: `4294967296` wraps to exactly `0`, so a post-hoc `acc < 0` test
    // would accept it as device 0 -- a file naming one device loading as another.
    if acc > 214748364 || (acc == 214748364 && digit > 7) {
      return None
    }
    acc = acc * 10 + digit
  }
  Some(acc)
}

///|
fn device_from_str(s : String) -> @core.Device raise @core.TorchError {
  match s {
    "cpu" => @core.CPU
    "wasm" => @core.WASM
    _ =>
      // `serialize` writes whatever `Device::to_str` says, and that includes the
      // ordinals `cuda:<i>` / `npu:<i>`. Before this the writer and the reader
      // disagreed: a tensor that had been `.to(CUDA(0))` saved fine and refused
      // to load, so the same file was valid or corrupt depending on which side
      // read it. Both directions now go through the same string.
      if s.has_prefix("cuda:") {
        match ordinal_after_colon(s[5:].to_owned()) {
          Some(i) => @core.CUDA(i)
          None => raise @core.InvalidArgument("unknown device '\{s}'")
        }
      } else if s.has_prefix("npu:") {
        match ordinal_after_colon(s[4:].to_owned()) {
          Some(i) => @core.NPU(i)
          None => raise @core.InvalidArgument("unknown device '\{s}'")
        }
      } else {
        raise @core.InvalidArgument("unknown device '\{s}'")
      }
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
/// The `NaN` this build produces, kept in a function so no compiler is tempted to
/// fold it into a literal at the call site.
fn not_a_number() -> Double {
  let zero : Double = 0.0
  zero / zero
}

///|
fn positive_infinity() -> Double {
  let one : Double = 1.0
  let zero : Double = 0.0
  one / zero
}

///|
fn negative_infinity() -> Double {
  let one : Double = 1.0
  let zero : Double = 0.0
  -one / zero
}

///|
/// Reads a JSON node that stands for a double.
///
/// JSON numbers cannot carry `NaN` or the infinities, so `stringify` writes them
/// as the strings `"NaN"`, `"Infinity"` and `"-Infinity"`. A reader that only
/// accepts `Number` therefore cannot read back what this writer wrote, which is
/// what made a diverged tensor — the one case where saving matters most —
/// unserializable. Those three spellings are the only strings accepted; anything
/// else returns `None` so the caller can keep its own message.
pub fn json_double(value : @json.Json) -> Double? {
  match value {
    Number(n, ..) => Some(n)
    String("NaN") => Some(not_a_number())
    String("Infinity") => Some(positive_infinity())
    String("-Infinity") => Some(negative_infinity())
    _ => None
  }
}

///|
/// A position-weighted sum of the data, written next to the plain `checksum`.
///
/// The `checksum` is a sum, so it is blind to anything that keeps the total:
/// reordering `[1, 2]` into `[2, 1]` leaves it at `3`, and so does replacing the
/// pair with `[0, 3]`. Both loaded, and both produced a tensor the document does
/// not describe — measured 2026-12-26 alongside the `shape` (0.1.334) and `dtype`
/// (0.1.335) holes, which the same sum was equally blind to.
///
/// Weighing each value by its position separates the two: `[1, 2]` gives `5`,
/// `[2, 1]` gives `4`, `[0, 3]` gives `6`. It is written as an extra field rather
/// than replacing `checksum`, so a document from an earlier release still loads
/// (the field is checked only when it is there).
fn fingerprint_of(data : Array[Double]) -> Double {
  let mut acc = 0.0
  for i, v in data {
    acc = acc + v * (i + 1).to_double()
  }
  acc
}

///|
/// Compares a recorded checksum with the sum the loaded data produces.
///
/// A finite checksum is compared with the usual relative tolerance. A non-finite
/// one has no tolerance to apply: the sum of a tensor that holds `NaN` is `NaN`,
/// and the sum of a tensor that holds only one sign of infinity is that infinity.
/// The match is therefore exact, with `NaN` matching `NaN` because both sides say
/// the same thing — this tensor has no finite sum. Treating `NaN` as a miss would
/// refuse every diverged tensor; treating it as an unconditional hit would accept
/// any document that claims one.
fn checksum_matches(stored : Double, computed : Double) -> Bool {
  if stored != stored {
    computed != computed
  } else if stored.abs() == positive_infinity() {
    stored == computed
  } else {
    (stored - computed).abs() <= 1.0e-3 * (1.0 + stored.abs())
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
  let dtype = dtype_from_str(dtype_str)
  let shape_field = require_field(obj, "shape")
  let shape_json = if shape_field is Array(a) {
    a
  } else {
    raise @core.IoError("shape must be an array")
  }
  let shape : Array[Int32] = []
  for v in shape_json {
    if v is Number(n, ..) {
      // A shape entry has to be a count, and `to_int` truncates: `[2.5]` would
      // arrive as `[2]` and then match a two-element `data` exactly, so the
      // document would load as a tensor whose shape is not the one it states —
      // and `checksum` is taken over `data` alone, so it cannot catch this.
      // Only integrality is judged here; the sign and the product stay with
      // `numel`, which reports them with the sentences they already have.
      if n != n.floor() {
        raise @core.IoError("shape entries must be integers, got \{n}")
      }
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
    if json_double(v) is Some(n) {
      // The document says what its dtype is, so a value that dtype cannot hold
      // without loss is a document contradicting itself, and `checksum` cannot
      // see it: the checksum is a sum, and truncation often leaves it unchanged.
      // `[1.5, -1.5]` in an `i32` tensor sums to 0 before and after, `2.5` sums
      // to 2 and the writer of a tampered file writes 2. Measured 2026-12-26:
      // all four of `i32 [2.5]`, `i64 [7.25]`, `bool [2]` and `i32 [1.5, -1.5]`
      // loaded, each as a tensor its own document disagrees with.
      //
      // `cast_value` is the judge because it is the one place storage precision
      // is enforced, so `cast_value(n) == n` is exactly "this dtype stores n".
      // Float dtypes are not judged: a document written by `serialize` already
      // holds values rounded to its dtype, and a hand-written `f32` file with
      // `0.1` has always been accepted and rounded.
      if !dtype.is_float() && dtype.cast_value(n) != n {
        raise @core.IoError(
          "data entry \{n} is not representable as \{dtype.to_str()}",
        )
      }
      data.push(n)
    } else {
      raise @core.IoError("data entries must be numbers")
    }
  }
  let tensor = Tensor::from_data(
    data,
    shape,
    dtype~,
    device=device_from_str(device_str),
  )
  let computed = tensor.sum_all()
  let checksum = match json_double(require_field(obj, "checksum")) {
    Some(c) => c
    // A checksum field that is not a number at all falls back to the data in
    // front of it: a document written before the sentinels existed still loads.
    None => computed
  }
  if !checksum_matches(checksum, computed) {
    raise @core.IoError("checksum mismatch on load: tensor is corrupted")
  }
  // The fingerprint is optional so that documents written before it existed keep
  // loading; when it is present it must match, which is what makes a reordering
  // visible — the `checksum` above cannot see one.
  //
  // S184: 字段存在却**不是数字**时原来是 `None => ()`（当成没有），那等于给出一条
  // 一句话的绕过路径：把 `"fingerprint":5` 写成 `"fingerprint":"x"`，重排 `data` 就能
  // 装载成功。本字段是 S180 新增的，没有兼容包袱，所以这里从宽改严——存在就必须是数字。
  // 缺字段仍然放行（旧文档）；「删掉字段」这条绕不过去，只能靠文档明明说清楚，见
  // `docs/errors.md` 里本条的「已知边界」。
  match obj.get("fingerprint") {
    Some(stored) =>
      match json_double(stored) {
        Some(f) =>
          if !checksum_matches(f, fingerprint_of(tensor.data)) {
            raise @core.IoError(
              "fingerprint mismatch on load: data is reordered or corrupted",
            )
          }
        None =>
          raise @core.IoError(
            "fingerprint is present but not a number: a document that carries one must state it numerically",
          )
      }
    None => ()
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
