///|
/// Magic bytes every binary tensor starts with. Eight ASCII bytes so a file
/// sniff, a hex dump and a length check all agree on where the header ends.
let bin_tensor_magic : String = "MTORCHTB"

///|
/// The same magic as bytes, so a payload can be checked without decoding it:
/// `Bytes::to_unchecked_string` is only safe on bytes that came from a string,
/// and a slice of a file is not one of those.
let bin_tensor_magic_bytes : Bytes = @utf8.encode(bin_tensor_magic)

///|
/// Binary tensor layout version. Bumped only when the field order changes, so a
/// reader can tell "written by an older writer" from "corrupt".
let bin_tensor_version : Int32 = 1

///|
/// Little-endian `Int32` read at `at`, assembled one byte at a time.
///
/// `Buffer` writes integers but has no matching reader, and the only numeric
/// door back out of `Bytes` in the standard library is
/// `UInt64::reinterpret_as_double`, so the integer side is assembled here once
/// and shared by the tensor reader and the state reader.
pub fn binary_read_int(view : BytesView, at : Int32) -> Int32 {
  let mut acc : UInt32 = 0U
  for i in 0..<4 {
    acc = acc | (view.at(at + i).to_uint() << (8 * i))
  }
  acc.reinterpret_as_int()
}

///|
/// Little-endian `Double` read at `at`: the same eight bytes `write_double_le`
/// produces, folded back into a `UInt64` and reinterpreted, so a NaN keeps its
/// payload and `-0.0` keeps its sign.
pub fn binary_read_double(view : BytesView, at : Int32) -> Double {
  let mut acc : UInt64 = 0UL
  for i in 0..<8 {
    acc = acc | (view.at(at + i).to_uint64() << (8 * i))
  }
  acc.reinterpret_as_double()
}

///|
/// Dtype tag on the wire. Numbers rather than names: the payload is binary, and
/// a tag is what keeps `F32` and `I32` (which share a width) from being confused
/// by a reader that only counted bytes.
fn bin_dtype_tag(dtype : @core.DType) -> Int32 {
  match dtype {
    F64 => 1
    F32 => 2
    F16 => 3
    BF16 => 4
    I32 => 5
    I64 => 6
    BOOL => 7
  }
}

///|
fn bin_dtype_of(tag : Int32) -> @core.DType raise @core.TorchError {
  match tag {
    1 => @core.F64
    2 => @core.F32
    3 => @core.F16
    4 => @core.BF16
    5 => @core.I32
    6 => @core.I64
    7 => @core.BOOL
    _ => raise @core.IoError("unknown dtype tag \{tag} in a binary tensor")
  }
}

///|
/// Device tag plus its ordinal. The ordinal is written for every device so the
/// header length does not depend on the value, which keeps the reader a straight
/// line.
fn bin_device_of(
  tag : Int32,
  ordinal : Int32,
) -> @core.Device raise @core.TorchError {
  match tag {
    0 => @core.CPU
    1 => @core.WASM
    2 => @core.CUDA(ordinal)
    3 => @core.NPU(ordinal)
    _ => raise @core.IoError("unknown device tag \{tag} in a binary tensor")
  }
}

///|
/// Encodes a tensor into one self-describing `Bytes` payload.
///
/// Layout (all integers little-endian):
///
/// `magic` (8 bytes) · `version` (i32) · `dtype tag` (i32) ·
/// `device tag` (i32) · `device ordinal` (i32) · `rank` (i32) ·
/// `shape` (rank × i32) · `requires_grad` (i32, 0 or 1) ·
/// `name length` (i32) · `name` (utf-8) · `data` (numel × f64)
///
/// Every value is written as an `f64` no matter what `dtype` says: `data` is an
/// `Array[Double]` in this build and `dtype` is a storage-width guarantee that
/// `cast_value` enforces, so widening on the wire and re-casting on the way in is
/// lossless, while writing `dtype`-width bytes would have to round f64 → f16 on
/// the way out and could not be read back as the same tensor.
///
/// This is the payload half of G06: the bytes are the deliverable, and putting
/// them on a disk is the caller's job — this repository has no file IO.
pub fn Tensor::to_bytes(self : Tensor) -> Bytes {
  let buf = Buffer::Buffer()
  buf.write_string_utf8(bin_tensor_magic)
  buf.write_int_le(bin_tensor_version)
  buf.write_int_le(bin_dtype_tag(self.dtype))
  match self.device {
    CPU => {
      buf.write_int_le(0)
      buf.write_int_le(0)
    }
    WASM => {
      buf.write_int_le(1)
      buf.write_int_le(0)
    }
    CUDA(i) => {
      buf.write_int_le(2)
      buf.write_int_le(i)
    }
    NPU(i) => {
      buf.write_int_le(3)
      buf.write_int_le(i)
    }
  }
  buf.write_int_le(self.rank())
  for d in self.shape {
    buf.write_int_le(d)
  }
  buf.write_int_le(if self.requires_grad { 1 } else { 0 })
  buf.write_int_le(self.name.length())
  buf.write_string_utf8(self.name)
  for v in self.data {
    buf.write_double_le(v)
  }
  buf.to_bytes()
}

///|
/// Decodes a payload written by `Tensor::to_bytes`.
///
/// Every length is checked against the bytes that actually arrived, so a
/// truncated payload, an extra trailing byte and a header from a different
/// version all fail with `IoError` and a message that says which field disagreed.
/// Checks run before the `Array[Double]` is allocated: a corrupt header cannot
/// ask for a multi-gigabyte allocation.
pub fn Tensor::from_bytes(data : Bytes) -> Tensor raise @core.TorchError {
  let view = data.clamped_view()
  let total = view.length()
  if total < 8 {
    raise @core.IoError(
      "not a binary tensor: \{total} bytes is shorter than the 8-byte magic",
    )
  }
  if !view.clamped_view(start=0, end=8).equal_to_bytes(bin_tensor_magic_bytes) {
    raise @core.IoError(
      "not a binary tensor: expected magic '\{bin_tensor_magic}'",
    )
  }
  let mut at : Int32 = 8
  let version = binary_read_int(view, at)
  at = at + 4
  if version != bin_tensor_version {
    raise @core.IoError(
      "binary tensor version \{version} is not \{bin_tensor_version}",
    )
  }
  if total < at + 4 {
    raise @core.IoError("binary tensor is truncated before the dtype tag")
  }
  let dtype = bin_dtype_of(binary_read_int(view, at))
  at = at + 4
  if total < at + 8 {
    raise @core.IoError("binary tensor is truncated before the device tag")
  }
  let device = bin_device_of(
    binary_read_int(view, at),
    binary_read_int(view, at + 4),
  )
  at = at + 8
  if total < at + 4 {
    raise @core.IoError("binary tensor is truncated before the rank")
  }
  let rank = binary_read_int(view, at)
  at = at + 4
  if rank < 0 {
    raise @core.IoError("binary tensor has negative rank \{rank}")
  }
  if total < at + rank * 4 {
    raise @core.IoError(
      "binary tensor is truncated: rank \{rank} needs \{rank * 4} shape bytes",
    )
  }
  let shape : Array[Int32] = []
  for _ in 0..<rank {
    let d = binary_read_int(view, at)
    at = at + 4
    if d < 0 {
      raise @core.IoError("binary tensor has negative dimension \{d}")
    }
    shape.push(d)
  }
  if total < at + 4 {
    raise @core.IoError(
      "binary tensor is truncated before the requires_grad flag",
    )
  }
  let requires_grad = binary_read_int(view, at) != 0
  at = at + 4
  if total < at + 4 {
    raise @core.IoError("binary tensor is truncated before the name length")
  }
  let name_len = binary_read_int(view, at)
  at = at + 4
  if name_len < 0 {
    raise @core.IoError("binary tensor has negative name length \{name_len}")
  }
  if total < at + name_len {
    raise @core.IoError(
      "binary tensor is truncated: name needs \{name_len} bytes",
    )
  }
  let name = @utf8.decode(view.clamped_view(start=at, end=at + name_len)) catch {
    _ => raise @core.IoError("binary tensor name is not valid utf-8")
  }
  at = at + name_len
  let mut numel : Int64 = 1L
  for d in shape {
    numel = numel * d.to_int64()
  }
  // `Bytes::length` is an `Int32`, so a payload that claims more than that many
  // values cannot exist: reject it before it is turned into an allocation size.
  if numel > 268435456L {
    raise @core.IoError(
      "binary tensor claims \{numel} values, more than one payload can hold",
    )
  }
  let remaining = total - at
  if remaining < 0 {
    raise @core.IoError("binary tensor is truncated before its data")
  }
  if remaining.to_int64() != numel * 8L {
    raise @core.IoError(
      "binary tensor holds \{remaining} data bytes, a \{@core.shape_to_str(shape)} \{dtype.to_str()} tensor needs \{numel * 8L}",
    )
  }
  let values : Array[Double] = []
  for i in 0..<numel.to_int() {
    values.push(binary_read_double(view, at + i * 8))
  }
  let t = Tensor::from_data(values, shape, dtype~, device~, requires_grad~)
  t.set_name(name)
}
