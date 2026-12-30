///|
/// `Tensor::to_bytes` / `Tensor::from_bytes` claim two things worth checking
/// separately: every field the writer reads back is the one it wrote, and every
/// payload a caller could actually produce but hand-edited is refused with a
/// message that names the field. A round trip that only checked shapes would pass
/// while dropping a device or a dtype, so the byte-for-byte re-encode is the
/// assertion that keeps the format single-spelled.
fn bin_io_message(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.IoError(m) => m
    _ => "wrong error type"
  }
}

///|
/// Rewrites one byte of a payload, so a test can hand the reader a header that a
/// writer would never emit.
fn bin_patch(bytes : Bytes, at : Int32, value : Byte) -> Bytes {
  Bytes::makei(bytes.length(), i => if i == at { value } else { bytes.at(i) })
}

///|
test "a binary tensor keeps shape, dtype, device, name and every bit of data" {
  let t = Tensor::from_data(
    [1.5, -2.25, 0.0, 1.0e-300],
    [2, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  ignore(t.set_name("encoder.weight"))
  let bytes = t.to_bytes()
  let back = Tensor::from_bytes(bytes)
  assert_eq(back.shape, [2, 2])
  assert_eq(back.data, t.data)
  assert_eq(back.dtype.to_str(), "f64")
  assert_eq(back.device.to_str(), "cpu")
  assert_true(back.requires_grad)
  assert_eq(back.name, "encoder.weight")
  // One spelling per tensor: re-encoding reproduces the payload byte for byte.
  assert_true(back.to_bytes().equal(bytes))
}

///|
test "NaN payloads and negative zero come back as the same bits" {
  let nan = 0.0 / 0.0
  let negative_zero = 0.0 * -1.0
  let t = Tensor::from_data(
    [nan, negative_zero, 1.0, -2.0],
    [4],
    dtype=@core.F64,
  )
  let bytes = t.to_bytes()
  let back = Tensor::from_bytes(bytes)
  assert_true(back.data[0].is_nan())
  // `-0.0 == 0.0` is true, so a value comparison cannot see the sign; the bytes
  // can, and they are the thing that was written.
  assert_true(back.to_bytes().equal(bytes))
}

///|
test "a rank 0 tensor is one value with an empty shape" {
  let t = Tensor::from_data([3.5], [], dtype=@core.F64)
  let back = Tensor::from_bytes(t.to_bytes())
  assert_eq(back.rank(), 0)
  assert_eq(back.shape, [])
  assert_eq(back.data, [3.5])
}

///|
test "dtype and device are named on the wire, not inferred from the width" {
  let i32 = Tensor::from_data([1.0, 2.0], [2], dtype=@core.I32)
  assert_eq(Tensor::from_bytes(i32.to_bytes()).dtype.to_str(), "i32")
  let bool = Tensor::from_data([1.0, 0.0], [2], dtype=@core.BOOL)
  assert_eq(Tensor::from_bytes(bool.to_bytes()).dtype.to_str(), "bool")
  let f16 = Tensor::from_data([0.5], [1], dtype=@core.F16, device=@core.CUDA(3))
  let back = Tensor::from_bytes(f16.to_bytes())
  assert_eq(back.dtype.to_str(), "f16")
  assert_eq(back.device.to_str(), "cuda:3")
}

///|
test "a payload that is not a binary tensor names the field that disagreed" {
  let t = Tensor::from_data([1.0], [1])
  let full = t.to_bytes()
  assert_eq(
    bin_io_message(() => {
      ignore(Tensor::from_bytes(Bytes::makei(7, i => full.at(i))))
    }),
    "not a binary tensor: 7 bytes is shorter than the 8-byte magic",
  )
  let bad_magic = bin_patch(full, 0, 88)
  assert_eq(
    bin_io_message(() => ignore(Tensor::from_bytes(bad_magic))),
    "not a binary tensor: expected magic 'MTORCHTB'",
  )
  // Offset 8 is the version, so a header from a newer writer is refused by
  // version rather than by whatever length it implies.
  let newer = bin_patch(full, 8, 2)
  assert_eq(
    bin_io_message(() => ignore(Tensor::from_bytes(newer))),
    "binary tensor version 2 is not 1",
  )
  // Rank sits at offset 24, after magic (8) + version + dtype + device tag and
  // ordinal. All four bytes of -1, so the reader sees a negative rank.
  let mut negative_rank = full
  for i in 24..<28 {
    negative_rank = bin_patch(negative_rank, i, 255)
  }
  assert_eq(
    bin_io_message(() => ignore(Tensor::from_bytes(negative_rank))),
    "binary tensor has negative rank -1",
  )
}

///|
test "a truncated or padded payload is refused by length, not by luck" {
  let t = Tensor::from_data([1.0], [1])
  let full = t.to_bytes()
  let short = full.clamped_view(start=0, end=full.length() - 1).to_owned()
  assert_eq(
    bin_io_message(() => ignore(Tensor::from_bytes(short))),
    "binary tensor holds 7 data bytes, a [1] f32 tensor needs 8",
  )
  let padded = Bytes::add(full, Bytes::make(1, 0))
  assert_eq(
    bin_io_message(() => ignore(Tensor::from_bytes(padded))),
    "binary tensor holds 9 data bytes, a [1] f32 tensor needs 8",
  )
  // Header cut inside the shape: the reader has to say *that*, not fall through
  // to the data-length message.
  let headless = full.clamped_view(start=0, end=28).to_owned()
  assert_eq(
    bin_io_message(() => ignore(Tensor::from_bytes(headless))),
    "binary tensor is truncated: rank 1 needs 4 shape bytes",
  )
}
