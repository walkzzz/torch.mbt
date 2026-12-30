///|
/// Element data type of a tensor.
///
/// `DType` is a **storage width, not a compute width**: `Tensor.data` is always
/// an `Array[Double]` and every kernel accumulates in F64; the dtype only
/// decides how a value is rounded by `cast_value` when it is written back (so
/// an `F32` tensor holds f32-rounded doubles, and `F64` keeps every bit).
/// Switching a tensor from `F64` to `F32` therefore changes memory layout
/// metadata and rounding, never the speed of a kernel; see `docs/limits.md`
/// ("dtype 只决定存贮与舍入") for the executable evidence.
#derive(Eq)
pub(all) enum DType {
  F32
  /// Full double precision: `cast_value` is the identity, so a value written
  /// into an `F64` tensor keeps every bit it arrived with.
  F64
  F16
  BF16
  I32
  I64
  BOOL
}

///|
pub fn DType::size_bytes(self : DType) -> Int32 {
  match self {
    DType::F32 => 4
    DType::F64 => 8
    DType::F16 => 2
    DType::BF16 => 2
    DType::I32 => 4
    DType::I64 => 8
    DType::BOOL => 1
  }
}

///|
pub fn DType::is_float(self : DType) -> Bool {
  match self {
    DType::F32 | DType::F64 | DType::F16 | DType::BF16 => true
    _ => false
  }
}

///|
pub fn DType::to_str(self : DType) -> String {
  match self {
    DType::F32 => "f32"
    DType::F64 => "f64"
    DType::F16 => "f16"
    DType::BF16 => "bf16"
    DType::I32 => "i32"
    DType::I64 => "i64"
    DType::BOOL => "bool"
  }
}

///|
/// Round a f64 value to the precision of the given dtype. This is the single
/// place where storage precision is enforced.
pub fn DType::cast_value(self : DType, value : Double) -> Double {
  match self {
    DType::F32 => Float::from_double(value).to_double()
    // The identity, deliberately: `F64` exists so a caller can opt out of the
    // f32 round trip that caps every other float dtype at ~6e-8 relative error.
    DType::F64 => value
    DType::F16 => round_to_bits(value, 10)
    DType::BF16 => round_to_bits(value, 7)
    DType::I32 => value.to_int().to_double()
    DType::I64 => value.to_int64().to_double()
    DType::BOOL => if value == 0.0 { 0.0 } else { 1.0 }
  }
}

///|
/// Rounds a value to the mantissa width of a binary format.
///
/// `NaN` and the infinities pass through untouched: they have no mantissa to
/// round, and computing a step for them would go through `log2` of an infinity,
/// which is an infinity again — `round(inf / inf) * inf` is `NaN`, so a low
/// precision tensor would turn an overflow into "not a number" while the same
/// value in `F32` kept it. The exponent range is deliberately *not* clamped here
/// (see `docs/limits.md`): this function only answers "how many mantissa bits".
fn round_to_bits(value : Double, mantissa_bits : Int32) -> Double {
  if value == 0.0 || value != value {
    return value
  }
  let magnitude = value.abs()
  if magnitude / 2.0 == magnitude {
    return value
  }
  let sign = if value < 0.0 { -1.0 } else { 1.0 }
  let e = @math.floor(@math.log2(magnitude))
  let step = @math.pow(2.0, e - mantissa_bits.to_double())
  let q = @math.round(magnitude / step) * step
  sign * q
}
