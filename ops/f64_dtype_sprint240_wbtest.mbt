///|
/// The reason `F64` exists: a value a caller passed as a `Double` must survive a
/// kernel **unchanged** instead of being rounded once on the way in and once on
/// the way out. The probe is `0.1`, the canonical value that has no f32
/// representation: `0.1` in binary64 is `0.1000000000000000055511151231257827`,
/// while the nearest f32 is `0.10000000149011612` -- a `1.49e-9` gap that is
/// exactly the kind of ceiling the gap list measured at `6e-8`.
///
/// A `[1,1] @ [1,1]` product with `b = 1.0` changes nothing, so both arms answer
/// "the input", and the only question is whether it came back bit for bit.
///
/// The `f32` arm is not decoration: without it a change that made `cast_value`
/// an identity for every dtype would leave the first assertion green.
test "f64 matmul returns a double bit for bit while f32 does not" {
  let exact = 0.1
  let a64 = @tensor.Tensor::from_data([exact], [1, 1], dtype=@core.DType::F64)
  let b64 = @tensor.Tensor::from_data([1.0], [1, 1], dtype=@core.DType::F64)
  let c64 = matmul(a64, b64)
  assert_true(
    c64.dtype == @core.DType::F64,
    msg="matmul downgraded f64 to \{c64.dtype.to_str()}",
  )
  assert_true(
    c64.data[0] == exact,
    msg="f64 matmul = \{c64.data[0]}, expected \{exact} bit for bit",
  )
  let a32 = @tensor.Tensor::from_data([exact], [1, 1])
  let b32 = @tensor.Tensor::from_data([1.0], [1, 1])
  let c32 = matmul(a32, b32)
  assert_true(
    c32.data[0] != exact,
    msg="the f32 control came back as \{c32.data[0]} == \{exact}, so it no longer shows the ceiling",
  )
}
