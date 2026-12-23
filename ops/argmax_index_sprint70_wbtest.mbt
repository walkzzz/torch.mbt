///|
/// An index is an integer, so it must not be stored in whatever dtype the input
/// happened to have. Two dtypes turn the index into a lie:
///
/// - `bool` folds any nonzero value to 1, so `argmax([0, 0, 1])` answered 1 --
///   a position that does not even hold the maximum.
/// - `f16` holds consecutive integers exactly only up to 2048; past that the
///   index is rounded. A 4100-element tensor whose maximum sits at 4099 came back
///   as 4100, which is one past the end.
///
/// `topk` already returns its indices as `i32`; `argmax` was the outlier.
test "argmax reports the index as an integer, not in the input dtype" {
  let bools = @tensor.Tensor::from_data([0.0, 0.0, 1.0], [3], dtype=@core.BOOL)
  let from_bool = argmax(bools)
  assert_true(from_bool.dtype == @core.I32)
  assert_eq(from_bool.data[0], 2.0)
  // Same question in f16: 4099 is not representable, so the index came back as
  // 4100 -- outside `[0, 4100)`.
  let vals = Array::make(4100, 0.0)
  vals[4099] = 1.0
  let wide = @tensor.Tensor::from_data(vals, [4100], dtype=@core.F16)
  let from_f16 = argmax(wide)
  assert_true(from_f16.dtype == @core.I32)
  assert_eq(from_f16.data[0], 4099.0)
  // The integer dtypes keep working, and so does f32.
  let ints = @tensor.Tensor::from_data([1.0, 9.0, 3.0], [3], dtype=@core.I32)
  assert_eq(argmax(ints).data[0], 1.0)
  let floats = @tensor.Tensor::from_data([1.0, 9.0, 3.0], [3])
  assert_true(argmax(floats).dtype == @core.I32)
  assert_eq(argmax(floats).data[0], 1.0)
}
