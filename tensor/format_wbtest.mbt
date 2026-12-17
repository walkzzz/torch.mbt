///|
fn load_error(input : String) -> String {
  let mut msg = ""
  ignore(deserialize(input)) catch {
    @core.IoError(m) => msg = m
    _ => ()
  }
  msg
}

///|
fn load_invalid(input : String) -> String {
  let mut msg = ""
  ignore(deserialize(input)) catch {
    @core.InvalidArgument(m) => msg = m
    _ => ()
  }
  msg
}

///|
test "describe states dtype, shape and device, and the grad flag when set" {
  let t = ones([2, 3])
  // The grad tag is absent by default, not printed as false: this string is a
  // one-line summary and should only grow when there is something to say.
  assert_true(t.describe() == "Tensor<f32>[2, 3] cpu")
  t.set_requires_grad(true)
  assert_true(t.describe() == "Tensor<f32>[2, 3] cpu requires_grad")
}

///|
test "to_string previews sixteen values and ellipsises the rest" {
  let data = Array::make(20, 2.0)
  let t = Tensor::from_data(data, [20], dtype=@core.F32, device=@core.CPU)
  let text = t.to_string()
  // Whole numbers print without a decimal point; anything else would make a
  // debug dump harder to scan than the numbers themselves.
  assert_true(text.contains("data=[2, 2, 2, 2, 2, 2, 2, 2"))
  assert_true(text.has_suffix(", ...]"))
  // Exactly sixteen values is not truncated: the marker only appears when
  // something was actually dropped.
  let exact = Tensor::from_data(
    Array::make(16, 1.0),
    [16],
    dtype=@core.F32,
    device=@core.CPU,
  )
  assert_true(!exact.to_string().contains("..."))
  // A fractional value keeps four decimals.
  let frac = Tensor::from_data([0.5], [1], dtype=@core.F32, device=@core.CPU)
  assert_true(frac.to_string().contains("data=[0.5]"))
}

///|
test "a tensor survives serialize and deserialize" {
  let t = Tensor::from_data(
    [1.0, 2.5, -3.0, 4.0],
    [2, 2],
    dtype=@core.F32,
    device=@core.CPU,
  )
  let restored = load_tensor(t.save_tensor())
  assert_true(restored.shape == [2, 2])
  assert_true(restored.dtype == @core.F32)
  assert_true(restored.device == @core.CPU)
  assert_true(restored.allclose(t))
  // The checksum field is what makes a corrupted file detectable.
  assert_true(t.serialize().contains("\"checksum\""))
}

///|
test "a checksum that is not a number is recomputed from the data" {
  // A hand written file may carry a placeholder in that slot; the loader sums
  // the data instead of refusing a file it can fully read.
  let text = "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[2],\"data\":[1,2],\"checksum\":\"n/a\"}"
  let restored = deserialize(text)
  assert_true(restored.data[0] == 1.0)
  assert_true(restored.data[1] == 2.0)
}

///|
test "a checksum that does not add up is an error" {
  let text = "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[2],\"data\":[1,2],\"checksum\":99}"
  let msg = load_error(text)
  assert_true(msg == "checksum mismatch on load: tensor is corrupted")
}

///|
test "deserialize names the field it is missing" {
  let no_dtype = load_error("{\"device\":\"cpu\",\"shape\":[],\"data\":[]}")
  assert_true(no_dtype == "missing field 'dtype' in serialized tensor")
  // The checksum is required too; a silently zero checksum would pass every
  // file, including a corrupted one.
  let no_checksum = load_error(
    "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[1],\"data\":[1]}",
  )
  assert_true(no_checksum == "missing field 'checksum' in serialized tensor")
}

///|
test "deserialize rejects input that is not a tensor at all" {
  assert_true(load_error("not json").has_prefix("invalid tensor json: "))
  let not_object = load_error("[1, 2]")
  assert_true(not_object == "serialized tensor must be a json object")
}

///|
test "deserialize reports which field has the wrong type" {
  // Each case names the offending field, because a bare "bad json" would leave
  // the caller guessing which of the five fields to inspect.
  let bad_dtype = load_error(
    "{\"dtype\":1,\"device\":\"cpu\",\"shape\":[],\"data\":[]}",
  )
  assert_true(bad_dtype == "dtype must be a string")
  let bad_device = load_error(
    "{\"dtype\":\"f32\",\"device\":2,\"shape\":[],\"data\":[]}",
  )
  assert_true(bad_device == "device must be a string")
  let bad_shape = load_error(
    "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":3,\"data\":[]}",
  )
  assert_true(bad_shape == "shape must be an array")
  let bad_data = load_error(
    "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[1],\"data\":3}",
  )
  assert_true(bad_data == "data must be an array")
}

///|
test "deserialize refuses non numeric entries in shape and data" {
  let bad_shape_entry = load_error(
    "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[\"x\"],\"data\":[]}",
  )
  assert_true(bad_shape_entry == "shape entries must be numbers")
  let bad_data_entry = load_error(
    "{\"dtype\":\"f32\",\"device\":\"cpu\",\"shape\":[1],\"data\":[\"x\"]}",
  )
  assert_true(bad_data_entry == "data entries must be numbers")
}

///|
test "deserialize refuses names it does not know" {
  let bad_dtype = load_invalid(
    "{\"dtype\":\"q8\",\"device\":\"cpu\",\"shape\":[],\"data\":[],\"checksum\":0}",
  )
  assert_true(bad_dtype == "unknown dtype 'q8'")
  let bad_device = load_invalid(
    "{\"dtype\":\"f32\",\"device\":\"gpu\",\"shape\":[],\"data\":[],\"checksum\":0}",
  )
  assert_true(bad_device == "unknown device 'gpu'")
}
