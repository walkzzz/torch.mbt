///|
/// S245 / G28 + G06：序列化的两种「写得出、读不回」。
///
/// `serialize` 写的是 `DType::to_str` / `Device::to_str` 的输出，`deserialize`
/// 却只认一张手写名单。名单少一项，后果不是「格式不认」，而是**同一份文件在
/// 写它的那一侧是合法的、在读它的这一侧是损坏的**：
///
///   `dtype=F64` 的张量写成 `"dtype":"f64"`，读回抛 `unknown dtype 'f64'`。
///   F64 是唯一无损档，也是对拍基线与训练中间态最常用的档。
///
///   `.to(CUDA(0))` 的张量写成 `"device":"cuda:0"`，读回抛 `unknown device`。
///   0.1.399 起 `to(CUDA)` 本身会被 `BackendUnsupported` 拦住（G07），但**已经
///   落盘的历史文件**仍然要靠解析器读回来，所以两个方向都补。
///
/// 这两条合起来的方法论：写与读共用一个字符串，否则名单迟早会漂移。

///|
test "s245 f64 survives a serialize / deserialize round trip" {
  let t = Tensor::from_data([1.0, 2.5], [2], dtype=@core.F64)
  assert_true(t.serialize().contains("\"dtype\":\"f64\""))
  let back = deserialize(t.serialize())
  assert_true(back.dtype == @core.F64)
  // F64 的 `cast_value` 是恒等，所以每个字节都原样回来。
  assert_eq(back.data[0], 1.0)
  assert_eq(back.data[1], 2.5)
}

///|
test "s245 every dtype the writer can emit is one the reader accepts" {
  // 名单漂移是这条缺口唯一的成因，所以用例直接枚举写侧的全部取值，而不是
  // 只补一个 "f64"。
  for
    dtype in [
      @core.F64,
      @core.F32,
      @core.F16,
      @core.BF16,
      @core.I32,
      @core.I64,
      @core.BOOL,
    ] {
    let t = Tensor::from_data([1.0], [1], dtype~)
    let back = deserialize(t.serialize())
    assert_true(back.dtype == dtype)
  }
}

///|
test "s245 a cuda label round trips, so a saved tensor loads on the other side" {
  let t = Tensor::from_data([11.0, 22.0], [2], device=@core.CUDA(0))
  assert_true(t.serialize().contains("\"device\":\"cuda:0\""))
  let back = deserialize(t.serialize())
  assert_true(back.device == @core.CUDA(0))
  assert_eq(back.data[0], 11.0)
}

///|
test "s245 an npu label with a multi-digit ordinal round trips" {
  let t = Tensor::from_data([3.0], [1], device=@core.NPU(12))
  let back = deserialize(t.serialize())
  assert_true(back.device == @core.NPU(12))
}

///|
test "s245 a device name the writer never emits is still refused" {
  let base = Tensor::from_data([1.0], [1]).serialize()
  for bad in ["tpu:0", "cuda:", "cuda:-1", "cuda:+0", "cuda: 1", "cuda:1x"] {
    let doc = base.replace(
      old="\"device\":\"cpu\"",
      new="\"device\":\"" + bad + "\"",
    )
    assert_true(doc != base)
    let err = try {
      ignore(deserialize(doc))
      ""
    } catch {
      @core.InvalidArgument(m) => m
      other => "unexpected: \{other.to_string()}"
    }
    assert_true(err.contains("unknown device"))
  }
}

///|
test "s245 an ordinal past Int32 does not wrap into another device" {
  let base = Tensor::from_data([1.0], [1]).serialize()
  let doc = base.replace(
    old="\"device\":\"cpu\"",
    new="\"device\":\"cuda:4294967296\"",
  )
  let err = try {
    ignore(deserialize(doc))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("unknown device"))
}
