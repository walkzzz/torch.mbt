///|
test "device names carry their ordinal" {
  assert_true(Device::CPU.to_str() == "cpu")
  assert_true(Device::WASM.to_str() == "wasm")
  // Reserved devices still have to print, because error messages show them.
  assert_true(Device::CUDA(0).to_str() == "cuda:0")
  assert_true(Device::NPU(3).to_str() == "npu:3")
}

///|
test "only cpu and wasm execute in this process" {
  assert_true(Device::CPU.is_host())
  assert_true(Device::WASM.is_host())
  // The two accelerated devices are declared but not host resident; kernels
  // must not treat them as callable without a backend.
  assert_true(!Device::CUDA(0).is_host())
  assert_true(!Device::NPU(1).is_host())
}

///|
test "layout names say which axis is innermost" {
  assert_true(Layout::RowMajor.to_str() == "row_major")
  assert_true(Layout::ChannelFirst.to_str() == "nchw")
  assert_true(Layout::ChannelLast.to_str() == "nhwc")
}

///|
test "every error variant renders with its own prefix" {
  // A shared prefix would make the six cases indistinguishable in a log.
  let cases : Array[TorchError] = [
    ShapeMismatch("a"),
    DTypeMismatch("b"),
    IndexOutOfBounds("c"),
    InvalidArgument("d"),
    BackendUnsupported("e"),
    IoError("f"),
  ]
  let rendered = cases.map(e => e.to_str())
  let expected = [
    "ShapeMismatch: a", "DTypeMismatch: b", "IndexOutOfBounds: c", "InvalidArgument: d",
    "BackendUnsupported: e", "IoError: f",
  ]
  // Join first: arrays do not compare structurally, strings do.
  assert_true(rendered.join("|") == expected.join("|"))
  // Distinctness is the property that matters, so state it directly.
  let mut distinct = true
  for i, a in rendered {
    for j, b in rendered {
      if i != j && a == b {
        distinct = false
      }
    }
  }
  assert_true(distinct)
}
