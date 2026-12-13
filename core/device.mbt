///|
/// Execution device of a tensor. `CUDA` and `NPU` carry a device ordinal and
/// are reserved for later phases; V0.1 executes both `CPU` and `WASM`
/// in-process.
#derive(Eq)
pub(all) enum Device {
  CPU
  WASM
  CUDA(Int32)
  NPU(Int32)
}

///|
pub fn Device::to_str(self : Device) -> String {
  match self {
    Device::CPU => "cpu"
    Device::WASM => "wasm"
    Device::CUDA(i) => "cuda:\{i}"
    Device::NPU(i) => "npu:\{i}"
  }
}

///|
pub fn Device::is_host(self : Device) -> Bool {
  match self {
    Device::CPU | Device::WASM => true
    _ => false
  }
}

///|
/// Memory layout hint. V0.1 materialises views, so every kernel sees a
/// row-major buffer; the layout tag is carried for IR-level planning.
#derive(Eq)
pub(all) enum Layout {
  RowMajor
  ChannelFirst
  ChannelLast
}

///|
pub fn Layout::to_str(self : Layout) -> String {
  match self {
    Layout::RowMajor => "row_major"
    Layout::ChannelFirst => "nchw"
    Layout::ChannelLast => "nhwc"
  }
}

///|
pub(all) suberror TorchError {
  ShapeMismatch(String)
  DTypeMismatch(String)
  IndexOutOfBounds(String)
  InvalidArgument(String)
  BackendUnsupported(String)
  IoError(String)
}

///|
pub fn TorchError::to_str(self : TorchError) -> String {
  match self {
    ShapeMismatch(m) => "ShapeMismatch: " + m
    DTypeMismatch(m) => "DTypeMismatch: " + m
    IndexOutOfBounds(m) => "IndexOutOfBounds: " + m
    InvalidArgument(m) => "InvalidArgument: " + m
    BackendUnsupported(m) => "BackendUnsupported: " + m
    IoError(m) => "IoError: " + m
  }
}
