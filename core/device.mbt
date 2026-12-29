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

///|
/// `to_str` already carries the sentence that explains the failure, but a catch
/// that only has the generic `Error` value used to print the variant name and
/// drop the payload: `catch { e => e.to_string() }` answered
/// `walkzzz/torch/core.TorchError.InvalidArgument`, so every log line said
/// "something was invalid" and never why. That made `docs/errors.md` -- a table
/// written specifically to be read in logs -- unreadable in practice.
///
/// `Show` is the trait `to_string` goes through, so implementing it here routes
/// the payload back into the generic path without asking callers to pattern-match
/// six variants to get a message.
impl Show for TorchError with fn output(self, logger) {
  logger.write_string(self.to_str())
}

///|
/// Inherent `to_string`, so the payload also survives a plain
/// `catch { e => e.to_string() }`.
///
/// `Show` alone is not enough: an `impl` is not callable as a method until it is
/// promoted, and MoonBit's own diagnostic says so ("did you mean
/// `Show::to_string`?"). Every caller that formats a caught error in place --
/// `println`, log lines, the `check_gaps.py` scan downstream -- reaches for
/// `.to_string()`, so the promotion belongs here rather than in each caller.
/// It forwards to `to_str`, which stays the single owner of the wording.
pub fn TorchError::to_string(self : TorchError) -> String {
  self.to_str()
}
