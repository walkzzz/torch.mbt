///|
/// S187: two findings, and the second one is why the first was invisible.
///
/// 1. `nn.Module` was declared `pub trait`, so **no package outside `nn` could
///    implement it** — every training entry point takes `&Module`, which made
///    "bring your own module" a closed door (`Cannot implement trait 'Module'
///    because it is readonly`). It is `pub(open)` now, and this file is the proof:
///    the module below lives in `train`, not in `nn`.
/// 2. With that door open, `confusion_matrix` was measured against a forward whose
///    logit width changes between batches: a `[2, 2]` batch followed by a `[2, 3]`
///    one returned a 3-class table for four samples, silently — `classes` was
///    reassigned per batch, so the pairs collected from the first batch were placed
///    on a grid that did not exist when they were made.
pub struct S187Wide {
  widths : Array[Int32]
  calls : Array[Int32]
}

///|
pub impl @nn.Module for S187Wide with fn forward(self, x) -> @tensor.Tensor raise @core.TorchError {
  let rows = x.shape[0]
  let at = self.calls[0]
  let width = self.widths[if at < self.widths.length() {
      at
    } else {
      self.widths.length() - 1
    }]
  self.calls[0] = at + 1
  @tensor.Tensor::from_data(Array::make(rows * width, 0.0), [rows, width])
}

///|
pub impl @nn.Module for S187Wide with fn parameters(self) -> Array[
  @tensor.Tensor,
] {
  ignore(self)
  []
}

///|
pub impl @nn.Module for S187Wide with fn parameter_names(self) -> Array[String] {
  ignore(self)
  []
}

///|
pub impl @nn.Module for S187Wide with fn set_training(self, flag) -> Unit {
  ignore(self)
  ignore(flag)
}

///|
pub impl @nn.Module for S187Wide with fn name(self) -> String {
  ignore(self)
  "s187_wide"
}

///|
fn s187_four_rows() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let inputs = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    [4, 2],
  )
  let targets = @tensor.Tensor::from_data(
    [0.0, 0.0, 0.0, 0.0],
    [4],
    dtype=@core.DType::I32,
  )
  (inputs, targets)
}

///|
fn s187_table(widths : Array[Int32], batch_size : Int32) -> String {
  let r = try {
    let (inputs, targets) = s187_four_rows()
    let model = { widths, calls: [0], }
    let m : &@nn.Module = model
    let t = confusion_matrix(m, inputs, targets, batch_size~)
    "classes=\{t.classes()} total=\{t.total()} cell00=\{t.count(0, 0)}"
  } catch {
    @core.ShapeMismatch(msg) => "ShapeMismatch: " + msg
    _ => "other"
  }
  r
}

///|
test "a class count that changes between batches is refused" {
  assert_true(
    s187_table([2, 3], 2) ==
    "ShapeMismatch: confusion_matrix class count changed between batches: 2 then 3",
  )
  // The same widths in the other direction, so the message's two sizes are not a
  // constant: a check written as `width != 2` would pass the case above and fail
  // this one.
  assert_true(
    s187_table([3, 2], 2) ==
    "ShapeMismatch: confusion_matrix class count changed between batches: 3 then 2",
  )
}

///|
test "a stable class count still builds the table" {
  // Two batches, same width: the check must not fire on the ordinary path.
  assert_true(s187_table([2, 2], 2) == "classes=2 total=4 cell00=4")
  // One batch, width three.
  assert_true(s187_table([3], 4) == "classes=3 total=4 cell00=4")
}
