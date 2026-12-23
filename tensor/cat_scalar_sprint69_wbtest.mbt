///|
/// A trailing dimension may differ from chunk to chunk only in `shape[0]`, so a
/// rank-0 tensor has no axis to join along. Reading `shape[0]` before checking
/// turns that into a `PanicError`, which is not a `TorchError` and cannot be
/// caught -- the whole test executable dies with `0xc0000409`. This lives in its
/// own file for exactly that reason: a panic aborts every test after it.
test "cat rejects a rank-0 input instead of reading past its shape" {
  let scalar = Tensor::from_data([1.0], [])
  let rejected = try {
    ignore(cat([scalar, scalar]))
    false
  } catch {
    @core.InvalidArgument(msg) => msg == "cat needs at least one axis"
    _ => false
  }
  assert_true(rejected)
}
