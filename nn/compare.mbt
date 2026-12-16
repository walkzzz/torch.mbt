///|
/// Whether two modules hold the same parameters.
///
/// The usual way to check a save/load round trip is to compare parameter lists by
/// hand, one tensor at a time, and the usual bug is comparing the wrong pairs
/// after a module gained a bias. This compares the lists in `parameters()` order
/// and stops at the first difference, which is the answer the caller wants: a
/// load that silently mapped weights onto the wrong tensor.
///
/// A count or shape difference is `false` rather than an error: two modules of
/// different architecture are simply not the same model, and the caller is asking
/// a yes/no question.
pub fn same_parameters(
  a : &Module,
  b : &Module,
  atol~ : Double = 1.0e-6,
  rtol~ : Double = 1.0e-6,
) -> Bool raise @core.TorchError {
  let left = a.parameters()
  let right = b.parameters()
  if left.length() != right.length() {
    return false
  }
  for i in 0..<left.length() {
    let x = left[i]
    let y = right[i]
    if @core.shape_to_str(x.shape) != @core.shape_to_str(y.shape) {
      return false
    }
    if !x.allclose(y, atol~, rtol~) {
      return false
    }
  }
  true
}
