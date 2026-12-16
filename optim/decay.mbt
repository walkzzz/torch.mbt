///|
/// Which parameter tensors a weight-decay term applies to.
///
/// Weight decay is meant to shrink the weights that multiply an input, not the
/// biases that shift it and not the scales that normalise it: shrinking a bias
/// biases the model, and shrinking a normalisation gain undoes the normalisation
/// the layer exists to perform. The usual rule of thumb is the one PyTorch's
/// examples state in prose -- exempt every parameter with rank <= 1 -- and this
/// module makes that rule executable instead of conventional.
///
/// A negative `exempt_rank` keeps the historical behaviour, where decay applies to
/// every parameter, so existing training runs keep their trajectories.
pub fn decay_skip_mask(
  params : Array[@tensor.Tensor],
  exempt_rank~ : Int32 = -1,
) -> Array[Bool] {
  let mask : Array[Bool] = []
  for p in params {
    mask.push(exempt_rank >= 0 && p.rank() <= exempt_rank)
  }
  mask
}
