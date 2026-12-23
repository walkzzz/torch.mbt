///|
/// Scaled dot-product attention over `[B, T, D]` query/key/value tensors.
///
/// Implemented as a composition of existing tracked operators
/// (`narrow` → `reshape` → `matmul` → `softmax` → `mul_scalar` → `matmul` →
/// `stack`) instead of a hand-written kernel: the backward pass then comes from
/// the autograd graph, so there is no second derivative formula to keep in sync
/// with the forward one.
///
/// `matmul` in this library is 2-D, so the batch axis is peeled off and stitched
/// back with `stack`. Query and key must share a feature width, and value must
/// have as many rows as key has positions. The result is `[B, T, D]`.
pub fn scaled_dot_product_attention(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if query.rank() != 3 || key.rank() != 3 || value.rank() != 3 {
    raise @core.InvalidArgument(
      "scaled_dot_product_attention expects [B, T, D] tensors",
    )
  }
  let b = query.shape[0]
  let t = query.shape[1]
  let d = query.shape[2]
  if key.shape[0] != b || value.shape[0] != b {
    raise @core.ShapeMismatch("attention batch sizes differ")
  }
  if key.shape[2] != d || value.shape[2] != d {
    raise @core.ShapeMismatch(
      "attention feature widths differ: query \{d}, key \{key.shape[2]}, value \{value.shape[2]}",
    )
  }
  let s = key.shape[1]
  if value.shape[1] != s {
    raise @core.ShapeMismatch(
      "attention value rows \{value.shape[1]} must match key rows \{s}",
    )
  }
  // An empty batch is a legitimate input — a drained loader, a filtered eval set.
  // Every other operator in the library answers `N = 0` with an empty tensor of
  // the declared shape, and this kernel has to as well: the loop below starts
  // from `heads[0]`, and with `B = 0` there is no slice 0, so the join used to
  // reach into an empty array and take the process down with a `PanicError`.
  if b == 0 {
    return @tensor.zeros([0, t, d], dtype=query.dtype, device=query.device)
  }
  let scale = 1.0 / d.to_double().sqrt()
  let heads : Array[@tensor.Tensor] = []
  let mut i = 0
  while i < b {
    let q = narrow(query, 0, i, 1).reshape([t, d])
    let k = narrow(key, 0, i, 1).reshape([s, d])
    let v = narrow(value, 0, i, 1).reshape([s, d])
    let scores = mul_scalar(matmul(q, k.transpose(0, 1)), scale)
    let probs = softmax(scores, dim=-1)
    let out = matmul(probs, v)
    heads.push(out.reshape([1, t, d]))
    i = i + 1
  }
  // `stack` would add a new axis; the batch axis already exists, so the heads
  // are joined with `concat` instead.
  let mut acc = heads[0]
  let mut j = 1
  while j < b {
    acc = concat(acc, heads[j], dim=0)
    j = j + 1
  }
  acc
}
