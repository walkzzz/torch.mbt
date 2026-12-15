///|
/// Batched matrix product: `[B, M, K] @ [B, K, N] -> [B, M, N]`.
///
/// The reference `matmul` is rank-2 only — it carries the blocked kernel and the
/// edge handling — so the batched form is built by slicing the batch axis and
/// reusing that kernel instead of growing a second implementation. The slices go
/// through `narrow` and `reshape`, and the results come back through `stack`,
/// so the whole thing differentiates through the operators that already exist
/// rather than through a hand-written backward pass.
///
/// Every batch entry must agree on both the inner dimension and the batch size;
/// a broadcast between different batch sizes is not supported and is rejected.
pub fn bmm(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if a.rank() != 3 || b.rank() != 3 {
    raise @core.ShapeMismatch(
      "bmm expects [B, M, K] and [B, K, N], got \{@core.shape_to_str(a.shape)} and \{@core.shape_to_str(b.shape)}",
    )
  }
  let batch = a.shape[0]
  if b.shape[0] != batch {
    raise @core.ShapeMismatch(
      "bmm batch sizes differ: \{batch} vs \{b.shape[0]}",
    )
  }
  if a.shape[2] != b.shape[1] {
    raise @core.ShapeMismatch(
      "bmm inner dimensions differ: \{a.shape[2]} vs \{b.shape[1]}",
    )
  }
  if batch == 0 {
    raise @core.InvalidArgument("bmm needs at least one batch entry")
  }
  let rows = a.shape[1]
  let inner = a.shape[2]
  let cols = b.shape[2]
  let parts : Array[@tensor.Tensor] = []
  for i in 0..<batch {
    let ai = narrow(a, 0, i, 1).reshape([rows, inner])
    let bi = narrow(b, 0, i, 1).reshape([inner, cols])
    parts.push(matmul(ai, bi))
  }
  stack(parts, dim=0)
}
