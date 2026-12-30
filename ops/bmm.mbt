///|
/// Batched matrix product: `[B, M, K] @ [B, K, N] -> [B, M, N]`.
///
/// The checks below are this entry's own contract (rank exactly 3, equal batch
/// sizes, equal inner dimension, non-empty batch) and keep their wording. Once
/// they pass, the product is handed to the batched `matmul` path, which runs
/// the same per-batch kernels (`matvec_into` for `M <= 64`, the transposed
/// tiled kernel above that) straight into one `[B, M, N]` buffer with a single
/// reused transpose scratch. The earlier body sliced each batch with `narrow`,
/// reshaped it, called rank-2 `matmul` and copied every result back through
/// `stack`; the numbers are identical because the kernels and accumulation
/// order per batch did not change, only the copies around them disappeared.
/// Autograd follows `matmul`'s batched backward, which computes the same
/// `dA_b = G_b @ B_bᵀ` and `dB_b = A_bᵀ @ G_b` per batch.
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
  matmul(a, b)
}
