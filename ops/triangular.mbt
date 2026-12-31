///|
/// Lower-triangular part of the last two axes: `out[..., i, j] = t[..., i, j]`
/// when `j <= i + diagonal`, and `0` elsewhere.
///
/// The leading axes are batch, so a `[B, T, S]` score tensor gets its own band
/// per batch. `diagonal` shifts the band: `0` keeps the diagonal itself, `1`
/// keeps one extra superdiagonal, `-1` drops it. Any `Int32` is legal — a value
/// past the far corner keeps everything (large positive) or nothing (large
/// negative), which is what PyTorch does too; there is no range error to write
/// and no caller who has to clamp it first.
///
/// This is a **composition**, not a second kernel: `tril_mask` already owns the
/// band rule (`c - r <= diagonal`, in `Int64`) and `select` already owns "keep
/// one operand where the mask says so". A private copy of the predicate here
/// would be the same rule written twice — the failure mode is that one copy
/// learns about an empty axis or an `Int32` overflow and the other does not, and
/// both keep passing their own tests. What this function adds is only the two
/// things neither primitive knows: the name it answers to in an error message,
/// and the value-side shape of the answer.
///
/// Cost, stated rather than hidden: one `BOOL` mask and one zero buffer of the
/// same shape as `t`, so three passes over `t`'s element count instead of one.
/// `tril` builds masks and cuts tensors apart; it is not on a per-element path,
/// and if it ever becomes one, the pass count is the thing to revisit first.
///
/// Gradients come from `select`, unchanged: a value outside the band is a
/// structural zero, so the incoming gradient there does not reach `t`, while
/// every position inside the band keeps its own gradient.
pub fn tril(
  t : @tensor.Tensor,
  diagonal~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  if t.rank() < 2 {
    raise @core.InvalidArgument(
      "tril needs at least a rank-2 tensor, got rank \{t.rank()}",
    )
  }
  select(tril_mask(t, diagonal~), t, zeros_like(t))
}

///|
/// Upper-triangular part of the last two axes: `out[..., i, j] = t[..., i, j]`
/// when `j >= i + diagonal`, and `0` elsewhere.
///
/// The mirror of `tril`: same batch handling, same `diagonal` shift, same
/// composition over `tril_mask` + `select`, same structural-zero backward.
///
/// `j >= i + d` is the complement of `j - i <= d - 1`, so the mask passed down is
/// `tril_mask(t, diagonal = d - 1)`. That subtraction is the one place `Int32`
/// can bite: at `d == Int32::min` it would wrap to `Int32::max` and flip "keep
/// everything" into "keep nothing", so the minimum keeps its original value —
/// `tril_mask(t, d)` there keeps nothing, and the complement keeps all of `t`,
/// which is what `triu(t, diagonal = Int32::min)` means.
///
/// The two are **not** complementary at the same `diagonal`: both keep the line
/// `j == i + d`, so `tril(x, d) + triu(x, d)` is `x` plus that line again. The
/// split that adds back to `x` exactly is `tril(x, d) + triu(x, d + 1)` — every
/// cell kept by exactly one side.
pub fn triu(
  t : @tensor.Tensor,
  diagonal~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  if t.rank() < 2 {
    raise @core.InvalidArgument(
      "triu needs at least a rank-2 tensor, got rank \{t.rank()}",
    )
  }
  // `-2147483647` is `Int32::min + 1`, written as a literal so the comparison
  // itself cannot overflow: only the exact minimum is left unshifted.
  let shift = if diagonal > -2147483647 { diagonal - 1 } else { diagonal }
  select(tril_mask(t, diagonal=shift), zeros_like(t), t)
}
