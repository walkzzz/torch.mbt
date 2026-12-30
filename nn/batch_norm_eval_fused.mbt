///|
/// Inference-only fused `BatchNorm2d` eval fast path.
///
/// The composed eval branch is `sub -> add_scalar -> sqrt -> div -> mul -> add`
/// over `[1, C, 1, 1]` views, which allocates one intermediate tensor per
/// operator and walks a broadcast index map on each step. This kernel writes
/// the final buffer directly, reproducing every `cast_value` rounding point of
/// that chain bit for bit:
///
/// `denom[c] = cast(sqrt(cast(running_var[c] + eps)))` (negative -> NaN),
/// `centered = cast(x - running_mean[c])`,
/// `normed = cast(centered / denom[c])`,
/// `scaled = cast(normed * gamma[c])`,
/// `out = cast(scaled + beta[c])`.
///
/// Callers reserve this entry for float tensors whose params and running stats
/// share the input dtype/device, each with `numel == C`, a non-empty input, and
/// calls that do not need a graph. Anything else stays on the composed path so
/// its validation order, error wording and autograd graph are untouched.
fn batch_norm_eval_fused(
  input : @tensor.Tensor,
  gamma : @tensor.Tensor,
  beta : @tensor.Tensor,
  running_mean : @tensor.Tensor,
  running_var : @tensor.Tensor,
  eps : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let dtype = input.dtype
  let n = input.shape[0]
  let c = input.shape[1]
  let hw = input.shape[2] * input.shape[3]
  let data = Array::make(input.numel(), 0.0)
  let xd = input.data
  let gd = gamma.data
  let bd = beta.data
  let rmd = running_mean.data
  let rvd = running_var.data
  let denom = Array::make(c, 0.0)
  let mut ch = 0
  while ch < c {
    let shifted = dtype.cast_value(rvd.unsafe_get(ch) + eps)
    let root = if shifted < 0.0 { 0.0 / 0.0 } else { shifted.sqrt() }
    denom.unsafe_set(ch, dtype.cast_value(root))
    ch = ch + 1
  }
  let mut ci = 0
  while ci < c {
    let mean = rmd.unsafe_get(ci)
    let inv = denom.unsafe_get(ci)
    let scale = gd.unsafe_get(ci)
    let shift = bd.unsafe_get(ci)
    let mut ni = 0
    while ni < n {
      let base = (ni * c + ci) * hw
      let mut i = 0
      while i < hw {
        let idx = base + i
        let centered = dtype.cast_value(xd.unsafe_get(idx) - mean)
        let normed = dtype.cast_value(centered / inv)
        let scaled = dtype.cast_value(normed * scale)
        data.unsafe_set(idx, dtype.cast_value(scaled + shift))
        i = i + 1
      }
      ni = ni + 1
    }
    ci = ci + 1
  }
  @tensor.Tensor::from_buffer(data, input.shape, dtype~, device=input.device)
}
