///|
/// `cumsum(t, dim=-1)`: prefix sums along `dim`.
///
/// The eager side of N-G6 / G11: `torch.cumsum(scores, dim=-1)` is how
/// nucleus-sampling and position planning are written, and every port of those
/// scripts has been rewriting it as a loop over the last axis.
///
/// `outer × len × inner` split is the whole implementation: with row-major data
/// the prefix runs `inner`-strided, which is what makes `dim=-1` (inner == 1) the
/// cheap case and `dim=0` the contiguous case. `ops` tensors are contiguous
/// (`Tensor::from_owned`), so `data` order is the run order and no stride walk is
/// needed; a strided input would have to be materialised first.
pub fn cumsum(
  t : @tensor.Tensor,
  dim~ : Int32 = -1,
) -> @tensor.Tensor raise @core.TorchError {
  require_number(t, "cumsum")
  let rank = t.shape.length()
  let d = resolve_dim(dim, rank)
  let len = t.shape[d]
  let mut outer = 1
  for i in 0..<d {
    outer = outer * t.shape[i]
  }
  let mut inner = 1
  for i in (d + 1)..<rank {
    inner = inner * t.shape[i]
  }
  let data = t.data.copy()
  for o in 0..<outer {
    for i in 1..<len {
      for k in 0..<inner {
        let at = (o * len + i) * inner + k
        data[at] = data[at] + data[at - inner]
      }
    }
  }
  // The gradient of a prefix sum is a *suffix* sum: an input at position `i`
  // reaches every output `j >= i`, so it collects `sum(g[i..])`. Writing this as
  // "the same cumsum again" is the classic off-by-one — it would give `sum(g[..i])`.
  @tensor.tracked_output(data, t.shape, t.dtype, t.device, [t], fn(g) {
    let gt = g.copy()
    for o in 0..<outer {
      for i in 1..<len {
        let from = len - i
        for k in 0..<inner {
          let at = (o * len + from) * inner + k
          gt[at - inner] = gt[at - inner] + gt[at]
        }
      }
    }
    @tensor.acc_grad(t, gt)
  })
}
