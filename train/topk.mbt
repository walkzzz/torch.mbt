///|
/// Top-k accuracy: whether the right class was among the k highest scores.
///
/// Top-1 accuracy is a blunt instrument on a dataset with many classes. A model
/// that puts the correct digit second out of ten has learned something real, and
/// top-1 scores it identically to a model that put it last. Top-k is the standard
/// companion number for exactly that reason, and it is the metric a reader of a
/// ten-class result expects to see next to the top-1 figure.
///
/// The k-th place matters as much as the first, so the selection is deterministic:
/// scores are ranked by value descending, and equal scores keep the lower class
/// index. Without that tie-break, two runs of the same model could disagree about
/// which class occupied place k.

///|
/// The `k` highest-scoring class indices for each row of a `[N, C]` score matrix,
/// in descending score order.
///
/// `k` larger than the number of classes is refused rather than clamped: a caller
/// asking for top-32 of 10 classes has confused two datasets, and silently
/// answering "all of them" hides the mistake behind a perfect score.
///
/// `NaN` counts as the highest score, the same verdict `ops.topk` and `max` give
/// (see `docs/limits.md`): a row whose first class is NaN used to win the row by
/// being *unbeatable* rather than by being highest — `v > NaN` is false, so once
/// NaN got picked nothing could replace it — while a NaN anywhere else was
/// skipped entirely. Two spellings of the same broken score, decided by position.
pub fn row_topk(
  t : @tensor.Tensor,
  k~ : Int32,
) -> Array[Array[Int32]] raise @core.TorchError {
  if t.rank() != 2 {
    raise @core.InvalidArgument("row_topk expects a [N, C] tensor")
  }
  let rows = t.shape[0]
  let cols = t.shape[1]
  if k <= 0 {
    raise @core.InvalidArgument("top-k needs k >= 1, got \{k}")
  }
  if k > cols {
    raise @core.InvalidArgument(
      "top-k of \{k} exceeds the \{cols} classes available",
    )
  }
  let out : Array[Array[Int32]] = []
  for r in 0..<rows {
    let chosen : Array[Int32] = []
    for _ in 0..<k {
      let mut best = -1
      let mut best_v = 0.0
      for c in 0..<cols {
        if chosen.contains(c) {
          continue
        }
        let v = t.data[r * cols + c]
        // Strictly greater keeps the earliest class on a tie, which is what makes
        // the ranking stable across builds. `NaN` has to be spelled out: it is
        // not greater than anything, so a bare `>` both skips it and refuses to
        // replace it once it has been picked.
        let better = if best < 0 {
          true
        } else if v != v {
          // A NaN beats a finite score, but not another NaN (that tie keeps the
          // earlier index).
          best_v == best_v
        } else if best_v != best_v {
          false
        } else {
          v > best_v
        }
        if better {
          best = c
          best_v = v
        }
      }
      chosen.push(best)
    }
    out.push(chosen)
  }
  out
}

///|
/// Fraction of rows whose target appears anywhere in that row's ranked list.
///
/// The list is the output of `row_topk`, so a caller who wants top-1 and top-5 from
/// the same forward pass can rank once with `k=5` and score the first one or all
/// five, instead of running the model twice.
pub fn top_k_accuracy(
  ranked : Array[Array[Int32]],
  target : @tensor.Tensor,
) -> Double raise @core.TorchError {
  if target.numel() != ranked.length() {
    raise @core.ShapeMismatch(
      "top_k_accuracy needs one target per row: \{target.numel()} vs \{ranked.length()}",
    )
  }
  if ranked.length() == 0 {
    return 0.0
  }
  let mut hits = 0
  for i in 0..<ranked.length() {
    if ranked[i].contains(whole_class(target.data[i], "top_k_accuracy")) {
      hits = hits + 1
    }
  }
  hits.to_double() / ranked.length().to_double()
}

///|
/// Top-k accuracy straight from a `[N, C]` score matrix.
pub fn top_k_accuracy_of_logits(
  logits : @tensor.Tensor,
  target : @tensor.Tensor,
  k~ : Int32 = 5,
) -> Double raise @core.TorchError {
  top_k_accuracy(row_topk(logits, k~), target)
}
