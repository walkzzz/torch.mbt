///|
/// Metrics that two examples had already written twice.
///
/// Accuracy over a `[N, C]` score matrix needs a per-row argmax, and `ops.argmax`
/// is a global reduction -- correct for a single vector, wrong for a batch. Both
/// `examples/minibatch.mbt` and `examples/cnn_train.mbt` grew their own row-wise
/// loop as a result, which is the point at which the loop should stop being
/// example code: two copies of a metric can disagree, and then the reported
/// accuracy depends on which example produced it.
pub fn row_argmax(t : @tensor.Tensor) -> Array[Int32] raise @core.TorchError {
  if t.rank() != 2 {
    raise @core.InvalidArgument("row_argmax expects a [N, C] tensor")
  }
  let rows = t.shape[0]
  let cols = t.shape[1]
  let out : Array[Int32] = []
  for r in 0..<rows {
    let mut best = 0
    let mut best_v = t.data[r * cols]
    let mut c = 1
    while c < cols {
      let v = t.data[r * cols + c]
      // Same rule as `ops.argmax`: a NaN wins outright, because `>` cannot rank
      // it and the alternative is an answer that depends on the NaN's column.
      if v != v {
        best = c
        break
      }
      if v > best_v {
        best_v = v
        best = c
      }
      c = c + 1
    }
    out.push(best)
  }
  out
}

///|
/// Reads one label out of a target buffer, refusing a value that is not a whole
/// number.
///
/// `to_int` truncates toward zero, so `-0.5` becomes class `0` and `1.5` becomes
/// class `1` -- and in a metric that reads as a *hit* rather than an error: the
/// broken label scored against class 0, so the number looked better, not worse.
/// The check runs on the value, before the conversion, the same way
/// `ops/loss.mbt` refuses its targets.
///
/// Only integrality is checked here. The range belongs to whoever knows the class
/// count -- `confusion_matrix` does, a bare `accuracy` does not -- and a negative
/// *whole* label keeps whatever behaviour it already had (a miss, or the range
/// sentence from the caller). The upper bound is defensive: an integral value
/// above `Int32` max would otherwise convert to garbage and compare as a class.
fn whole_class(raw : Double, what : String) -> Int32 raise @core.TorchError {
  if raw != raw.floor() {
    raise @core.InvalidArgument("\{what} target class \{raw} is not an integer")
  }
  if raw > 2147483647.0 {
    raise @core.IndexOutOfBounds(
      "\{what} target class \{raw} is above the Int32 range",
    )
  }
  raw.to_int()
}

///|
/// Fraction of rows whose predicted class equals the target.
///
/// `target` holds one class index per row, the same convention `cross_entropy`
/// uses, so a training loop can pass the labels it already has.
pub fn accuracy(
  pred : Array[Int32],
  target : @tensor.Tensor,
) -> Double raise @core.TorchError {
  if target.numel() != pred.length() {
    raise @core.ShapeMismatch(
      "accuracy needs one target per prediction: \{target.numel()} vs \{pred.length()}",
    )
  }
  if pred.length() == 0 {
    return 0.0
  }
  let mut hits = 0
  for i in 0..<pred.length() {
    if pred[i] == whole_class(target.data[i], "accuracy") {
      hits = hits + 1
    }
  }
  hits.to_double() / pred.length().to_double()
}

///|
/// `accuracy` straight from a `[N, C]` score matrix.
pub fn accuracy_of_logits(
  logits : @tensor.Tensor,
  target : @tensor.Tensor,
) -> Double raise @core.TorchError {
  accuracy(row_argmax(logits), target)
}
