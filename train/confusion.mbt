///|
/// How often each true class was predicted as each class.
///
/// Accuracy answers "how many were right" and stops there, which hides the shape of
/// the mistakes: a two-class model that is 90% right because one class is easy
/// looks the same as one that is 90% right because it is uniformly decent. The
/// matrix keeps the pairs, so a class that is never recalled is visible even when
/// the total looks fine.
pub struct Confusion {
  classes : Int32
  /// Row-major, `cells[truth * classes + predicted]`.
  cells : Array[Int32]
}

///|
pub fn Confusion::classes(self : Confusion) -> Int32 {
  self.classes
}

///|
/// Samples whose true class was `truth` and whose prediction was `predicted`.
pub fn Confusion::count(
  self : Confusion,
  truth : Int32,
  predicted : Int32,
) -> Int32 {
  if truth < 0 || truth >= self.classes || predicted < 0 {
    return 0
  }
  if predicted >= self.classes {
    return 0
  }
  self.cells[truth * self.classes + predicted]
}

///|
pub fn Confusion::total(self : Confusion) -> Int32 {
  let mut total = 0
  for c in self.cells {
    total = total + c
  }
  total
}

///|
/// Share of all samples on the diagonal.
pub fn Confusion::accuracy(self : Confusion) -> Double {
  let total = self.total()
  if total == 0 {
    return 0.0
  }
  let mut hits = 0
  for i in 0..<self.classes {
    hits = hits + self.cells[i * self.classes + i]
  }
  hits.to_double() / total.to_double()
}

///|
/// `recall(class)`: of the samples that really are `class`, how many were caught.
/// A class with no samples reports 0 rather than an invented perfect score.
pub fn Confusion::recall(self : Confusion, cls : Int32) -> Double {
  if cls < 0 || cls >= self.classes {
    return 0.0
  }
  let mut actual = 0
  for j in 0..<self.classes {
    actual = actual + self.cells[cls * self.classes + j]
  }
  if actual == 0 {
    return 0.0
  }
  self.cells[cls * self.classes + cls].to_double() / actual.to_double()
}

///|
/// `precision(class)`: of the samples predicted `class`, how many were right.
pub fn Confusion::precision(self : Confusion, cls : Int32) -> Double {
  if cls < 0 || cls >= self.classes {
    return 0.0
  }
  let mut predicted = 0
  for i in 0..<self.classes {
    predicted = predicted + self.cells[i * self.classes + cls]
  }
  if predicted == 0 {
    return 0.0
  }
  self.cells[cls * self.classes + cls].to_double() / predicted.to_double()
}

///|
/// Harmonic mean of precision and recall; 0 when either is 0, which is what makes
/// it stricter than accuracy on an imbalanced set.
pub fn Confusion::f1(self : Confusion, cls : Int32) -> Double {
  let p = self.precision(cls)
  let r = self.recall(cls)
  if p + r <= 0.0 {
    return 0.0
  }
  2.0 * p * r / (p + r)
}

///|
/// The unweighted mean of the per-class F1 scores: every class counts the same, so a
/// rare class that is missed drags this down even when accuracy stays high.
pub fn Confusion::macro_f1(self : Confusion) -> Double {
  if self.classes == 0 {
    return 0.0
  }
  let mut total = 0.0
  for c in 0..<self.classes {
    total = total + self.f1(c)
  }
  total / self.classes.to_double()
}

///|
/// The matrix as CSV: a `truth\predicted` corner plus one column per class.
pub fn Confusion::to_csv(self : Confusion) -> String {
  let header : Array[String] = ["truth\\predicted"]
  for j in 0..<self.classes {
    header.push(j.to_string())
  }
  let lines : Array[String] = [header.join(",")]
  for i in 0..<self.classes {
    let row : Array[String] = [i.to_string()]
    for j in 0..<self.classes {
      row.push(self.cells[i * self.classes + j].to_string())
    }
    lines.push(row.join(","))
  }
  lines.join("\n")
}

///|
/// Counts the matrix for `inputs`/`targets` in batches, without gradients and without
/// changing the model's mode -- like `evaluate`, the caller decides whether this is a
/// training-mode or inference-mode measurement.
pub fn confusion_matrix(
  model : &@nn.Module,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  batch_size~ : Int32 = 256,
  drop_last~ : Bool = false,
) -> Confusion raise @core.TorchError {
  if inputs.rank() < 2 {
    raise @core.InvalidArgument(
      "confusion_matrix expects an [N, ...] input, got rank \{inputs.rank()}",
    )
  }
  let samples = inputs.shape[0]
  if targets.numel() != samples {
    raise @core.ShapeMismatch(
      "confusion_matrix needs one target per row: \{targets.numel()} vs \{samples}",
    )
  }
  if batch_size <= 0 {
    raise @core.InvalidArgument(
      "confusion_matrix batch_size must be positive, got \{batch_size}",
    )
  }
  let batches = epoch_batches(samples, batch_size~, drop_last~)
  let body : () -> Confusion raise @core.TorchError = () => {
    let mut classes = 0
    let pairs : Array[(Int32, Int32)] = []
    for batch in batches {
      let xs = @ops.take_rows(inputs, batch)
      let ys = @ops.take_rows(targets, batch)
      let logits = model.forward(xs)
      if logits.rank() != 2 {
        raise @core.ShapeMismatch(
          "confusion_matrix needs [N, classes] logits, got rank \{logits.rank()}",
        )
      }
      // `classes` doubles as "have we seen a batch yet" (0 = no). The first batch
      // fixes the width for the whole table; a later batch that disagrees would
      // otherwise reinterpret every pair already collected against a cell grid that
      // did not exist when they were made. Measured before this check existed
      // (S187): a forward returning [2, 2] then [2, 3] produced a 3-class table for
      // four samples where the first two only ever had two logits — `classes()` said
      // 3 and nothing raised.
      let width = logits.shape[1]
      if classes != 0 && width != classes {
        raise @core.ShapeMismatch(
          "confusion_matrix class count changed between batches: \{classes} then \{width}",
        )
      }
      classes = width
      let predicted = row_argmax(logits)
      for i, index in predicted {
        pairs.push((whole_class(ys.data[i], "confusion_matrix"), index))
      }
    }
    if classes == 0 {
      raise @core.InvalidArgument("confusion_matrix visited no samples")
    }
    let cells = Array::make(classes * classes, 0)
    for pair in pairs {
      let truth = pair.0
      let predicted = pair.1
      if truth < 0 || truth >= classes {
        raise @core.IndexOutOfBounds(
          "target class \{truth} outside [0, \{classes})",
        )
      }
      // No bounds check on `predicted`: `row_argmax` returns an index into
      // `logits.shape[1]`, and the batch-consistency check above makes that equal to
      // `classes`. A check here would be a second guard on one quantity, which is
      // exactly what S182–S185 spent four releases removing.
      let at = truth * classes + predicted
      cells[at] = cells[at] + 1
    }
    { classes, cells, }
  }
  @core.no_grad(body)
}
