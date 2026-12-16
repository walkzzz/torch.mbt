///|
/// An append-only record of the numbers a training loop produced per epoch.
///
/// The loop itself belongs to the caller, so the library cannot log on its own
/// behalf. What it can offer is a place to put the numbers that survives the
/// loop: rows are appended in call order and the row index equals the epoch
/// number, which makes "the epoch that had the best loss" a fact about the run
/// instead of something the caller has to re-derive from a printed log.
///
/// Losses and metrics must be finite. Recording a NaN would poison every later
/// comparison -- `best_index` would answer the wrong row and early stopping would
/// never fire again -- so a non-finite value is refused at the point it arrives
/// rather than silently kept.
pub struct History {
  rows : Array[EpochRow]
}

///|
pub struct EpochRow {
  epoch : Int32
  loss : Double
  metric : Double
  has_metric : Bool
}

///|
pub fn History::new() -> History {
  { rows: [], }
}

///|
/// Whether a value can take part in comparisons. Subtracting a value from itself
/// yields NaN for both NaN and the infinities, so one comparison covers all three
/// cases without naming a constant.
fn finite(x : Double) -> Bool {
  x - x == 0.0
}

///|
/// Appends one epoch and returns the epoch number it was given.
pub fn History::append(
  self : History,
  loss~ : Double,
  metric? : Double,
) -> Int32 raise @core.TorchError {
  if !finite(loss) {
    raise @core.InvalidArgument("history loss must be finite, got \{loss}")
  }
  let mut metric_value = 0.0
  let mut has_metric = false
  match metric {
    Some(m) => {
      if !finite(m) {
        raise @core.InvalidArgument("history metric must be finite, got \{m}")
      }
      metric_value = m
      has_metric = true
    }
    None => ()
  }
  let epoch = self.rows.length()
  self.rows.push({ epoch, loss, metric: metric_value, has_metric, })
  epoch
}

///|
pub fn History::length(self : History) -> Int32 {
  self.rows.length()
}

///|
pub fn History::is_empty(self : History) -> Bool {
  self.rows.is_empty()
}

///|
fn History::row(
  self : History,
  index : Int32,
) -> EpochRow raise @core.TorchError {
  if index < 0 || index >= self.length() {
    raise @core.InvalidArgument(
      "history index out of range: \{index} of \{self.length()} rows",
    )
  }
  self.rows[index]
}

///|
pub fn History::epoch_at(
  self : History,
  index : Int32,
) -> Int32 raise @core.TorchError {
  self.row(index).epoch
}

///|
pub fn History::loss_at(
  self : History,
  index : Int32,
) -> Double raise @core.TorchError {
  self.row(index).loss
}

///|
/// The metric recorded for an epoch, or `None` when that epoch was appended
/// without one. Out-of-range indices still raise: a missing metric and a missing
/// row are different mistakes.
pub fn History::metric_at(
  self : History,
  index : Int32,
) -> Double? raise @core.TorchError {
  let row = self.row(index)
  if row.has_metric {
    Some(row.metric)
  } else {
    None
  }
}

///|
pub fn History::last_loss(self : History) -> Double? {
  if self.rows.is_empty() {
    return None
  }
  Some(self.rows[self.rows.length() - 1].loss)
}

///|
pub fn History::last_metric(self : History) -> Double? {
  if self.rows.is_empty() {
    return None
  }
  let row = self.rows[self.rows.length() - 1]
  if row.has_metric {
    Some(row.metric)
  } else {
    None
  }
}

///|
/// The epoch with the lowest loss. Ties keep the earliest row, so the answer is
/// the epoch that first reached the best value rather than the last one to repeat
/// it.
pub fn History::best_index(self : History) -> Int32? {
  if self.rows.is_empty() {
    return None
  }
  let mut best = 0
  let mut best_loss = self.rows[0].loss
  let mut i = 1
  while i < self.rows.length() {
    if self.rows[i].loss < best_loss {
      best_loss = self.rows[i].loss
      best = i
    }
    i = i + 1
  }
  Some(best)
}

///|
pub fn History::best_loss(self : History) -> Double? {
  match self.best_index() {
    Some(i) => Some(self.rows[i].loss)
    None => None
  }
}

///|
pub fn History::best_epoch(self : History) -> Int32? {
  match self.best_index() {
    Some(i) => Some(self.rows[i].epoch)
    None => None
  }
}

///|
/// How many epochs set a new best. The first row counts, since it establishes the
/// baseline that every later row is measured against.
pub fn History::improvements(self : History) -> Int32 {
  if self.rows.is_empty() {
    return 0
  }
  let mut count = 1
  let mut best_loss = self.rows[0].loss
  let mut i = 1
  while i < self.rows.length() {
    if self.rows[i].loss < best_loss {
      best_loss = self.rows[i].loss
      count = count + 1
    }
    i = i + 1
  }
  count
}

///|
/// Mean loss over the trailing `k` epochs, or over all of them when fewer exist.
/// A non-positive window is refused rather than treated as "everything", because
/// a caller that computed zero almost certainly did not mean "the whole run".
pub fn History::window_mean_loss(
  self : History,
  k : Int32,
) -> Double? raise @core.TorchError {
  if k <= 0 {
    raise @core.InvalidArgument("history window must be positive, got \{k}")
  }
  let n = self.rows.length()
  if n == 0 {
    return None
  }
  let width = if k < n { k } else { n }
  let start = n - width
  let mut total = 0.0
  let mut i = start
  while i < n {
    total = total + self.rows[i].loss
    i = i + 1
  }
  Some(total / width.to_double())
}

///|
/// One row per line, `epoch,loss,metric`, with an empty third field for epochs
/// that carried no metric. The header is always present so an empty history still
/// produces a file a reader can parse.
pub fn History::to_csv(self : History) -> String {
  let lines : Array[String] = ["epoch,loss,metric"]
  for row in self.rows {
    let metric = if row.has_metric { row.metric.to_string() } else { "" }
    lines.push("\{row.epoch},\{row.loss.to_string()},\{metric}")
  }
  lines.join("\n")
}

///|
pub fn History::reset(self : History) -> Unit {
  self.rows.clear()
}
