///|
/// The tag written at the top of a serialized history. A reader that finds another
/// tag refuses the document instead of guessing which fields it can trust.
let history_format : String = "mtorch-history/1"

///|
/// Serializes the record so a curve can be kept next to the model it describes.
///
/// Rows are written with their epoch number even though the array order already
/// encodes it: a reader that only sees the rows can still tell a truncated file
/// from a complete one.
pub fn History::to_json_string(self : History) -> String {
  self.to_json().stringify()
}

///|
/// The curve as a JSON value, for embedding in a document that is being built.
///
/// `save` used to write this value out to a string and parse it straight back to
/// splice it into the training document: one serialization nobody reads and one
/// parse of a string this program just produced, plus a `catch` that could only
/// fire if the writer disagreed with the reader. Handing the value over skips
/// both, and the impossible branch goes with them.
pub fn History::to_json(self : History) -> @json.Json {
  let rows : Array[@json.Json] = []
  for row in self.rows {
    let obj : Map[String, @json.Json] = Map([])
    obj.set("epoch", @json.Json::number(row.epoch.to_double()))
    obj.set("loss", @json.Json::number(row.loss))
    if row.has_metric {
      obj.set("metric", @json.Json::number(row.metric))
    }
    rows.push(@json.Json::object(obj))
  }
  let doc : Map[String, @json.Json] = Map([])
  doc.set("format", @json.Json::string(history_format))
  doc.set("rows", @json.Json::array(rows))
  @json.Json::object(doc)
}

///|
fn history_row_number(
  obj : Map[String, @json.Json],
  key : String,
  index : Int32,
) -> Double raise @core.TorchError {
  if obj.get(key) is Some(@json.Json::Number(n, ..)) {
    if !finite(n) {
      raise @core.IoError("history row \{index} has a non-finite \{key}")
    }
    n
  } else {
    raise @core.IoError("history row \{index} has no numeric field \{key}")
  }
}

///|
/// Reads a record written by `to_json_string`.
///
/// The epoch numbers must be the row positions. A document whose rows skip or
/// repeat an epoch came from something other than this writer, and accepting it
/// would silently make `best_epoch` point at a row that is not that epoch.
pub fn History::from_json_string(
  payload : String,
) -> History raise @core.TorchError {
  let parsed = @json.parse(payload) catch {
    e => raise @core.IoError("invalid history json: \{e.to_string()}")
  }
  let obj = if parsed is Object(fields) {
    fields
  } else {
    raise @core.IoError("history must be a json object")
  }
  let tag = if obj.get("format") is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("history has no format tag")
  }
  if tag != history_format {
    raise @core.IoError("history format \{tag} is not \{history_format}")
  }
  let items = if obj.get("rows") is Some(@json.Json::Array(xs)) {
    xs
  } else {
    raise @core.IoError("history has no rows array")
  }
  let history = History::new()
  for i in 0..<items.length() {
    let row = if items[i] is Object(fields) {
      fields
    } else {
      raise @core.IoError("history row \{i} is not an object")
    }
    let epoch = history_row_number(row, "epoch", i)
    if epoch != i.to_double() {
      raise @core.IoError(
        "history row \{i} claims epoch \{epoch}, expected \{i}",
      )
    }
    let loss = history_row_number(row, "loss", i)
    let metric = if row.get("metric") is Some(@json.Json::Number(m, ..)) {
      if !finite(m) {
        raise @core.IoError("history row \{i} has a non-finite metric")
      }
      Some(m)
    } else if row.get("metric") is Some(_) {
      raise @core.IoError("history row \{i} has a non-numeric metric")
    } else {
      None
    }
    ignore(history.append(loss~, metric?))
  }
  history
}

///|
test "a record round trips with and without metrics" {
  let history = History::new()
  ignore(history.append(loss=2.0, metric=0.5))
  ignore(history.append(loss=1.5))
  ignore(history.append(loss=1.25, metric=1.0))
  let payload = history.to_json_string()
  let restored = History::from_json_string(payload)
  assert_eq(restored.length(), 3)
  assert_true(restored.loss_at(1) == 1.5)
  assert_true(restored.metric_at(0).unwrap() == 0.5)
  assert_true(restored.metric_at(1) is None)
  assert_eq(restored.to_csv(), history.to_csv())
  // The derivation survives the trip, not just the numbers.
  assert_eq(restored.best_index().unwrap(), 2)
  assert_eq(restored.improvements(), 3)
}

///|
test "a tampered document is refused, not repaired" {
  let history = History::new()
  ignore(history.append(loss=1.0))
  let other_format = history
    .to_json_string()
    .replace(old="mtorch-history/1", new="mtorch-history/2")
  let wrong_tag = try {
    ignore(History::from_json_string(other_format))
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(wrong_tag)
  // A gap in the epoch numbers means the rows are not a curve.
  let gapped = "{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":1,\"loss\":1.0}]}"
  let skipped = try {
    ignore(History::from_json_string(gapped))
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(skipped)
  let bad_metric = "{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":0,\"loss\":1.0,\"metric\":\"high\"}]}"
  let wrong_metric_type = try {
    ignore(History::from_json_string(bad_metric))
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(wrong_metric_type)
}

///|
test "an empty record still writes a readable document" {
  let history = History::new()
  let restored = History::from_json_string(history.to_json_string())
  assert_true(restored.is_empty())
  assert_true(restored.best_loss() is None)
  assert_eq(restored.to_csv(), "epoch,loss,metric")
}
