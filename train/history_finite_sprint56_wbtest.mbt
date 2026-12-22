///|
/// S56: what the history reader does with the numbers JSON has no literal for.
///
/// `inf` and `nan` cannot be written in standard JSON, but they can be *reached*:
/// `1e999` is a well-formed number literal that overflows to infinity, so a
/// hand-written or hand-edited document can carry one without being a syntax
/// error. The reader refuses it and names the row and the column -- "history row 0
/// has a non-finite epoch" is actionable, "invalid history json" would send the
/// caller looking for a missing brace that is not missing.
///
/// The writer's own guard is the first line of defence (`append` refuses a
/// non-finite loss or metric outright), which is exactly why the reader's check
/// has to be fed from outside: it exists for documents this writer would not have
/// produced.

///|
test "an overflowing number is refused by column name, not as a parse error" {
  let loss = try {
    ignore(
      History::from_json_string(
        "{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":0,\"loss\":1e999}]}",
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(loss, "IoError: history row 0 has a non-finite loss")
  let metric = try {
    ignore(
      History::from_json_string(
        "{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":0,\"loss\":1.0,\"metric\":1e999}]}",
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(metric, "IoError: history row 0 has a non-finite metric")
  // The epoch column goes through the same helper, so it reports its own name --
  // and only after the row shape has been read, which is what keeps the message
  // pointing at a number rather than at the document.
  let epoch = try {
    ignore(
      History::from_json_string(
        "{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":1e999,\"loss\":1.0}]}",
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(epoch, "IoError: history row 0 has a non-finite epoch")
  // A literal `inf` is *not* a number literal: that one is a parse error, and the
  // two must stay distinguishable.
  let literal = try {
    ignore(
      History::from_json_string(
        "{\"format\":\"mtorch-history/1\",\"rows\":[{\"epoch\":0,\"loss\":inf}]}",
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(literal.has_prefix("IoError: invalid history json:"))
}

///|
test "the writer refuses a non-finite value before it can reach a document" {
  let loss = try {
    ignore(History::new().append(loss=1.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(loss, "InvalidArgument: history loss must be finite, got Infinity")
  let metric = try {
    ignore(History::new().append(loss=1.0, metric=1.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    metric, "InvalidArgument: history metric must be finite, got Infinity",
  )
  // A finite curve still round-trips, so the guards above reject the value and
  // not the curve.
  let ok = History::new()
  ignore(ok.append(loss=0.75, metric=0.5))
  ignore(ok.append(loss=0.25))
  let back = History::from_json_string(ok.to_json_string())
  assert_eq(back.length(), 2)
  assert_eq(back.loss_at(0), 0.75)
  assert_eq(back.metric_at(0).unwrap(), 0.5)
  assert_true(back.metric_at(1) is None)
}
