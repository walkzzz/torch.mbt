///|
/// S176: `ReduceLROnPlateau`'s four counters had the same half range check as the
/// optimizer's `steps` (0.1.330) and the training document's `step` / `epoch`
/// (0.1.331) — `x < 0.0`, which refuses the one input `to_int()` does not mangle
/// and accepts the two it does:
///
/// ```
/// seen          = 1e999  -> accepted, to_int() = 2147483647
/// bad           = 3e9    -> accepted, to_int() = 2147483647
/// cooldown_left = 1e999  -> accepted, to_int() = 2147483647
/// reductions    = 3e9    -> accepted, to_int() = 2147483647
/// ```
///
/// `bad` above `patience` is true forever, so a resumed run cut the rate on the
/// first worse epoch and kept cutting to `min_lr`; a saturated `cooldown_left`
/// or `reductions` did the reverse and stopped reduction for good.
///
/// The predicate now lives in `core` as `count_fits_int32`, so the fourth reader
/// has something to call rather than a comment to remember. Negatives keep their
/// own sentence and their own error type: a negative counter is a document that
/// was edited, while an out-of-range one is the shape that used to slip through.
fn s176_schedule() -> ReduceLROnPlateau raise @core.TorchError {
  ReduceLROnPlateau::new(1.0, factor=0.5, patience=2)
}

///|
fn s176_with(key : String, value : String) -> String raise @core.TorchError {
  s176_schedule()
  .state_json()
  .replace(old="\"" + key + "\":0,", new="\"" + key + "\":" + value + ",")
  .replace(old="\"" + key + "\":0}", new="\"" + key + "\":" + value + "}")
}

///|
fn s176_load(key : String, value : String) -> String raise @core.TorchError {
  let doc = s176_with(key, value)
  let restored = s176_schedule()
  optim_error(() => restored.load_state_json(doc))
}

///|
test "every plateau counter refuses a value to_int would saturate" {
  for key in ["seen", "bad", "cooldown_left", "reductions"] {
    let inf = s176_load(key, "1e999")
    assert_true(inf == "plateau state records " + key + "=Infinity")
    let big = s176_load(key, "3e9")
    assert_true(big == "plateau state records " + key + "=3000000000")
  }
}

///|
/// The bound is inclusive: `2147483647` is what an `Int32` holds, and a real run
/// can legitimately reach it (a counter that large is odd, not impossible).
test "the largest Int32 is still a legal counter" {
  for key in ["seen", "bad", "cooldown_left", "reductions"] {
    let r = s176_load(key, "2147483647")
    assert_true(r == "no error")
  }
}

///|
/// Negatives keep the sentence and the type they had since 0.1.32 — the new
/// check was added beside that refusal, not in place of it.
test "a negative plateau counter still reports itself the old way" {
  let doc = s176_with("bad", "-1")
  let restored = s176_schedule()
  let message = try {
    restored.load_state_json(doc)
    "no error"
  } catch {
    @core.IoError(m) => "IoError: " + m
    _ => "other error"
  }
  assert_true(message == "IoError: plateau state records a negative counter")
}
