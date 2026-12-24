///|
/// S84: `EarlyStopping::new` checks `min_delta < 0.0`, which is false for `NaN`,
/// so a `NaN` tolerance was accepted and then compared with `>` on every update --
/// `loss > best + NaN` is false, so the stopper would never fire and never say why.

///|
test "EarlyStopping refuses a NaN tolerance instead of never firing" {
  let msg = try {
    ignore(EarlyStopping::new(patience=2, min_delta=0.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: early stopping min_delta must not be negative, got NaN",
  )
}

///|
test "a zero tolerance is still legal, and the stopper still counts bad epochs" {
  let es = EarlyStopping::new(patience=2, min_delta=0.0)
  assert_true(!es.update(1.0))
  assert_true(!es.update(1.0))
  assert_true(es.update(1.0))
}
