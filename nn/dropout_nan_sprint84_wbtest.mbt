///|
/// S84: the same shape S83 fixed in the optimizer package, in the four places
/// that were left out -- `Dropout::new`'s probability.  `p < 0.0 || p >= 1.0`
/// is false on both sides for `NaN`, so `Dropout::new(0.0 / 0.0)` built a layer
/// whose mask comparison is `rand >= NaN`, which is false for every sample: the
/// layer silently drops everything instead of refusing the probability.

///|
test "Dropout refuses a NaN probability instead of dropping everything" {
  let msg = try {
    ignore(Dropout::new(0.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "InvalidArgument: dropout probability must be in [0, 1)")
}

///|
test "the two ends of the interval still behave" {
  // 0.0 keeps everything, 1.0 is still outside: only the NaN hole is closed.
  ignore(Dropout::new(0.0))
  let msg = try {
    ignore(Dropout::new(1.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "InvalidArgument: dropout probability must be in [0, 1)")
}
