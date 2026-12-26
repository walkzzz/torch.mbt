///|
/// S177: `count_fits_int32` was itself incomplete for one release.
///
/// It was written in 0.1.332 to hold the three counter readers to `0 <= x < 2^31`,
/// which closed the saturation hole. But `to_int()` truncates as well as
/// saturates, and a fractional value fits the range and is still not a count:
///
/// ```
/// "steps": 1.9  -> accepted, loaded as step 1
/// "seen":  2.7  -> accepted, loaded as seen 2
/// ```
///
/// The in-family precedent was already there — `nn/embed.mbt`, `nn/gather.mbt`
/// and `nn/loss.mbt` each guard an index with `raw != raw.floor()` before using
/// it. The counter readers now do the same through this one predicate.
///
/// This table is the specification of the predicate, so the fourth reader does
/// not have to re-derive which shapes are refused.
test "the shapes a counter may and may not be" {
  // Legal: zero, one, and the largest value an Int32 holds (the bound is closed).
  assert_true(count_fits_int32(0.0))
  assert_true(count_fits_int32(1.0))
  assert_true(count_fits_int32(2147483647.0))
  // Above the limit: `to_int()` saturates to 2147483647.
  assert_true(!count_fits_int32(2147483648.0))
  assert_true(!count_fits_int32(3.0e9))
  assert_true(!count_fits_int32(1.0 / 0.0))
  // Fractional: `to_int()` truncates. `1.9` is the one that used to load as 1.
  assert_true(!count_fits_int32(1.9))
  assert_true(!count_fits_int32(0.5))
  // Negative, including the infinity that is below the limit.
  assert_true(!count_fits_int32(-1.0))
  assert_true(!count_fits_int32(-1.0 / 0.0))
  // Not a number: every comparison against it is false, so this must not slip
  // through as "not above the bound".
  assert_true(!count_fits_int32(0.0 / 0.0))
}
