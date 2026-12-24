///|
/// S84: `arange` checks `step <= 0.0`, which is false for `NaN`, so
/// `arange(0.0, 10.0, step = 0.0 / 0.0)` used to come back as an **empty**
/// tensor -- `ceil((10 - 0) / NaN)` is `NaN` and `NaN.to_int()` is `0`. The call
/// reports success and the caller gets a length-zero result, which is the one
/// answer that cannot be told apart from "the range happened to be empty".
///
/// This is the one place in the family where the symptom is not a `NaN` value
/// but a silently empty result, so the test pins the length as well as the
/// message: `step = 2.0` over `[0, 10)` must still be five elements.

///|
test "arange refuses a NaN step instead of returning an empty range" {
  let msg = try {
    ignore(arange(0.0, 10.0, step=0.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "InvalidArgument: arange step must be positive")
}

///|
test "a finite step still produces the range it always did" {
  let t = arange(0.0, 10.0, step=2.0)
  assert_eq(t.shape, [5])
  assert_eq(t.data[4], 8.0)
  // A zero-width range is still legal and still empty; only NaN is refused.
  assert_eq(arange(0.0, 0.0).shape, [0])
}
