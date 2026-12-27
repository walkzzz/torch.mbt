///|
/// S220: `scatter_add`'s index guard is `idx < 0 || idx >= last`, and only the
/// wide side of the upper bound was ever exercised.
///
/// Mutation found it: `idx >= last` → `idx > last` survived the whole suite.
/// The existing refusal test passes `5` against `last = 3` — comfortably
/// outside — so it proves *some* rejection happens, not that the boundary is the
/// boundary. `idx == last` is the one value where the two differ, and it is the
/// dangerous one: the write index becomes `row * last + last`, which is the
/// **first element of the next row**. Every row check passes, no exception is
/// raised, and one row's update silently lands in another row.
///
/// So this pins the guard from three sides:
///
/// 1. `idx == last` is refused, and the message names the offending index and
///    the legal half-open range — a widening guard would quietly succeed here;
/// 2. `idx == -1` is refused the same way;
/// 3. `idx == last - 1` is **legal** and lands in the last column of every row —
///    a narrowing guard (`>= last - 1`) would refuse the largest legal index,
///    and the row placement also pins the `row * last + idx` arithmetic.

///|
test "scatter_add refuses idx == last (the boundary, not just far outside)" {
  let base = @tensor.zeros([2, 3])
  let src = @tensor.ones([2, 3])
  let at_bound = try {
    ignore(scatter_add(base, [2, 2, 2, 3, 2, 2], src))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    at_bound, "IndexOutOfBounds: scatter_add index 3 at 3 outside [0, 3)",
  )
  let negative = try {
    ignore(scatter_add(base, [-1, 2, 2, 2, 2, 2], src))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    negative, "IndexOutOfBounds: scatter_add index -1 at 0 outside [0, 3)",
  )
  // The refusals must not have written anything: both inputs are untouched.
  assert_eq(base.data, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
  assert_eq(src.data, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
}

///|
test "scatter_add accepts idx == last - 1 and keeps each row to itself" {
  let base = @tensor.zeros([2, 3])
  let src = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  // Every element of both rows targets the last legal column, index 2.
  let out = scatter_add(base, [2, 2, 2, 2, 2, 2], src)
  // Row 0: 1 + 2 + 3 = 6 in column 2; row 1: 4 + 5 + 6 = 15.
  // If the stride were off by one, these sums would land in column 0 of the
  // next row instead — which is exactly the `idx > last` failure mode.
  assert_eq(out.data, [0.0, 0.0, 6.0, 0.0, 0.0, 15.0])
  // The largest legal index is included, so index 2 must not be refused.
  assert_eq(out.shape, [2, 3])
}
