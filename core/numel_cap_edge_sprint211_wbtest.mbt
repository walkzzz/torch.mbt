///|
/// S211: the cap is a boundary, not a threshold.
///
/// `numel` accumulates in `Int64` and stops growing once `n <= numel_limit`
/// fails, so `[2147483647, 2]` is refused with the *true* product: the first
/// axis lands exactly on the limit, the second one pushes past it.
///
/// Every shape in `numel_limit_sprint68_wbtest.mbt` overshoots by a whole axis
/// (`46341^2`, `65536^2`), which leaves that stopping compare unpinned. Mutation
/// found it: `<=` -> `<` on `core/shape.mbt` survives the entire suite. Under
/// that edit `[2147483647, 2]` stops accumulating at the limit, passes the
/// `n > numel_limit` refusal, and answers `2147483647` -- a legal-looking count
/// for a shape that needs twice that, which is the S68 wrong-buffer shape one
/// boundary over. Nothing in the library changes here; what changes is that the
/// suite can now tell the two compares apart.

///|
test "the limit itself is a legal element count" {
  // Exactly at the cap: no growth, no refusal. A `<` would still accept these,
  // so they are the control, not the witness.
  assert_eq(numel([2147483647]), 2147483647)
  assert_eq(numel([2147483647, 1]), 2147483647)
  assert_eq(numel([1, 2147483647]), 2147483647)
}

///|
test "a partial product that lands on the limit still has to grow" {
  let doubled = try {
    ignore(numel([2147483647, 2]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    doubled, "InvalidArgument: shape [2147483647, 2] needs 4294967294 elements, above the 2147483647 limit",
  )
  // Same product, the cap reached on the first axis and spent three axes later.
  let spread = try {
    ignore(numel([2147483647, 1, 1, 2]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    spread, "InvalidArgument: shape [2147483647, 1, 1, 2] needs 4294967294 elements, above the 2147483647 limit",
  )
}

///|
test "a zero axis keeps winning at the limit" {
  // Empty wins over the unbounded product, and it wins through the same
  // accumulator: `[2147483647, 2, 0]` must answer `0`, not a refusal.
  assert_eq(numel([2147483647, 2, 0]), 0)
  assert_eq(numel([2147483647, 0, 2]), 0)
}
