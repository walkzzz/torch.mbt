///|
/// The smoke test for the public surface: five stages, each asserting the number
/// `docs/usage.md` prints next to it. If a refactor changes any of these, the
/// guide is wrong in the same commit.

///|
test "quickstart runs every stage and agrees with itself" {
  let r = quickstart()
  // Stage 1: 1 + 2 + 3 + 4.
  inspect(r.tensor_sum, content="10")
  // Stage 2: d(x*x)/dx at x = 3.
  inspect(r.dz_dx, content="6")
  // Stage 3: one SGD step on a real loss.
  inspect(r.loss_after < r.loss_before, content="true")
  // Stage 4: graph path vs eager path.
  inspect(r.graph_matches_eager, content="true")
  // Stage 5: bundle round trip.
  inspect(r.bundle_identical, content="true")
  inspect(r.bundle_length > 0, content="true")
}

///|
test "quickstart is deterministic" {
  let a = quickstart()
  let b = quickstart()
  inspect(a.loss_before == b.loss_before, content="true")
  inspect(a.loss_after == b.loss_after, content="true")
  inspect(a.bundle_length == b.bundle_length, content="true")
}
