///|
/// S219: the accepted-letter range in `einsum` is a contract, and its four
/// corners were untested.
///
/// `einsum_is_label` admits `'A'..'Z'` and `'a'..'z'` — four comparisons, four
/// boundary characters. Mutation found it: turning any one of the four into a
/// strict comparison (`>= 65` → `> 65`, `<= 90` → `< 90`, and the same on the
/// lowercase pair) left the whole suite green, because every existing spec uses
/// interior letters. The failure mode is quiet in the worst way: a legal spec
/// built from `'A'`/`'Z'`/`'a'`/`'z'` gets rejected as "not an ASCII letter",
/// so a caller who names dimensions after the alphabet's ends cannot run at
/// all — and nothing in the suite says so.
///
/// So both sides are pinned here: the four corners must work, and the four
/// characters just outside the ranges must still be refused. Only the second
/// half would let the range silently *widen* (a permissive gate accepts '@' as
/// a label and then indexes by it); only the first half would let it narrow.

///|
test "einsum admits the four corner letters and matches the interior spelling" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let b = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 0.5, -1.0, 2.0, 3.0, 1.5, 0.25, 4.0, 1.0, -2.0],
    [3, 4],
  )
  let interior = einsum("ij,jk->ik", a, b)
  // Uppercase ends: 'A' (65) and 'Z' (90) in the contracted pair.
  let upper = einsum("AZ,Zq->Aq", a, b)
  assert_eq(upper.shape, interior.shape)
  for i in 0..<6 {
    assert_eq(upper.data[i], interior.data[i])
  }
  // Lowercase ends: 'a' (97) and 'z' (122), with 'z' on the output as well.
  let lower = einsum("za,aq->zq", a, b)
  assert_eq(lower.shape, interior.shape)
  for i in 0..<6 {
    assert_eq(lower.data[i], interior.data[i])
  }
  // Mixed case in one spec is legal too: labels are characters, not folded.
  let mixed = einsum("aZ,Zq->aq", a, b)
  for i in 0..<6 {
    assert_eq(mixed.data[i], interior.data[i])
  }
}

///|
test "einsum still refuses the four characters just outside the ranges" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  // '@' = 64 (just below 'A'), '[' = 91 (just above 'Z'),
  // '`' = 96 (just below 'a'), '{' = 123 (just above 'z').
  let cases : Array[(String, Char)] = [
    ("@j,jk->@k", '@'),
    ("[j,jk->[k", '['),
    ("`j,jk->`k", '`'),
    ("{j,jk->{k", '{'),
  ]
  for pair in cases {
    let (spec, ch) = pair
    let got = try {
      ignore(einsum(spec, a, b))
      ""
    } catch {
      e => e.to_str()
    }
    let want = StringBuilder()
    want.write_string("InvalidArgument: einsum label '")
    want.write_char(ch)
    want.write_string("' is not an ASCII letter")
    assert_eq(got, want.to_string())
  }
}
