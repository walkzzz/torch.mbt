///|
/// S24: the einsum spec as a small language -- what it accepts, what it
/// refuses, and the shape it implies.
///
/// The spec is encoded into node attributes as three label groups, so the
/// reader (operator author) and the writer (graph reader) must agree. A spec
/// that encodes and decodes differently would produce a graph whose operator
/// and attributes disagree, which is worse than a rejection: it runs.

///|
fn spec_error(spec : String) -> String {
  try {
    ignore(einsum_attrs(spec))
    ""
  } catch {
    e => e.to_str()
  }
}

///|
test "a spec survives encode and decode unchanged" {
  for spec in ["ij,jk->ik", "ab,bc->ac", "ij,j->i", "abc,cd->abd"] {
    assert_eq(einsum_spec(einsum_attrs(spec)), spec)
  }
  // The encoding is three length-prefixed groups: 2 labels, 2 labels, 2
  // labels for "ij,jk->ik".
  assert_eq(einsum_attrs("ij,jk->ik").length(), 9)
  assert_eq(einsum_attrs("ij,jk->ik")[0], 2.0)
}

///|
test "the spec reader refuses each shape of malformed text" {
  assert_eq(
    spec_error("ij,jk->ik->i"),
    "InvalidArgument: einsum spec ij,jk->ik->i has two arrows",
  )
  assert_eq(
    spec_error("ij,,jk->ik"),
    "InvalidArgument: einsum spec ij,,jk->ik has a misplaced comma",
  )
  // A comma after the arrow is misplaced too: the output has no operands.
  assert_eq(
    spec_error("ij,jk->i,k"),
    "InvalidArgument: einsum spec ij,jk->i,k has a misplaced comma",
  )
  assert_eq(
    spec_error("i1,jk->ik"),
    "InvalidArgument: einsum spec i1,jk->ik holds a non-letter label",
  )
  assert_eq(
    spec_error("ij,jk"),
    "InvalidArgument: einsum spec ij,jk has no \"->\"",
  )
  assert_eq(
    spec_error(",->ik"),
    "InvalidArgument: einsum spec ,->ik needs two operands",
  )
}

///|
test "attrs that do not describe three groups are refused when decoded" {
  // No groups at all.
  assert_eq(
    try {
      ignore(einsum_spec([]))
      ""
    } catch {
      e => e.to_str()
    },
    "InvalidArgument: einsum attrs end before three label groups",
  )
  // First group claims two labels but only one follows.
  assert_eq(
    try {
      ignore(einsum_spec([2.0, 105.0]))
      ""
    } catch {
      e => e.to_str()
    },
    "InvalidArgument: einsum attrs declare 2 labels with 1 left",
  )
  // A group member that is not a letter.
  assert_eq(
    try {
      ignore(einsum_spec([1.0, 49.0, 1.0, 106.0, 1.0, 107.0]))
      ""
    } catch {
      e => e.to_str()
    },
    "InvalidArgument: einsum attrs hold a non-letter label code",
  )
  // Three valid groups plus one leftover value.
  assert_eq(
    try {
      ignore(einsum_spec([1.0, 105.0, 1.0, 106.0, 1.0, 107.0, 5.0]))
      ""
    } catch {
      e => e.to_str()
    },
    "InvalidArgument: einsum attrs carry trailing values",
  )
}

///|
test "shape inference names the rank, the label and the output mistakes" {
  let attrs = einsum_attrs("ij,jk->ik")
  // Ranks 2 and 2 are required; the second operand is a vector here.
  assert_eq(
    try {
      ignore(einsum_infer_shape(attrs, [2, 3], [3]))
      ""
    } catch {
      e => e.to_str()
    },
    "ShapeMismatch: einsum spec does not match operand ranks 2 and 1",
  )
  // The shared label j must agree.
  assert_eq(
    try {
      ignore(einsum_infer_shape(attrs, [2, 3], [4, 5]))
      ""
    } catch {
      e => e.to_str()
    },
    "ShapeMismatch: einsum label dimension disagreement: 3 vs 4",
  )
  assert_eq(einsum_infer_shape(attrs, [2, 3], [3, 5]), [2, 5])
  // A repeated label inside one operand is a diagonal, which is not supported.
  let diag = einsum_attrs("ii,i->i")
  assert_eq(
    try {
      ignore(einsum_infer_shape(diag, [3, 3], [3]))
      ""
    } catch {
      e => e.to_str()
    },
    "InvalidArgument: einsum operand repeats a label; diagonal form is not supported",
  )
}

///|
test "output labels must exist and must not repeat" {
  let unknown = einsum_attrs("ij,jk->iz")
  assert_eq(
    try {
      ignore(einsum_infer_shape(unknown, [2, 3], [3, 5]))
      ""
    } catch {
      e => e.to_str()
    },
    "InvalidArgument: einsum output names a label that neither operand carries",
  )
  let repeated = einsum_attrs("ij,jk->iik")
  assert_eq(
    try {
      ignore(einsum_infer_shape(repeated, [2, 3], [3, 5]))
      ""
    } catch {
      e => e.to_str()
    },
    "InvalidArgument: einsum output repeats a label",
  )
}
