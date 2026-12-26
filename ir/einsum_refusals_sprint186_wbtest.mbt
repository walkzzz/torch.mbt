///|
/// S186: `einsum_infer_shape` declares six refusals and `moon coverage analyze` found
/// two of its lines unreached — the diagonal-form branch and the `found = true` arm
/// of `label_in` that feeds it. Both are reachable from one spec, `"ij,jj->i"`: the
/// second operand repeats a label that the first already bound, which is a diagonal
/// and is not supported.
///
/// The other four are pinned here too, because "the sentence exists" and "somebody
/// checks it" are different claims, and only the second one survives a later edit.
fn s186_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.ShapeMismatch(m) => "ShapeMismatch: " + m
    _ => "other error"
  }
}

///|
fn s186_shape(spec : String, a : Array[Int32], b : Array[Int32]) -> String {
  s186_err(() => ignore(einsum_infer_shape(einsum_attrs(spec), a, b)))
}

///|
test "einsum refuses a diagonal in either operand" {
  // Second operand repeats a label the first already bound.
  assert_true(
    s186_shape("ij,jj->i", [2, 3], [3, 3]) ==
    "InvalidArgument: einsum operand repeats a label; diagonal form is not supported",
  )
  // First operand repeats it.
  assert_true(
    s186_shape("ii,j->j", [3, 3], [3]) ==
    "InvalidArgument: einsum operand repeats a label; diagonal form is not supported",
  )
}

///|
test "einsum refuses dimension disagreement before it refuses the diagonal" {
  // The dimension check runs first, so a mismatched repeat names the sizes.
  assert_true(
    s186_shape("ij,jj->i", [2, 3], [4, 4]) ==
    "ShapeMismatch: einsum label dimension disagreement: 3 vs 4",
  )
  assert_true(
    s186_shape("ij,jk->ik", [2, 3], [5, 4]) ==
    "ShapeMismatch: einsum label dimension disagreement: 3 vs 5",
  )
}

///|
test "einsum refuses an output label that no operand carries, and one that repeats" {
  assert_true(
    s186_shape("ij,jk->iz", [2, 3], [3, 4]) ==
    "InvalidArgument: einsum output names a label that neither operand carries",
  )
  assert_true(
    s186_shape("ij,jk->ii", [2, 3], [3, 4]) ==
    "InvalidArgument: einsum output repeats a label",
  )
  // A plain contraction still infers, so the six refusals above are about the spec
  // and not about inference being broken.
  assert_true(s186_shape("ij,jk->ik", [2, 3], [3, 4]) == "no error")
}
