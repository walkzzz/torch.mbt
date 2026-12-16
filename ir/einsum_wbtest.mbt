///|
/// `einsum` as a graph node.
///
/// The spec travels as character codes inside `attrs`, so the first thing worth
/// pinning is that the encoding decodes back to the exact string the kernel
/// expects: a spec that decodes one label off would still contract, just over
/// the wrong axis. The shape rule is checked separately because it runs before
/// any kernel does.

///|
test "spec survives the attribute encoding" {
  inspect(einsum_attrs("ij,jk->ik").length(), content="9")
  inspect(einsum_attrs("ij,jk->ik")[0], content="2")
  // The empty output side is legal: it means a full contraction to a scalar.
  for spec in ["ij,jk->ik", "bij,bjk->bik", "i,j->ij", "abc,cd->abd", "ij,ij->"] {
    let attrs = einsum_attrs(spec)
    inspect(einsum_spec(attrs), content=spec)
  }
}

///|
test "malformed specs are refused at encoding time" {
  let mut caught = 0
  for spec in ["ij,jk", "ij->ik", "i j,jk->ik", "ij,jk->ik->il", ",jk->jk"] {
    ignore(einsum_attrs(spec)) catch {
      _ => caught = caught + 1
    }
  }
  inspect(caught, content="5")
}

///|
test "graph contraction matches einsum and matmul" {
  let a = @tensor.randn([2, 3], seed=51)
  let b = @tensor.randn([3, 4], seed=52)
  let g = Graph::new(2)
  let node = g.add_node(Einsum, [0, 1], [2, 4], text="ij,jk->ik")
  g.set_outputs([node])
  let out = execute(g, [a, b])[0]
  assert_eq(out.shape, [2, 4])
  assert_true(same_values(out.data, @ops.einsum("ij,jk->ik", a, b).data))
  assert_true(same_values(out.data, @ops.matmul(a, b).data))
}

///|
test "batched contraction infers the right shape" {
  let attrs = einsum_attrs("bij,bjk->bik")
  assert_eq(Einsum.infer_shape([[2, 3, 4], [2, 4, 5]], attrs), [2, 3, 5])
  // Outer product keeps both labels and adds no axis.
  let outer = einsum_attrs("i,j->ij")
  assert_eq(Einsum.infer_shape([[3], [4]], outer), [3, 4])
  // Full contraction to a scalar produces no output labels at all.
  let scalar : Array[Int32] = []
  assert_eq(
    Einsum.infer_shape([[2, 3], [2, 3]], einsum_attrs("ij,ij->")),
    scalar,
  )
  // A label that only the first operand carries is reduced away.
  let reduce = einsum_attrs("ij,i->j")
  assert_eq(Einsum.infer_shape([[2, 3], [2]], reduce), [3])
}

///|
test "shape rule rejects mismatched and unreachable labels" {
  let mismatch = einsum_attrs("ij,jk->ik")
  let mut caught = 0
  // Second operand's leading dimension disagrees with the shared label.
  ignore(Einsum.infer_shape([[2, 3], [5, 4]], mismatch)) catch {
    @core.ShapeMismatch(_) => caught = caught + 1
    _ => ()
  }
  // Rank disagreement between spec and operand.
  ignore(Einsum.infer_shape([[2, 3], [4]], mismatch)) catch {
    @core.ShapeMismatch(_) => caught = caught + 1
    _ => ()
  }
  let bad_out = einsum_attrs("ij,jk->iz")
  ignore(Einsum.infer_shape([[2, 3], [3, 4]], bad_out)) catch {
    @core.InvalidArgument(_) => caught = caught + 1
    _ => ()
  }
  inspect(caught, content="3")
}

///|
test "contraction survives the document format" {
  let g = Graph::new(2)
  let node = g.add_node(Einsum, [0, 1], [2, 4], text="ij,jk->ik")
  g.set_outputs([node])
  let text = g.to_json_string(input_shapes=[[2, 3], [3, 4]])
  inspect(text.contains("\"einsum\""), content="true")
  let back = graph_from_json_string(text)
  // The spec travels as text now, so the numeric encoding is empty.
  inspect(back.node(2).attrs.length(), content="0")
  inspect(back.node(2).text(), content="ij,jk->ik")
  let a = @tensor.randn([2, 3], seed=53)
  let b = @tensor.randn([3, 4], seed=54)
  let left = execute(g, [a, b])[0]
  let right = execute(back, [a, b])[0]
  inspect(values_equal(left, right), content="true")
}
