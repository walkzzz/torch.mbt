///|
/// Is key `j` visible to query `i`? `keep` is empty when the caller passed no
/// mask (an empty array stands in for `None` so the reference stays a plain
/// loop); otherwise its entry `i * s + j` is non-zero for a kept key.
fn ref_visible(
  causal : Bool,
  keep : Array[Double],
  i : Int32,
  j : Int32,
  s : Int32,
) -> Bool {
  if causal && j > i {
    return false
  }
  if keep.length() == 0 {
    return true
  }
  keep[i * s + j] != 0.0
}

///|
/// Reference for a single `[1, 1, T, Dh]` slice: build the masked score matrix
/// by hand, take the library softmax of it, then the manual row-by-row matvec.
/// Only the slicing / causal / mask plumbing is under test — the softmax kernel
/// it leans on has its own tests — and computing the expected output this way
/// keeps the 4-D entry point from being compared against itself.
fn ref_attention_slice(
  q : Array[Double],
  k : Array[Double],
  v : Array[Double],
  t : Int32,
  s : Int32,
  dh : Int32,
  dv : Int32,
  causal : Bool,
  keep : Array[Double],
) -> Array[Double] raise @core.TorchError {
  let scale = 1.0 / dh.to_double().sqrt()
  let scores = Array::make(t * s, 0.0)
  for i in 0..<t {
    for j in 0..<s {
      let mut acc = 0.0
      for d in 0..<dh {
        acc = acc + q[i * dh + d] * k[j * dh + d]
      }
      let visible = ref_visible(causal, keep, i, j, s)
      scores[i * s + j] = if visible { acc * scale } else { -1.0e30 }
    }
  }
  let probs = softmax(@tensor.Tensor::from_data(scores, [t, s]), dim=-1)
  let out = Array::make(t * dv, 0.0)
  for i in 0..<t {
    for d in 0..<dv {
      let mut acc = 0.0
      for j in 0..<s {
        acc = acc + probs.data[i * s + j] * v[j * dv + d]
      }
      out[i * dv + d] = acc
    }
  }
  out
}

///|
test "4-D attention matches the hand-built masked softmax, and causal changes it" {
  // One batch, one head, three rows, head-dim 2, value-dim 2. The values are
  // deliberately distinguishable so a row that attends to the wrong keys lands
  // on a different number rather than on a nearby one.
  let qd = [1.0, 0.0, 0.5, 1.0, -1.0, 0.25]
  let kd = [1.0, 0.0, 0.0, 1.0, -0.5, 0.5]
  let vd = [10.0, 1.0, 20.0, 2.0, 30.0, 3.0]
  let q = @tensor.Tensor::from_data(qd, [1, 1, 3, 2])
  let k = @tensor.Tensor::from_data(kd, [1, 1, 3, 2])
  let v = @tensor.Tensor::from_data(vd, [1, 1, 3, 2])
  let causal = scaled_dot_product_attention_4d(q, k, v, causal=true)
  assert_true(causal.shape[0] == 1)
  assert_true(causal.shape[1] == 1)
  assert_true(causal.shape[2] == 3)
  assert_true(causal.shape[3] == 2)
  let want = ref_attention_slice(qd, kd, vd, 3, 3, 2, 2, true, [])
  for i in 0..<6 {
    assert_true(
      (causal.data[i] - want[i]).abs() < 1.0e-6,
      msg="causal output at position \{i} is \{causal.data[i]}, want \{want[i]}",
    )
  }
  // Control: with the flag ignored, row 0 would also see keys 1 and 2 and would
  // no longer return the value of key 0 — a big gap, not a tolerance question.
  let plain = scaled_dot_product_attention_4d(q, k, v)
  assert_true((plain.data[0] - 10.0).abs() > 1.0)
  assert_true((causal.data[0] - 10.0).abs() < 1.0e-6)
}

///|
test "4-D attention reads a BOOL mask as keep, not as fill" {
  // Head-dim 2, three keys, one row. Keys 0 and 2 score differently, so the
  // average over the two kept keys is not any single value; the blocked key's
  // value (999) would be the whole answer under inverted polarity.
  let q = @tensor.Tensor::from_data([2.0, 0.0], [1, 1, 1, 2])
  let k = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1, 1, 3, 2])
  let v = @tensor.Tensor::from_data([10.0, 999.0, 30.0], [1, 1, 3, 1])
  let mask = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0],
    [1, 3],
    dtype=@core.BOOL,
  )
  let out = scaled_dot_product_attention_4d(q, k, v, mask~)
  let want = ref_attention_slice(
    [2.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [10.0, 999.0, 30.0],
    1,
    3,
    2,
    1,
    false,
    [1.0, 0.0, 1.0],
  )
  assert_true(
    (out.data[0] - want[0]).abs() < 1.0e-6,
    msg="masked attention is \{out.data[0]}, want \{want[0]}",
  )
  assert_true((out.data[0] - 999.0).abs() > 100.0)
}

///|
test "4-D attention: one mask per head agrees with one mask per batch" {
  // The per-head path indexes the flattened `B * H` axis with `i / heads` and
  // `i % heads`; getting either wrong silently attends with the neighbouring
  // head's mask. Replicating a `[T, S]` mask across all heads must produce the
  // same numbers as passing the `[B, H, T, S]` form.
  let qd = [0.5, 1.0, -1.0, 0.25, 1.0, 1.0, 0.5, -0.5]
  let kd = [1.0, 0.0, 0.0, 1.0, 0.5, -0.5, -1.0, 1.0]
  let vd = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  let q = @tensor.Tensor::from_data(qd, [1, 2, 2, 2])
  let k = @tensor.Tensor::from_data(kd, [1, 2, 2, 2])
  let v = @tensor.Tensor::from_data(vd, [1, 2, 2, 2])
  let shared = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 1.0],
    [2, 2],
    dtype=@core.BOOL,
  )
  let per_head = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
    [1, 2, 2, 2],
    dtype=@core.BOOL,
  )
  let a = scaled_dot_product_attention_4d(q, k, v, mask=shared)
  let b = scaled_dot_product_attention_4d(q, k, v, mask=per_head)
  for i in 0..<8 {
    assert_true(
      (a.data[i] - b.data[i]).abs() < 1.0e-12,
      msg="shared and per-head masks differ at \{i}: \{a.data[i]} vs \{b.data[i]}",
    )
  }
}

///|
test "4-D attention conjoins causal with a BOOL mask, and they can empty a row" {
  // An all-ones mask must be the identity on top of causal: the combined block
  // is a conjunction, and the `causal` half of it lives in a different function
  // from the `causal`-only path, so this is the only test that can see the
  // difference between "causal block built here" and "causal block forgotten".
  let qd = [1.0, 0.0, 0.5, 1.0, -1.0, 0.25]
  let kd = [1.0, 0.0, 0.0, 1.0, -0.5, 0.5]
  let vd = [10.0, 1.0, 20.0, 2.0, 30.0, 3.0]
  let q = @tensor.Tensor::from_data(qd, [1, 1, 3, 2])
  let k = @tensor.Tensor::from_data(kd, [1, 1, 3, 2])
  let v = @tensor.Tensor::from_data(vd, [1, 1, 3, 2])
  let keep_all = @tensor.Tensor::from_data(
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [3, 3],
    dtype=@core.BOOL,
  )
  let only_causal = scaled_dot_product_attention_4d(q, k, v, causal=true)
  let both = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=keep_all,
    causal=true,
  )
  for i in 0..<6 {
    assert_true(
      (only_causal.data[i] - both.data[i]).abs() < 1.0e-9,
      msg="an all-ones mask changed the causal output at \{i}: \{only_causal.data[i]} vs \{both.data[i]}",
    )
  }
  // Each source alone leaves row 1 a key: causal keeps keys 0 and 1, and this
  // mask keeps key 2. Together the row is empty, and that has to be refused
  // rather than answered with the uniform distribution softmax would produce.
  let drop_key0 = @tensor.Tensor::from_data(
    [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    [3, 3],
    dtype=@core.BOOL,
  )
  let emptied = try {
    ignore(
      scaled_dot_product_attention_4d(q, k, v, mask=drop_key0, causal=true),
    )
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(emptied, "attention mask leaves query row 1 with no key")
}

///|
test "4-D attention refuses a query row that keeps no key" {
  let q = @tensor.Tensor::from_data([1.0, 0.0, 2.0, 0.0, 3.0, 0.0], [1, 1, 3, 2])
  let k = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0], [1, 1, 2, 2])
  let v = @tensor.Tensor::from_data([1.0, 2.0], [1, 1, 2, 1])
  // T = 3 query rows over S = 2 keys: the third row has no visible key under
  // causal, and answering it would mean averaging values no mask kept.
  let too_long = try {
    ignore(scaled_dot_product_attention_4d(q, k, v, causal=true))
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(
    too_long, "causal attention with T = 3 query rows over S = 2 keys leaves row 2 with no key",
  )
  // A BOOL mask whose second row keeps nothing is refused too, and the message
  // names the row rather than the mask.
  let mask = @tensor.Tensor::from_data(
    [1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
    [3, 2],
    dtype=@core.BOOL,
  )
  let empty_row = try {
    ignore(scaled_dot_product_attention_4d(q, k, v, mask~))
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(empty_row, "attention mask leaves query row 1 with no key")
}

///|
test "4-D attention rejects a mask of the wrong rank or dtype" {
  let q = @tensor.Tensor::from_data([1.0, 0.0], [1, 1, 1, 2])
  let k = @tensor.Tensor::from_data([1.0, 0.0], [1, 1, 1, 2])
  let v = @tensor.Tensor::from_data([1.0], [1, 1, 1, 1])
  let rank3 = @tensor.ones([1, 1, 1])
  let rank_message = try {
    ignore(scaled_dot_product_attention_4d(q, k, v, mask=rank3))
    "no error"
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(
    rank_message, "attention mask must be [T, S] or [B, H, T, S], got rank 3",
  )
  let i32_mask = @tensor.Tensor::from_data([1.0], [1, 1], dtype=@core.I32)
  let dtype_message = try {
    ignore(scaled_dot_product_attention_4d(q, k, v, mask=i32_mask))
    "no error"
  } catch {
    @core.DTypeMismatch(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(
    dtype_message, "attention mask dtype i32 must be bool or the score dtype f32",
  )
}

///|
test "4-D attention gradient stops at the masked keys" {
  // One query row over three keys: under causal only key 0 is visible, so the
  // gradient of the two invisible value rows must be exactly zero while key 0's
  // rows take the gradient of the single visible path. Without the flag every
  // key's gradient is non-zero — that is the control that the block is real
  // rather than a row that happened to score zero.
  let q = @tensor.Tensor::from_data([1.0, 0.0], [1, 1, 1, 2])
  let k = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0, 0.5, 0.5], [1, 1, 3, 2])
  let causal_v = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [1, 1, 3, 2],
    requires_grad=true,
  )
  let loss = sum(scaled_dot_product_attention_4d(q, k, causal_v, causal=true))
  loss.backward()
  let g = match causal_v.grad {
    Some(g) => g
    None => abort("4-D attention did not produce a value gradient")
  }
  for i in 0..<2 {
    assert_true(g[i] > 0.0, msg="visible key 0 row \{i} took no gradient")
  }
  for i in 2..<6 {
    assert_true(
      g[i].abs() < 1.0e-12,
      msg="blocked key row position \{i} took gradient \{g[i]}",
    )
  }
  // Control: the same call without `causal` spreads the gradient over all three
  // keys, so the zeros above belong to the mask and not to the arithmetic.
  let plain_v = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [1, 1, 3, 2],
    requires_grad=true,
  )
  let plain_loss = sum(scaled_dot_product_attention_4d(q, k, plain_v))
  plain_loss.backward()
  let pg = match plain_v.grad {
    Some(g) => g
    None => abort("4-D attention did not produce a value gradient")
  }
  assert_true(pg[2] > 0.0)
  assert_true(pg[4] > 0.0)
}

///|
test "4-D attention answers an empty batch with an empty tensor" {
  let q = @tensor.zeros([0, 2, 3, 4])
  let k = @tensor.zeros([0, 2, 5, 4])
  let v = @tensor.zeros([0, 2, 5, 6])
  let out = scaled_dot_product_attention_4d(q, k, v, causal=true)
  assert_true(out.shape[0] == 0)
  assert_true(out.shape[1] == 2)
  assert_true(out.shape[2] == 3)
  assert_true(out.shape[3] == 6)
  assert_true(out.data.length() == 0)
}
