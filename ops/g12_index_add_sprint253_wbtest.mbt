///|
/// S253 / 0.1.407：`index_add` + `tril_mask` / `causal_mask`
///
/// 两条都来自下游 `moonmind` 的缺口清单（`moonmind-开发进展与上游缺口-0.1.405.md`）：
///
///   ① `index_add(dim=0)` 卡住 MoE 真稀疏。已有的 `scatter_add` 是**逐元素末轴**
///   下标 + 同形状要求，表达不出「按行累加」：`scatter_add([2,3], idx=[0,1],
///   src=[2,3])` 直接 `needs 6 indices, got 2`。没有它只能「E 个专家全算 + 权重
///   置零」，数值等价、代价 E 倍；
///
///   ③ `tril` / `causal_mask` 每个 LLM 都要，而现在每次手工造 `[T,S]` 掩码再广播。
///
/// 判据的重点各不同：`index_add` 要看「重复下标累加」「跨轴累加」「反向两条腿」，
/// 掩码则只需比一行格子和它的 `offset` 语义——掩码错的时候形状永远合法。

///|
test "s253 index_add accumulates repeated rows instead of overwriting" {
  // Two of three blocks land on row 0. An implementation that assigns instead of
  // adding passes the single-block case and silently loses one contribution
  // here -- and MoE's whole point is that one expert takes several tokens.
  let t = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [3], dtype=@core.F64)
  let src = @tensor.Tensor::from_data([1.0, 2.0, 4.0], [3], dtype=@core.F64)
  let out = index_add(t, 0, [0, 0, 2], src)
  assert_eq(out.shape, [3])
  assert_eq(out.data[0], 3.0)
  assert_eq(out.data[1], 0.0)
  assert_eq(out.data[2], 4.0)
  // The left operand is untouched: `index_add` is not `index_add_`.
  assert_eq(t.data[0], 0.0)
}

///|
test "s253 index_add scatters rows of a 2-D source along axis 0" {
  // The MoE shape: `src` is `[n_tokens, D]`, `index` says which expert-row each
  // token's output belongs to.
  let t = @tensor.zeros([3, 2], dtype=@core.F64)
  let src = @tensor.Tensor::from_data(
    [1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
    [3, 2],
    dtype=@core.F64,
  )
  let out = index_add(t, 0, [2, 0, 2], src)
  assert_eq(out.shape, [3, 2])
  assert_eq(out.data[0], 2.0)
  assert_eq(out.data[1], 20.0)
  assert_eq(out.data[2], 0.0)
  assert_eq(out.data[3], 0.0)
  assert_eq(out.data[4], 4.0)
  assert_eq(out.data[5], 40.0)
}

///|
test "s253 index_add works along a middle axis" {
  // dim = 1 on `[2, 3, 2]`: `src` is `[2, 2, 2]` (two blocks of the middle axis).
  // An implementation that hardcodes the last axis passes dim = 0 and fails here.
  let t = @tensor.zeros([2, 3, 2], dtype=@core.F64)
  let src = @tensor.Tensor::from_data(
    [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
    [2, 2, 2],
    dtype=@core.F64,
  )
  let out = index_add(t, 1, [2, 0], src)
  assert_eq(out.shape, [2, 3, 2])
  // batch 0: row 2 <- [1,1], row 0 <- [2,2]
  assert_eq(out.data[0], 2.0)
  assert_eq(out.data[1], 2.0)
  assert_eq(out.data[4], 1.0)
  assert_eq(out.data[5], 1.0)
  // batch 1: row 2 <- [3,3], row 0 <- [4,4]
  assert_eq(out.data[6], 4.0)
  assert_eq(out.data[7], 4.0)
  assert_eq(out.data[10], 3.0)
  assert_eq(out.data[11], 3.0)
}

///|
test "s253 index_add resolves negative indices the way Python does" {
  let t = @tensor.zeros([3], dtype=@core.F64)
  let src = @tensor.Tensor::from_data([5.0], [1], dtype=@core.F64)
  let out = index_add(t, 0, [-1], src)
  assert_eq(out.data[2], 5.0)
  // One past the end is refused, and the message quotes the index the caller
  // wrote, not the resolved one.
  let refused = try {
    ignore(index_add(t, 0, [-4], src))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(refused, "index_add index -4 is out of range for axis 0 of size 3")
}

///|
test "s253 index_add carries gradients to both operands" {
  let t = @tensor.zeros([3, 2], dtype=@core.F64, requires_grad=true)
  let src = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let out = index_add(t, 0, [1, 1], src)
  out.backward_with(@tensor.ones([3, 2], dtype=@core.F64))
  // d_t is the incoming gradient: every row receives it once.
  let gt : Array[Double] = match t.grad {
    Some(g) => g.copy()
    None => fail("index_add left no gradient on t")
  }
  for i in 0..<6 {
    assert_eq(gt[i], 1.0)
  }
  // d_src[k] is the gradient at the row index[k] points to, i.e. row 1 twice.
  let gs : Array[Double] = match src.grad {
    Some(g) => g.copy()
    None => fail("index_add left no gradient on src")
  }
  assert_eq(gs[0], 1.0)
  assert_eq(gs[1], 1.0)
  assert_eq(gs[2], 1.0)
  assert_eq(gs[3], 1.0)
  // Same shape as `t`, so an implementation that forgets to send `g` to `t`
  // would still pass the `src` half -- the two halves are checked separately.
  assert_eq(gt.length(), 6)
}

///|
test "s253 index_add refuses a source block count that disagrees with the index" {
  let t = @tensor.zeros([3], dtype=@core.F64)
  let src = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F64)
  let refused = try {
    ignore(index_add(t, 0, [0], src))
    ""
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "unexpected"
  }
  assert_eq(refused, "index_add needs 1 source blocks on axis 0, got 2")
  let rank = try {
    ignore(index_add(t, 0, [0], @tensor.zeros([1, 1], dtype=@core.F64)))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(rank, "index_add expects src to have rank 1, got 2")
}

///|
test "s253 tril_mask marks the lower triangle in BOOL" {
  let t = @tensor.zeros([3, 3], dtype=@core.F64)
  let m = tril_mask(t)
  assert_true(m.dtype == @core.BOOL)
  assert_eq(m.shape, [3, 3])
  // Row 0 keeps column 0 only; row 2 keeps all three.
  assert_eq(m.data[0], 1.0)
  assert_eq(m.data[1], 0.0)
  assert_eq(m.data[2], 0.0)
  assert_eq(m.data[6], 1.0)
  assert_eq(m.data[8], 1.0)
  // A diagonal offset shifts the edge.
  let shifted = tril_mask(t, diagonal=1)
  assert_eq(shifted.data[1], 1.0)
  assert_eq(shifted.data[2], 0.0)
  // Batched: the rule applies to the last two axes, batch stays independent.
  let batched = tril_mask(@tensor.zeros([2, 2, 2], dtype=@core.F64))
  assert_eq(batched.shape, [2, 2, 2])
  assert_eq(batched.data[0], 1.0)
  assert_eq(batched.data[1], 0.0)
  assert_eq(batched.data[4], 1.0)
  assert_eq(batched.data[5], 0.0)
  // rank < 2 is refused: there is no triangle to speak of.
  let refused = try {
    ignore(tril_mask(@tensor.zeros([3], dtype=@core.F64)))
    ""
  } catch {
    @core.InvalidArgument(m2) => m2
    _ => "unexpected"
  }
  assert_eq(refused, "tril_mask needs at least two axes")
}

///|
test "s253 causal_mask handles T != S and a left offset" {
  // Incremental decode: one query row, past + 1 key columns, all visible.
  let m = causal_mask(1, 3, offset=2)
  assert_eq(m.shape, [1, 3])
  assert_true(m.dtype == @core.BOOL)
  for j in 0..<3 {
    assert_eq(m.data[j], 1.0)
  }
  // Without the offset the same single row sees only column 0.
  let strict = causal_mask(1, 3)
  assert_eq(strict.data[0], 1.0)
  assert_eq(strict.data[1], 0.0)
  assert_eq(strict.data[2], 0.0)
  // Square: exactly the lower triangle, i.e. `tril_mask`'s answer.
  let square = causal_mask(3, 3)
  let tril = tril_mask(@tensor.zeros([3, 3], dtype=@core.F64))
  for i in 0..<9 {
    assert_eq(square.data[i], tril.data[i])
  }
  // A zero length is a real shape — an empty query batch, or a prefix that has
  // seen no key yet — so it yields an empty mask of that shape. A negative
  // length is still a caller bug and is refused.
  let empty = causal_mask(0, 3)
  assert_eq(empty.shape, [0, 3])
  assert_eq(empty.data.length(), 0)
  let no_keys = causal_mask(2, 0)
  assert_eq(no_keys.shape, [2, 0])
  assert_eq(no_keys.data.length(), 0)
  let refused = try {
    ignore(causal_mask(3, -1))
    ""
  } catch {
    @core.InvalidArgument(msg) => msg
    _ => "unexpected"
  }
  assert_eq(refused, "causal_mask needs non-negative lengths, got 3 and -1")
}

///|
test "s253 causal_mask composes with select on a BOOL mask" {
  // The point of returning BOOL: it plugs into the mask consumers directly,
  // without a cast. `select` keeps the mask side where it is non-zero, so this
  // is "allowed logits stay, refuted ones become -1" in one call.
  let logits = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    dtype=@core.F64,
  )
  let allowed = causal_mask(2, 3, offset=1)
  let blocked = @tensor.Tensor::from_data([-1.0], [1], dtype=@core.F64)
  let filled = select(allowed, logits, blocked)
  assert_eq(filled.data[0], 1.0)
  assert_eq(filled.data[1], 2.0)
  assert_eq(filled.data[2], -1.0)
  assert_eq(filled.data[3], 4.0)
  assert_eq(filled.data[4], 5.0)
  assert_eq(filled.data[5], 6.0)
}
