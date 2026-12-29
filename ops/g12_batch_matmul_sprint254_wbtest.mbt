///|
/// S254 / 0.1.408：rank>2 的 `matmul` / `linear`，以及 `from_data_unchecked`
///
/// 下游 `moonmind` 缺口清单 ② ④：
///
///   ② `ops.matmul([2,2,2],[2,2])` 报 `matmul expects rank-2 tensors`，`nn.Linear`
///   内部 reshape 走同一个内核——批量吞吐只能靠调用方在自己的语言里循环切片，
///   实测等长批 4 只有 1.30×、ragged 1.18×；
///
///   ④ `Tensor::from_data` 会 raise，把「拿一段已知长度的常数建一张表」整条链都染上
///   `raise TorchError`；需要 `from_data_unchecked`。
///
/// 判据的重点：批量路径的每一批必须**逐批等于**对单批做 2-D `matmul` 的结果（否则
/// 「跑得通」只是形状对），以及反向的 `dB` 在 rank-2 广播时必须是**批次求和**。

///|
test "s254 batched matmul matches the per-slice 2-D result" {
  // Three batch slices, each compared against the rank-2 entry point. A batched
  // path that mixes strides between slices still returns the right shape, so the
  // check has to be per element.
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    [3, 2, 2],
    dtype=@core.F64,
  )
  let b = @tensor.Tensor::from_data(
    [
      1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 2.0, 2.0, 2.0,
      1.0, 1.0, 1.0,
    ],
    [3, 2, 3],
    dtype=@core.F64,
  )
  let out = matmul(a, b)
  assert_eq(out.shape, [3, 2, 3])
  for bi in 0..<3 {
    let asl = @tensor.Tensor::from_data(
      [
        a.data[bi * 4],
        a.data[bi * 4 + 1],
        a.data[bi * 4 + 2],
        a.data[bi * 4 + 3],
      ],
      [2, 2],
      dtype=@core.F64,
    )
    let bsl = @tensor.Tensor::from_data(
      [
        b.data[bi * 6],
        b.data[bi * 6 + 1],
        b.data[bi * 6 + 2],
        b.data[bi * 6 + 3],
        b.data[bi * 6 + 4],
        b.data[bi * 6 + 5],
      ],
      [2, 3],
      dtype=@core.F64,
    )
    let want = matmul(asl, bsl)
    for i in 0..<6 {
      assert_eq(out.data[bi * 6 + i], want.data[i])
    }
  }
}

///|
test "s254 a rank-2 operand is one matrix reused by every batch" {
  // `[3, 2, 2] @ [2, 3]`: the `x @ W` shape every projection needs. Each batch row
  // must be the same 2x3 weight applied to that batch's 2x2 matrix.
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    [3, 2, 2],
    dtype=@core.F64,
  )
  let w = @tensor.Tensor::from_data(
    [1.0, 0.0, 2.0, 0.0, 1.0, 1.0],
    [2, 3],
    dtype=@core.F64,
  )
  let out = matmul(a, w)
  assert_eq(out.shape, [3, 2, 3])
  // batch 0: [[1,2],[3,4]] @ w -> [[1,2,4],[3,4,10]]
  assert_eq(out.data[0], 1.0)
  assert_eq(out.data[1], 2.0)
  assert_eq(out.data[2], 4.0)
  assert_eq(out.data[3], 3.0)
  assert_eq(out.data[4], 4.0)
  assert_eq(out.data[5], 10.0)
  // batch 2 is [[9,10],[11,12]] @ w -> [[9,10,28],[11,12,34]]: catches a batched
  // path that reuses batch 0's `a` block.
  assert_eq(out.data[12], 9.0)
  assert_eq(out.data[13], 10.0)
  assert_eq(out.data[14], 28.0)
  assert_eq(out.data[15], 11.0)
  assert_eq(out.data[16], 12.0)
  assert_eq(out.data[17], 34.0)
}

///|
test "s254 batched matmul carries gradients to both operands" {
  // Loss = sum(out). Then dA[b][i][k] = sum_j B[b][k][j] and
  // dB[b][k][j] = sum_i A[b][i][k] -- both closed forms, no finite differences.
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    [2, 2, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0],
    [2, 2, 3],
    dtype=@core.F64,
    requires_grad=true,
  )
  let out = matmul(a, b)
  out.backward_with(@tensor.ones([2, 2, 3], dtype=@core.F64))
  let ga : Array[Double] = match a.grad {
    Some(g) => g.copy()
    None => fail("matmul left no gradient on a")
  }
  // batch 0 rows: B[0] rows sum to 2 and 3; batch 1: 1 and 3.
  assert_eq(ga[0], 2.0)
  assert_eq(ga[1], 3.0)
  assert_eq(ga[2], 2.0)
  assert_eq(ga[3], 3.0)
  assert_eq(ga[4], 1.0)
  assert_eq(ga[5], 3.0)
  assert_eq(ga[6], 1.0)
  assert_eq(ga[7], 3.0)
  let gb : Array[Double] = match b.grad {
    Some(g) => g.copy()
    None => fail("matmul left no gradient on b")
  }
  // batch 0: column 0 of A_b sums to 1+3=4, column 1 to 2+4=6.
  assert_eq(gb[0], 4.0)
  assert_eq(gb[1], 4.0)
  assert_eq(gb[2], 4.0)
  assert_eq(gb[3], 6.0)
  assert_eq(gb[4], 6.0)
  assert_eq(gb[5], 6.0)
  // batch 1: 5+7=12 and 6+8=14.
  assert_eq(gb[6], 12.0)
  assert_eq(gb[7], 12.0)
  assert_eq(gb[8], 12.0)
  assert_eq(gb[9], 14.0)
  assert_eq(gb[10], 14.0)
  assert_eq(gb[11], 14.0)
}

///|
test "s254 a broadcast weight sums its gradient over the batch" {
  // The subtle half of ②: with `[B, M, K] @ [K, N]`, `W` is one matrix, so `dW`
  // must be the SUM over batches. Taking only the last batch's contribution
  // passes every forward assertion here and silently trains on one batch.
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    [2, 2, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 0.0, 1.0, 0.0],
    [2, 3],
    dtype=@core.F64,
    requires_grad=true,
  )
  let out = matmul(a, w)
  out.backward_with(@tensor.ones([2, 2, 3], dtype=@core.F64))
  let gb : Array[Double] = match w.grad {
    Some(g) => g.copy()
    None => fail("matmul left no gradient on the broadcast weight")
  }
  // dW[k][j] = sum over batch and row of A[.][.][k]: column 0 = 1+3+5+7 = 16,
  // column 1 = 2+4+6+8 = 20.
  for j in 0..<3 {
    assert_eq(gb[j], 16.0)
    assert_eq(gb[3 + j], 20.0)
  }
  // dA[b][i][k] = sum_j W[k][j] = 6 for k=0, 1 for k=1.
  let ga : Array[Double] = match a.grad {
    Some(g) => g.copy()
    None => fail("matmul left no gradient on the batched operand")
  }
  for bi in 0..<2 {
    for i in 0..<2 {
      assert_eq(ga[(bi * 2 + i) * 2], 6.0)
      assert_eq(ga[(bi * 2 + i) * 2 + 1], 1.0)
    }
  }
}

///|
test "s254 ops.linear accepts a rank-3 input" {
  // `linear` is `matmul + bias`; the bias broadcasts over the batch and the row
  // axes. This is what `nn.Linear` gives downstream without a reshape.
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    [2, 2, 2],
    dtype=@core.F64,
  )
  let w = @tensor.Tensor::from_data(
    [1.0, 1.0, 1.0, 1.0],
    [2, 2],
    dtype=@core.F64,
  )
  let bias = @tensor.Tensor::from_data([10.0, -10.0], [2], dtype=@core.F64)
  let out = linear(x, w, Some(bias))
  assert_eq(out.shape, [2, 2, 2])
  // row 0 of batch 0: 1+2+10, 1+2-10
  assert_eq(out.data[0], 13.0)
  assert_eq(out.data[1], -7.0)
  assert_eq(out.data[4], 11.0 + 10.0)
  assert_eq(out.data[5], 11.0 - 10.0)
  assert_eq(out.data[6], 15.0 + 10.0)
  assert_eq(out.data[7], 15.0 - 10.0)
}

///|
test "s254 matmul refuses rank<2 and mismatched batches" {
  let low = try {
    ignore(
      matmul(
        @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F64),
        @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F64),
      ),
    )
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(low, "matmul needs at least rank 2, got 1 and 1")
  let batch = try {
    ignore(
      matmul(
        @tensor.zeros([2, 2, 2], dtype=@core.F64),
        @tensor.zeros([3, 2, 2], dtype=@core.F64),
      ),
    )
    ""
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "unexpected"
  }
  assert_eq(batch, "matmul batch dimensions differ: 2 vs 3")
  // Inner dimension is still the first thing checked: without it a batch match
  // would hide a bad contraction length.
  let inner = try {
    ignore(
      matmul(
        @tensor.zeros([2, 2, 3], dtype=@core.F64),
        @tensor.zeros([2, 4, 2], dtype=@core.F64),
      ),
    )
    ""
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "unexpected"
  }
  assert_eq(inner, "matmul inner dimensions differ: 3 vs 4")
}

///|
test "s254 from_data_unchecked builds the same tensor without raising" {
  // Same values, same dtype rounding as `from_data`; the only difference is that
  // the signature carries no `raise`.
  let a = @tensor.Tensor::from_data_unchecked(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.F64,
  )
  assert_eq(a.shape, [2, 2])
  assert_eq(a.data[3], 4.0)
  assert_true(a.dtype == @core.F64)
  // dtype rounding is kept, not skipped: an F32 table still truncates.
  let b = @tensor.Tensor::from_data_unchecked([0.1], [1], dtype=@core.F32)
  let c = @tensor.Tensor::from_data([0.1], [1], dtype=@core.F32)
  assert_eq(b.data[0], c.data[0])
  // A short buffer is not padded or rejected: the contract is the caller's, and
  // the buffer is filled with what fits.
  let short = @tensor.Tensor::from_data_unchecked([1.0], [3], dtype=@core.F64)
  assert_eq(short.data.length(), 3)
  assert_eq(short.data[0], 1.0)
  assert_eq(short.data[1], 0.0)
  // The checked entry point still refuses the same input.
  let refused = try {
    ignore(@tensor.Tensor::from_data([1.0], [3], dtype=@core.F64))
    ""
  } catch {
    @core.ShapeMismatch(_) => "refused"
    _ => "unexpected"
  }
  assert_eq(refused, "refused")
}
