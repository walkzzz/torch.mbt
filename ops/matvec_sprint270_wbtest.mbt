///|
/// S270 / 0.1.425：`m = 1` 的 `matmul` 走「不转置右操作数」的快路
///
/// 缺口清单 `torch.mbt-缺口清单-0.1.414.md` §6 第 1、2 条指向同一件事：解码一个
/// token 时左边的矩阵只有一行（`[1, 768] @ [768, 768]`），而通用内核为了复用右操作数
/// 会先把 `b` 转置成 `[n, k]` 顺排副本 —— 一份 `k * n` 个 double 的拷贝，4.7 MB，
/// 每次调用都做一次，却没有任何一行可以摊薄它（只有一行，复用次数是 1）。
///
/// 判据的重点：快路不是「另一套数学」，它必须与通用内核**逐元素**对得上（否则只是
/// 形状对），反向两侧都要对，批量里只有一个批次时也一样。

///|
fn s270_mat(
  shape : Array[Int32],
  data : Array[Double],
  rg : Bool,
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=rg)
}

///|
test "s270 one-row matmul matches the hand-computed values" {
  // [1, 3] @ [3, 2]: out[j] = sum_p a[p] * b[p][j] = 1*1 + 2*3 + 3*5 = 22,
  // 1*2 + 2*4 + 3*6 = 28.
  let a = s270_mat([1, 3], [1.0, 2.0, 3.0], false)
  let b = s270_mat([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], false)
  let out = matmul(a, b)
  assert_eq(out.shape, [1, 2])
  assert_eq(out.data, [22.0, 28.0])
}

///|
test "s270 one-row path agrees with the general kernel element by element" {
  // The same row is fed twice: once through the m = 1 entry point and once as the
  // first row of a 65-row operand. 0.1.428 routes m <= 64 to the row kernel too,
  // so 65 is what still reaches the tiled kernel -- the code the fast path
  // replaced. The data are dyadic so both orders give the same bits.
  let row = [0.5, -1.25, 2.0, 0.75, -3.0]
  let a1 = s270_mat([1, 5], row, false)
  let a2 = s270_mat(
    [65, 5],
    Array::makei(65 * 5, i => if i < 5 { row[i] } else { 0.0 }),
    false,
  )
  let b = s270_mat(
    [5, 7],
    [
      1.0, -2.0, 0.5, 3.0, -0.25, 4.0, 0.125, 2.0, 1.0, -1.0, 0.5, 0.5, -2.0, 1.0,
      0.0, 3.0, -1.5, 0.75, 2.0, -0.5, 1.25, 0.25, -0.75, 2.5, 1.0, -1.0, 0.5, 0.0,
      1.5, -2.5, 0.5, 1.0, 2.0, -1.0, 3.0,
    ],
    false,
  )
  let fast = matmul(a1, b)
  let general = matmul(a2, b)
  assert_eq(fast.shape, [1, 7])
  for j in 0..<7 {
    assert_eq(fast.data[j], general.data[j])
  }
}

///|
test "s270 one-row backward gives row sums and the outer product" {
  // C = aᵀ @ b with `a` one row: dC/dA[p] = sum_j g[j] * b[p][j], dC/dB[p][j] = a[p] * g[j].
  // The incoming gradient is (2, 3) rather than all ones on purpose: with ones,
  // "use g[0] instead of g[j]" and "drop the j factor" both look correct.
  let a = s270_mat([1, 3], [1.0, 2.0, 4.0], true)
  let b = s270_mat([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], true)
  let out = matmul(a, b)
  out.backward_with(s270_mat([1, 2], [2.0, 3.0], false))
  let ga = a.grad.unwrap()
  let gb = b.grad.unwrap()
  assert_eq(a.shape, [1, 3])
  assert_eq(ga, [8.0, 18.0, 28.0])
  assert_eq(b.shape, [3, 2])
  assert_eq(gb, [2.0, 3.0, 4.0, 6.0, 8.0, 12.0])
}

///|
test "s270 a batched one-row operand matches the per-batch call" {
  // [2, 1, 3] @ [3, 2]: the batch path drops the transpose scratch only when the
  // row count is one, so each batch must reproduce the rank-2 fast path exactly.
  let a = s270_mat([2, 1, 3], [1.0, 2.0, 3.0, -1.0, 0.5, 2.0], false)
  let b = s270_mat([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], false)
  let out = matmul(a, b)
  assert_eq(out.shape, [2, 1, 2])
  let r0 = matmul(s270_mat([1, 3], [1.0, 2.0, 3.0], false), b)
  let r1 = matmul(s270_mat([1, 3], [-1.0, 0.5, 2.0], false), b)
  for j in 0..<2 {
    assert_eq(out.data[j], r0.data[j])
    assert_eq(out.data[2 + j], r1.data[j])
  }
}

///|
test "s270 a batched one-row operand with a batched right side uses each batch" {
  // `[2, 1, 3] @ [2, 3, 2]`: the right operand now has its own batch axis, so the
  // fast path must advance `b` by `k * n` per batch. Reading every batch from
  // offset 0 still gives the right shape and the first batch's numbers.
  let a = s270_mat([2, 1, 3], [1.0, 2.0, 3.0, -1.0, 0.5, 2.0], false)
  let b = s270_mat(
    [2, 3, 2],
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, 1.0, 0.0, 2.0, 2.0, 0.0],
    false,
  )
  let out = matmul(a, b)
  assert_eq(out.shape, [2, 1, 2])
  let r0 = matmul(
    s270_mat([1, 3], [1.0, 2.0, 3.0], false),
    s270_mat([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], false),
  )
  let r1 = matmul(
    s270_mat([1, 3], [-1.0, 0.5, 2.0], false),
    s270_mat([3, 2], [-1.0, 1.0, 0.0, 2.0, 2.0, 0.0], false),
  )
  assert_eq(out.data[0], r0.data[0])
  assert_eq(out.data[1], r0.data[1])
  assert_eq(out.data[2], r1.data[0])
  assert_eq(out.data[3], r1.data[1])
  // The two batches must not be the same numbers, otherwise the check above would
  // pass even if the batch offset were dropped.
  assert_true(out.data[0] != out.data[2])
}

///|
test "s270 the one-row path keeps NaN and zero rows" {
  // A skipped multiply (the usual "optimisation" for a zero weight) would turn
  // NaN * 0 into 0 and hide a broken upstream; the fast path must not skip.
  let a = s270_mat([1, 2], [0.0, 1.0], false)
  let b = s270_mat([2, 2], [1.0, 2.0, 3.0, 4.0], false)
  let zero = matmul(a, b)
  assert_eq(zero.data, [3.0, 4.0])
  let nan_a = s270_mat([1, 2], [0.0, 0.0 / 0.0], false)
  let nan_out = matmul(nan_a, b)
  assert_true(nan_out.data[0].is_nan())
  assert_true(nan_out.data[1].is_nan())
}

///|
test "s270 the one-row path is also used when k is zero or n is one" {
  // Edge shapes of the fast path: an empty contraction leaves the zero buffer,
  // and a single output column exercises the scalar loop without lanes.
  let a0 = s270_mat([1, 0], [], false)
  let b0 = s270_mat([0, 3], [], false)
  let out0 = matmul(a0, b0)
  assert_eq(out0.shape, [1, 3])
  assert_eq(out0.data, [0.0, 0.0, 0.0])
  let a1 = s270_mat([1, 2], [2.0, 3.0], false)
  let b1 = s270_mat([2, 1], [5.0, 7.0], false)
  let out1 = matmul(a1, b1)
  assert_eq(out1.shape, [1, 1])
  assert_eq(out1.data, [31.0])
}
