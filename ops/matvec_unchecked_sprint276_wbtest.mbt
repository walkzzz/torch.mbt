///|
/// S276 / 0.1.431：把「内层访存不带越界检查」从 tiled 内核扩到单行内核（`matvec_into`）
///
/// 0.1.430 只把 4×4 tiled 内核的 8 次读与 16 次写换成 `unsafe_get` / `unsafe_set`，
/// wasm 上 `128×128` 的 tiled 路一下快了约 3 倍，而 PC-1 的缩放行拿 `64×64`（走 `m <= 64`
/// 逐行 `matvec` 路）作分母，比值从约 8 掉到 2.77，跌破承诺带 [4, 12.5]。根因是同一段
/// 热循环里 `matvec_into` 还带着每次访问的越界检查：wasm 上 `[64,64]@[64,64]`
/// 436 → 245 µs、`[1,768]@[768,768]` 712 → 428 µs。把 `p + 8 <= kk` 主循环与余数循环的
/// 读和输出读改写同样改为无检查访问后，缩放比回到 4.64（native 10.57），仍在带内。
///
/// 数学不变：八项仍写进同一条按 `p` 升序的左结合链，结果与逐项 `p` 升序求和逐位相同。
/// 索引由 `p + 8 <= kk`、`j < n` 与调用方的 `o_off` / `x_off` 偏移保证；下面四条用例
/// 分别覆盖整块 + 余数、纯余数（`k < 8`）、批量 `m = 1` 与多行 `m <= 64` 的行偏移。

///|
fn s276_mat(
  shape : Array[Int32],
  data : Array[Double],
  rg : Bool,
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=rg)
}

///|
test "s276 single-row matvec with eight-row blocks and a remainder matches a p-ascending sum bit for bit" {
  // k = 19 = 2 * 8 + 3: the eight-row block runs twice and the scalar remainder
  // adds p = 16, 17, 18. Non-dyadic inputs so any reordering or wrong row index
  // changes the last bits.
  let k : Int32 = 19
  let n : Int32 = 5
  let xdata = Array::makei(k, i => (i * 7 % 13).to_double() * 0.25 - 1.5)
  let bdata = Array::makei(k * n, i => (i * 5 % 9).to_double() * 0.125 - 0.5)
  let out = matmul(
    s276_mat([1, k], xdata, false),
    s276_mat([k, n], bdata, false),
  )
  assert_eq(out.shape, [1, n])
  for j in 0..<n {
    let mut want = 0.0
    for p in 0..<k {
      want = want + xdata[p] * bdata[p * n + j]
    }
    assert_eq(out.data[j], want)
  }
}

///|
test "s276 a contraction shorter than eight rows takes only the remainder loop" {
  // k = 7: the eight-row loop never runs; only the unchecked remainder loop adds
  // p = 0..6. n = 3 keeps the output row shorter than the block height.
  let k : Int32 = 7
  let n : Int32 = 3
  let xdata = Array::makei(k, i => (i * 3 % 11).to_double() * 0.21 - 1.1)
  let bdata = Array::makei(k * n, i => (i * 5 % 7).to_double() * 0.4 - 0.8)
  let out = matmul(
    s276_mat([1, k], xdata, false),
    s276_mat([k, n], bdata, false),
  )
  assert_eq(out.shape, [1, n])
  for j in 0..<n {
    let mut want = 0.0
    for p in 0..<k {
      want = want + xdata[p] * bdata[p * n + j]
    }
    assert_eq(out.data[j], want)
  }
}

///|
test "s276 batched single-row matvec lands each batch on its own output offset" {
  // `[2, 1, 3] @ [3, 4]`: both batches are one row, so the batch offset (m*n = 4)
  // and the row offset (0) both exercise `o_off` in the unchecked writes. Batch 1
  // is the negation of batch 0; reading batch 0 twice would make them equal.
  let bdata : Array[Double] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
  ]
  let x0 : Array[Double] = [0.5, -1.0, 2.0]
  let x1 : Array[Double] = [-0.5, 1.0, -2.0]
  let out = matmul(
    s276_mat([2, 1, 3], [0.5, -1.0, 2.0, -0.5, 1.0, -2.0], false),
    s276_mat([3, 4], bdata, false),
  )
  assert_eq(out.shape, [2, 1, 4])
  for j in 0..<4 {
    let mut want0 = 0.0
    let mut want1 = 0.0
    for p in 0..<3 {
      want0 = want0 + x0[p] * bdata[p * 4 + j]
      want1 = want1 + x1[p] * bdata[p * 4 + j]
    }
    assert_eq(out.data[j], want0)
    assert_eq(out.data[4 + j], want1)
  }
  assert_eq(out.data[0] + out.data[4], 0.0)
}

///|
test "s276 multi-row small-m matmul keeps each row's input and output offset straight" {
  // `[3, 5] @ [5, 2]`: m = 3 <= 64 takes the per-row matvec path, so row r reads
  // `x` at r*k and writes `out` at r*n. Uneven row values catch a shifted row.
  let k : Int32 = 5
  let n : Int32 = 2
  let adata : Array[Double] = [
    1.3, 2.7, 3.1, 4.9, 5.3, -1.1, 0.51, 0.0, 2.3, -2.9, 0.27, 0.31, 0.17, 0.43,
    0.59,
  ]
  let bdata : Array[Double] = [
    1.7, 2.3, -0.51, 0.27, 3.1, 1.53, -2.1, 0.53, 4.3, 1.1,
  ]
  let out = matmul(
    s276_mat([3, k], adata, false),
    s276_mat([k, n], bdata, false),
  )
  assert_eq(out.shape, [3, n])
  for r in 0..<3 {
    for j in 0..<n {
      let mut want = 0.0
      for p in 0..<k {
        want = want + adata[r * k + p] * bdata[p * n + j]
      }
      assert_eq(out.data[r * n + j], want)
    }
  }
}
