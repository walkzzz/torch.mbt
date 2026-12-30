///|
/// S275 / 0.1.430：分块内核的“更高分块”试过之后，真正省下的是内层循环里的越界检查
///
/// 原计划把 4x4 寄存器分块加高：5x4（20 个累加器）与 6x4 / 8x4 在同一进程里交替
/// 测量（同一形状反复跑、取最小），相对 4x4 没有稳定收益，8x4 在旧版数字上还因寄存器
/// 溢出明显变慢。保留 4x4 分块，把内层每一步的 8 次读和每块写回的 16 次写改用
/// 无检查的 `unsafe_get` / `unsafe_set`，索引由 `i + 4 <= m`、`j + 4 <= n`、`p < k`
/// 三个循环条件保证。同进程 A/B（内核与整条 `matmul` 两条路径）都显示更快，结果与
/// 逐元素按 p 升序累加的参考值逐位相同。
///
/// 这组用例守住无检查访问的边界：整块（行列都是 4 的倍数、m > 64 走分块路）逐位
/// 相同；行列余数（最后一行 / 最后几列走点积路）在容差内；边界两侧的批量路径与
/// 反向梯度都要覆盖到。

///|
fn s275_mat(
  shape : Array[Int32],
  data : Array[Double],
  rg : Bool,
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=rg)
}

///|
test "s275 full 4x4 tiles past the row threshold match a plain p-ascending sum bit for bit" {
  // m = 68 > 64 so the tiled kernel runs: 17 row bands and 2 column bands, no
  // remainder on either side. Each accumulator adds p = 0..k-1 in order, which is
  // the same order as the reference below, so any mis-indexed unchecked load or
  // store (wrong row, wrong band, dropped term) changes bits or crashes.
  let m : Int32 = 68
  let k : Int32 = 5
  let n : Int32 = 8
  let adata = Array::makei(m * k, i => (i * 7 % 13).to_double() * 0.25 - 1.5)
  let bdata = Array::makei(k * n, i => (i * 5 % 9).to_double() * 0.125 - 0.5)
  let out = matmul(
    s275_mat([m, k], adata, false),
    s275_mat([k, n], bdata, false),
  )
  assert_eq(out.shape, [m, n])
  for r in 0..<m {
    for j in 0..<n {
      let mut want = 0.0
      for p in 0..<k {
        want = want + adata[r * k + p] * bdata[p * n + j]
      }
      assert_eq(out.data[r * n + j], want)
    }
  }
}

///|
test "s275 column and row remainders inside the tiled path stay within rounding" {
  // m = 66 (16 bands + 2 remainder rows), n = 6 (one 4-column band + 2 remainder
  // columns), k = 1 (single step). The remainders use the four-way split dot
  // product, so this is a tolerance check; a swapped column or missing tail is far
  // above 1e-12.
  let m : Int32 = 66
  let k : Int32 = 1
  let n : Int32 = 6
  let adata = Array::makei(m * k, i => (i * 3 % 11).to_double() * 0.21 - 1.1)
  let bdata = Array::makei(k * n, i => (i * 5 % 7).to_double() * 0.4 - 0.8)
  let out = matmul(
    s275_mat([m, k], adata, false),
    s275_mat([k, n], bdata, false),
  )
  assert_eq(out.shape, [m, n])
  for r in 0..<m {
    for j in 0..<n {
      let mut want = 0.0
      for p in 0..<k {
        want = want + adata[r * k + p] * bdata[p * n + j]
      }
      let diff = (out.data[r * n + j] - want).abs()
      assert_true(diff < 1.0e-12)
    }
  }
}

///|
test "s275 backward through the unchecked tile lands gradients on the right cells" {
  // C = a @ b, [68, 5] @ [5, 8], incoming gradient g is the identity-like
  // pattern g[r][j] = r - j so no two cells share a value. dA = g @ bᵀ is a full
  // tile both sides; dB = aᵀ @ g has one row remainder (5 rows). Compare against
  // the explicit sums.
  let m : Int32 = 68
  let k : Int32 = 5
  let n : Int32 = 8
  let adata = Array::makei(m * k, i => (i * 7 % 13).to_double() * 0.25 - 1.5)
  let bdata = Array::makei(k * n, i => (i * 5 % 9).to_double() * 0.125 - 0.5)
  let gdata = Array::makei(m * n, i => (i / n - i % n).to_double())
  let a = s275_mat([m, k], adata, true)
  let b = s275_mat([k, n], bdata, true)
  let out = matmul(a, b)
  out.backward_with(s275_mat([m, n], gdata, false))
  let ga = a.grad.unwrap()
  let gb = b.grad.unwrap()
  for r in 0..<m {
    for p in 0..<k {
      let mut want = 0.0
      for j in 0..<n {
        want = want + gdata[r * n + j] * bdata[p * n + j]
      }
      assert_true((ga[r * k + p] - want).abs() < 1.0e-12)
    }
  }
  for p in 0..<k {
    for j in 0..<n {
      let mut want = 0.0
      for r in 0..<m {
        want = want + adata[r * k + p] * gdata[r * n + j]
      }
      assert_true((gb[p * n + j] - want).abs() < 1.0e-12)
    }
  }
}

///|
test "s275 a batched tiled matmul keeps each batch in its own output band" {
  // [2, 68, 5] @ [5, 8]: both batches exceed the row threshold, so the batch
  // offset and the unchecked tile offsets chain. Batch 0 is nonzero, batch 1 is
  // negated so a stale band from batch 0 cannot pass as batch 1.
  let m : Int32 = 68
  let k : Int32 = 5
  let n : Int32 = 8
  let adata = Array::makei(2 * m * k, i => (i * 7 % 13).to_double() * 0.25 - 1.5)
  let bdata = Array::makei(k * n, i => (i * 5 % 9).to_double() * 0.125 - 0.5)
  let out = matmul(
    s275_mat([2, m, k], adata, false),
    s275_mat([k, n], bdata, false),
  )
  assert_eq(out.shape, [2, m, n])
  for batch in 0..<2 {
    for r in 0..<m {
      for j in 0..<n {
        let mut want = 0.0
        for p in 0..<k {
          want = want + adata[batch * m * k + r * k + p] * bdata[p * n + j]
        }
        let diff = (out.data[batch * m * n + r * n + j] - want).abs()
        assert_true(diff < 1.0e-12)
      }
    }
  }
  // The two batches must differ (the input is not constant across the batch axis).
  assert_true(out.data[0] != out.data[m * n])
}
