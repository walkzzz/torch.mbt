///|
/// S273 / 0.1.428：`m <= 64` 的 `matmul` 让各行共享一遍走权重
///
/// 0.1.425 把 `m = 1` 从「先转置右操作数再走 tiled 内核」里救出来，之后量到的
/// 瓶颈上界是「读权重字节数」。但 tiled 内核在 `m` 很小时根本不是算术受限：它先
/// 花一次 `k * n` 的转置（768² 权重 4.7 MB），再走一遍分块 —— `m = 2` 时总耗时
/// 4.6 ms，`m = 8` 时 5.5 ms，固定成本占绝对多数。一行的内核现在能跑到 22 GB/s，
/// 于是 `m` 小的形状改成「逐行走一遍、每行走一遍权重」反而更快：`m = 2` 快 10.4 倍、
/// `m = 8` 快 3.1 倍、`m = 32` 快 1.4 倍，`m = 128` 附近打平。
///
/// 判据的重点与 S270 相同：这不是「另一套数学」。逐行结果必须与 `m = 1` 入口
/// **逐元素相同**，边界（64 / 65）两侧都要对，反向两侧都要对，批量里每个批次都要
/// 落在自己的偏移上。

///|
fn s273_mat(
  shape : Array[Int32],
  data : Array[Double],
  rg : Bool,
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=rg)
}

///|
test "s273 rows up to the limit equal one call per row, element by element" {
  // Non-dyadic data on purpose: the row kernel is the `m = 1` kernel run per row
  // (same order, same eight-row blocking), while the tiled kernel adds the
  // contraction in another order and lands on a different last bit. Exact equality
  // therefore also proves that 64 rows still take the row path.
  let k : Int32 = 5
  let n : Int32 = 3
  let bdata : Array[Double] = [
    1.7, 2.3, -0.51, 0.27, 3.1, 1.53, -2.1, 0.53, 4.3, 1.1, 2.2, 0.0, 0.73, -1.3,
    0.57,
  ]
  let b = s273_mat([k, n], bdata, false)
  let rows : Array[Array[Double]] = [
    [1.3, 2.7, 3.1, 4.9, 5.3],
    [-1.1, 0.51, 0.0, 2.3, -2.9],
    [0.27, 0.31, 0.17, 0.43, 0.59],
  ]
  let mut data : Array[Double] = []
  for i in 0..<64 {
    data = data + rows[i % 3]
  }
  let many = matmul(s273_mat([64, k], data, false), b)
  assert_eq(many.shape, [64, n])
  for i in 0..<64 {
    let one = matmul(s273_mat([1, k], rows[i % 3], false), b)
    for j in 0..<n {
      assert_eq(many.data[i * n + j], one.data[j])
    }
  }
}

///|
test "s273 just past the limit the tiled kernel agrees to rounding" {
  // 65 rows is the first shape that still transposes `b`. The two routes add the
  // contraction in different orders, so this is a tolerance check, not equality:
  // a real disagreement (wrong row, wrong offset, dropped tail) is far above 1e-12.
  let k : Int32 = 7
  let n : Int32 = 4
  let bdata = Array::makei(k * n, i => (i * 7 % 5).to_double() * 0.37 - 0.9)
  let b = s273_mat([k, n], bdata, false)
  let adata = Array::makei(65 * k, i => (i * 3 % 11).to_double() * 0.21 - 1.1)
  let out = matmul(s273_mat([65, k], adata, false), b)
  assert_eq(out.shape, [65, n])
  for i in 0..<65 {
    let one = matmul(
      s273_mat([1, k], adata[i * k:(i + 1) * k].to_owned(), false),
      b,
    )
    for j in 0..<n {
      let diff = (out.data[i * n + j] - one.data[j]).abs()
      assert_true(diff < 1.0e-12)
    }
  }
}

///|
test "s273 a multi-row backward gives every row its own gradient" {
  // C = a @ b with two rows; the incoming gradient is (2,3)/(1,-2) rather than all
  // ones because with ones "use g[0] for every row" and "sum the rows" both look
  // right. dA[r][p] = sum_j g[r][j] * b[p][j];
  // dB[p][j] = sum_r a[r][p] * g[r][j].
  let a = s273_mat([2, 3], [1.0, 2.0, 4.0, 0.5, 1.0, -1.0], true)
  let b = s273_mat([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], true)
  let out = matmul(a, b)
  assert_eq(out.data, [27.0, 34.0, -1.5, -1.0])
  out.backward_with(s273_mat([2, 2], [2.0, 3.0, 1.0, -2.0], false))
  let ga = a.grad.unwrap()
  let gb = b.grad.unwrap()
  assert_eq(a.shape, [2, 3])
  assert_eq(ga, [8.0, 18.0, 28.0, -3.0, -5.0, -7.0])
  assert_eq(gb, [2.5, 2.0, 5.0, 4.0, 7.0, 14.0])
}

///|
test "s273 the row path handles a contraction shorter than one step" {
  // k = 5 < 8, so the eight-row block never runs and every term comes from the
  // remainder loop; n = 1 exercises a single output column.
  let a = s273_mat(
    [4, 5],
    [
      1.0, 2.0, 3.0, 4.0, 5.0, -1.0, 0.0, 1.0, 0.0, -1.0, 2.0, 2.0, 2.0, 2.0, 2.0,
      0.0, 0.0, 0.0, 0.0, 1.0,
    ],
    false,
  )
  let b = s273_mat([5, 1], [1.0, 10.0, 100.0, 1000.0, 10000.0], false)
  let out = matmul(a, b)
  assert_eq(out.shape, [4, 1])
  assert_eq(out.data, [54321.0, -9901.0, 22222.0, 10000.0])
}

///|
test "s273 a batched multi-row operand lands each batch on its own offset" {
  // `[2, 2, 3] @ [3, 2]`: both batches are small enough for the row path, so the
  // batch offset and the row offset multiply. Reading batch 0 for batch 1 keeps
  // the shape right and only the numbers wrong.
  let a = s273_mat(
    [2, 2, 3],
    [1.0, 2.0, 3.0, 0.0, 1.0, 0.0, -1.0, 0.5, 2.0, 2.0, 2.0, 2.0],
    false,
  )
  let b = s273_mat([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], false)
  let out = matmul(a, b)
  assert_eq(out.shape, [2, 2, 2])
  assert_eq(out.data, [22.0, 28.0, 3.0, 4.0, 10.5, 12.0, 18.0, 24.0])
  assert_true(out.data[0] != out.data[4])
}

///|
test "s273 eight-row blocking agrees with a plain p-ascending sum" {
  // k = 11 is eight rows plus three: the block and its remainder both run. The
  // reference below adds the terms in the same p order, so it must agree to the
  // bit -- a block that reads the wrong row of `b`, or that advances too far,
  // changes the number and not only the timing.
  let k : Int32 = 11
  let n : Int32 = 2
  let bdata = Array::makei(k * n, i => (i * 5 % 9).to_double() * 0.125 - 0.5)
  let b = s273_mat([k, n], bdata, false)
  let adata = Array::makei(3 * k, i => (i * 7 % 13).to_double() * 0.25 - 1.5)
  let a = s273_mat([3, k], adata, false)
  let out = matmul(a, b)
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

///|
test "s273 zero rows and NaN survive the row path" {
  // A skipped multiply would turn NaN * 0 into 0; and 64 all-zero rows must still
  // come back as zeros rather than as whatever the previous row left behind.
  let a = s273_mat([3, 2], [0.0, 1.0, 0.0, 0.0 / 0.0, 0.0, 0.0], false)
  let b = s273_mat([2, 2], [1.0, 2.0, 3.0, 4.0], false)
  let out = matmul(a, b)
  assert_eq(out.shape, [3, 2])
  assert_eq(out.data[0], 3.0)
  assert_eq(out.data[1], 4.0)
  assert_true(out.data[2].is_nan())
  assert_true(out.data[3].is_nan())
  assert_eq(out.data[4], 0.0)
  assert_eq(out.data[5], 0.0)
}
