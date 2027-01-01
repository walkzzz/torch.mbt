///|
/// S318 / 0.1.471：小行数 `matmul` 改成两行输入共享一遍权重读，判据是逐位不变
///
/// `matvec_into` 一次只跑一行，所以 `m` 行就把整块权重读 `m` 遍；它的内层一步是
/// 「8 次权重读 : 8 次 FMA + 1 次输出读改写」。`matvec_pair_into` 把同一遍 8 次权重读
/// 摊给两行（两个输入标量在寄存器里），比值变成 10 次读 : 16 次 FMA，流量也减半。
///
/// 这组用例守的是「能不能换路由」这件事本身：每个输出仍然保留自己的 `p` 升序单链
/// （每 8 步一块、块内左到右累加），与 `matvec_into` 求值的表达式逐项相同，所以下面
/// 全部用 `atol = 0` 断言，并且同时钉住两件事——
/// ① 两行路线的结果 == 逐行路线的结果（`matvec_into` 直接作为参照，包内可调）；
/// ② 逐行路线 == 朴素 `p` 升序求和（标量循环），把参照基准也钉死。
///
/// 覆盖 `m` 为偶数（纯两行）、奇数（末尾剩一行回落单行）、`k` 有余数（8 步块 + 尾块）、
/// `n` 为奇数、以及批量路（`[batch, m, k] @ [k, n]`）。

///|
fn s318_mat(shape : Array[Int32], data : Array[Double]) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=false)
}

///|
/// `out[r, j] = sum_p a[r, p] * b[p, j]`，`p` 从 0 到 `k-1` 单链累加。
fn s318_plain(
  adata : Array[Double],
  bdata : Array[Double],
  m : Int32,
  k : Int32,
  n : Int32,
) -> Array[Double] {
  let out = Array::make(m * n, 0.0)
  for r in 0..<m {
    for j in 0..<n {
      let mut acc = 0.0
      for p in 0..<k {
        acc = acc + adata[r * k + p] * bdata[p * n + j]
      }
      out[r * n + j] = acc
    }
  }
  out
}

///|
/// `got` 必须与「逐行跑 `matvec_into`」逐位相同，且逐行路线与朴素求和也逐位相同。
/// 返回 `Err` 而不是在 helper 里断言：断言抛的是通用 `Error`，放进 helper 就要给它加
/// `raise`，调用方反而更难读。
fn s318_all_bit_identical(
  adata : Array[Double],
  bdata : Array[Double],
  got : Array[Double],
  m : Int32,
  k : Int32,
  n : Int32,
) -> Result[Unit, String] {
  // 参照一：逐行 `matvec_into`（两行路线换掉的就是它）。
  let row_ref = Array::make(m * n, 0.0)
  for r in 0..<m {
    matvec_into(bdata, 0, k, n, adata, r * k, row_ref, r * n)
  }
  // 参照二：朴素 p 升序求和。
  let plain_ref = s318_plain(adata, bdata, m, k, n)
  let total = m * n
  for i in 0..<total {
    if got[i] != row_ref[i] {
      return Err(
        "pair route differs from the row route at index \{i}: \{got[i]} vs \{row_ref[i]}",
      )
    }
    if row_ref[i] != plain_ref[i] {
      return Err(
        "row route differs from the plain sum at index \{i}: \{row_ref[i]} vs \{plain_ref[i]}",
      )
    }
  }
  Ok(())
}

///|
test "s318 two rows per pass, even m, k with an 8-step block and a tail" {
  // m = 4（纯两行）、k = 13（一块 8 步 + 尾 5 步）、n = 5（奇数）。
  let m : Int32 = 4
  let k : Int32 = 13
  let n : Int32 = 5
  let adata = Array::makei(m * k, i => (i * 7 % 13).to_double() * 0.25 - 1.5)
  let bdata = Array::makei(k * n, i => (i * 5 % 9).to_double() * 0.125 - 0.5)
  let out = matmul(s318_mat([m, k], adata), s318_mat([k, n], bdata))
  assert_eq(out.shape, [m, n])
  assert_true(s318_all_bit_identical(adata, bdata, out.data, m, k, n) is Ok(_))
}

///|
test "s318 odd m keeps one trailing single-row pass bit for bit" {
  // m = 3 / 5 / 7：两行成对之后都剩一行回落 `matvec_into`；k = 21 是 2 块 8 步 + 5 步尾。
  for m in [3, 5, 7] {
    let k : Int32 = 21
    let n : Int32 = 6
    let adata = Array::makei(m * k, i => (i * 11 % 17).to_double() * 0.5 - 3.25)
    let bdata = Array::makei(k * n, i => {
      (i * 3 % 7).to_double() * 0.0625 - 0.1875
    })
    let out = matmul(s318_mat([m, k], adata), s318_mat([k, n], bdata))
    assert_eq(out.shape, [m, n])
    assert_true(
      s318_all_bit_identical(adata, bdata, out.data, m, k, n) is Ok(_),
    )
  }
}

///|
test "s318 k shorter than one 8-step block and k = 8 exactly" {
  // k = 1..9：不足一块全走尾循环，k = 8 恰好一块，k = 9 是一块 + 一步尾。
  for k in [1, 2, 7, 8, 9] {
    let m : Int32 = 6
    let n : Int32 = 3
    let adata = Array::makei(m * k, i => (i * 13 % 19).to_double() * 0.375 - 3.0)
    let bdata = Array::makei(k * n, i => (i * 7 % 11).to_double() * 0.25 - 1.25)
    let out = matmul(s318_mat([m, k], adata), s318_mat([k, n], bdata))
    assert_eq(out.shape, [m, n])
    assert_true(
      s318_all_bit_identical(adata, bdata, out.data, m, k, n) is Ok(_),
    )
  }
}

///|
test "s318 batched small-m route pairs rows inside each batch" {
  // [2, 5, 13] @ [13, 4]：批量路的 `m <= 64` 分支，每批 5 行（2 对 + 1 尾行）。
  let batch : Int32 = 2
  let m : Int32 = 5
  let k : Int32 = 13
  let n : Int32 = 4
  let per_a = m * k
  let per_o = m * n
  let adata = Array::makei(batch * per_a, i => {
    (i * 7 % 23).to_double() * 0.125 - 1.375
  })
  let bdata = Array::makei(k * n, i => (i * 5 % 13).to_double() * 0.25 - 1.5)
  let out = matmul(s318_mat([batch, m, k], adata), s318_mat([k, n], bdata))
  assert_eq(out.shape, [batch, m, n])
  for bi in 0..<batch {
    let a_slice = Array::make(per_a, 0.0)
    for i in 0..<per_a {
      a_slice[i] = adata[bi * per_a + i]
    }
    let o_slice = Array::make(per_o, 0.0)
    for i in 0..<per_o {
      o_slice[i] = out.data[bi * per_o + i]
    }
    assert_true(
      s318_all_bit_identical(a_slice, bdata, o_slice, m, k, n) is Ok(_),
    )
  }
}
