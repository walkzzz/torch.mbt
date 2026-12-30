///|
/// S280 / 0.1.435：`linear_transposed` 的免转置路覆盖 rows >= 65
///
/// 0.1.433 只让 `1 <= rows <= 32` 的无记录推理免掉 `w.t()`；prefill 常见的 128/256 行
/// 仍回退 `matmul(x, w.t())`，每次先转置整张 `[n, k]` 权重。权重本来就是
/// `matmul_kernel_into` 需要的转置右操作数布局 `[n, k]`（行主序），本版把 rows >= 65
/// 的无记录路直接交给 4x4 tile 内核，跳过转置副本与中间缓冲。
///
/// 33..64 仍留在 `matmul` 的 `matvec` 行路：那条路 8 项一组更新与 tiled 内核会在末位
/// 重新结合（实测差 1 ulp），且 0.1.433 已测 wasm 64 行逐行内核慢于已转置 `matvec`。
/// 判据：65 起所有形状与 `matmul(x, w.t())`（+ bias）逐位相同；64/65 边界两侧一致；
/// 需要梯度时仍回退保留 tape，梯度按闭式精确回填。

///|
fn s280_tensor(
  shape : Array[Int32],
  data : Array[Double],
  rg : Bool,
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=rg)
}

///|
test "s280 tiled linear_transposed matches matmul plus bias bit for bit at and above 65 rows" {
  // k = 7, n = 13: n has a 4x4 tile remainder in both axes (13 = 3*4 + 1),
  // and every output keeps the p-ascending single accumulation chain.
  // 64 is the fallback control on the same matrix; 65 is the new route's edge.
  let k : Int32 = 7
  let n : Int32 = 13
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.37 - 2.1)
  let bd = Array::makei(n, i => (i.to_double() - 4.0) * 0.5)
  let w = s280_tensor([n, k], wd, false)
  let b = s280_tensor([n], bd, false)
  for rows in [64, 65, 80, 96, 129] {
    let xd = Array::makei(rows * k, i => {
      (i * 11 % 7).to_double() * 0.71 - 1.3 + (i / k).to_double() * 0.125
    })
    let x = s280_tensor([rows, k], xd, false)
    let fast = linear_transposed(x, w, Some(b))
    let slow = add(matmul(x, w.t()), b)
    assert_eq(fast.shape, [rows, n])
    for i in 0..<(rows * n) {
      assert_eq(fast.data[i], slow.data[i])
    }
  }
}

///|
test "s280 tiled linear_transposed matches on rectangular shapes with non-multiple tiles" {
  // k = 19, n = 37: 37 = 9*4 + 1 output rows, 19 = 4*4 + 3 contraction steps.
  let rows : Int32 = 67
  let k : Int32 = 19
  let n : Int32 = 37
  let wd = Array::makei(n * k, i => (i * 7 % 23).to_double() * 0.125 - 1.75)
  let xd = Array::makei(rows * k, i => (i * 5 % 17).to_double() * 0.25 - 2.0)
  let w = s280_tensor([n, k], wd, false)
  let x = s280_tensor([rows, k], xd, false)
  let fast = linear_transposed(x, w, None)
  let slow = matmul(x, w.t())
  assert_eq(fast.shape, [rows, n])
  for i in 0..<(rows * n) {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "s280 rank-3 rows at least 65 keep shape and agree bit for bit" {
  // [8, 9, 7] flattens to 72 rows (inside the new >= 65 route) and restores [8, 9, 13].
  let k : Int32 = 7
  let n : Int32 = 13
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.37 - 2.1)
  let bd = Array::makei(n, i => (i.to_double() - 4.0) * 0.5)
  let xd = Array::makei(8 * 9 * k, i => (i * 11 % 7).to_double() * 0.71 - 1.3)
  let x = s280_tensor([8, 9, k], xd, false)
  let w = s280_tensor([n, k], wd, false)
  let b = s280_tensor([n], bd, false)
  let fast = linear_transposed(x, w, Some(b))
  let flat = s280_tensor([72, k], xd, false)
  let slow = add(matmul(flat, w.t()), b)
  assert_eq(fast.shape, [8, 9, n])
  for i in 0..<(8 * 9 * n) {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "s280 rows at least 65 with tracking weight still records and sends exact gradients" {
  // rows = 80 is in the new fast range, so only the `!tracks` gate keeps this on
  // the traced fallback. If that gate were dropped, y.requires_grad becomes false.
  let rows : Int32 = 80
  let k : Int32 = 5
  let n : Int32 = 7
  let xd = Array::makei(rows * k, i => (i % 5).to_double() - 2.0)
  let wd = Array::makei(n * k, i => (i % 7).to_double() - 3.0)
  let gd = Array::make(rows * n, 1.0)
  let x = s280_tensor([rows, k], xd, true)
  let w = s280_tensor([n, k], wd, true)
  let y = linear_transposed(x, w, None)
  assert_true(y.requires_grad)
  y.backward_with(s280_tensor([rows, n], gd, false))
  let gx = x.grad.unwrap()
  let gw = w.grad.unwrap()
  for r in 0..<rows {
    for p in 0..<k {
      let mut want = 0.0
      for j in 0..<n {
        want = want + gd[r * n + j] * wd[j * k + p]
      }
      assert_eq(gx[r * k + p], want)
    }
  }
  for j in 0..<n {
    for p in 0..<k {
      let mut want = 0.0
      for r in 0..<rows {
        want = want + gd[r * n + j] * xd[r * k + p]
      }
      assert_eq(gw[j * k + p], want)
    }
  }
}
