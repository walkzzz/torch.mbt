///|
/// S278 / 0.1.433：`linear_transposed` 的拷贝免费路从 1 行扩到 32 行，
/// 并把 `linear_row_into` 改成八输出一组阻塞
///
/// 0.1.432 只让 `rows == 1 && !tracks` 免掉 `w.t()` 的整张转置；`2 <= rows <= 64`
/// 的推理仍回退 `matmul(x, w.t())`，每次都重转置 768x768 权重（4.7 MB）。本版：
/// - `linear_row_into` 从「一次一个输出、单个累加链」改成「一次八个输出行、八个
///   独立累加器」，否则逐行调用会比 `matvec` 在已转置权重上慢约 3.4 倍；
/// - 无记录且 `1 <= rows <= 32` 时逐行调同一个行内核，不再物化 `w.t()`。阈值取 32
///   而不是 64：native 在 64 行仍赢 1.26×，但 wasm 在 64 行是 0.84×（阻塞行内核落后
///   于 wasm 上已转置权重的 `matvec`），32 是两个后端都赢的最大二次幂。
///
/// 判据：所有形状与 `matmul(x, w.t())`（+ bias）**逐位**相同；32 / 33 边界两侧一致；
/// 需要梯度时仍走回退并保留 tape（多行输入的梯度要能回到 `x` 与 `w`）。

///|
fn s278_tensor(
  shape : Array[Int32],
  data : Array[Double],
  rg : Bool,
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=rg)
}

///|
test "s278 multi-row linear_transposed matches matmul plus bias bit for bit across the fast range" {
  // k = 7, n = 13: 13 is one 8-row block plus 5 remainder rows, and each row is a
  // full p = 0..6 chain. Non-dyadic inputs so a wrong row, column or order shows
  // in the last bits. rows = 2, 3, 16 and 32 cover both endpoints of the range.
  let k : Int32 = 7
  let n : Int32 = 13
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.37 - 2.1)
  let bd = Array::makei(n, i => (i.to_double() - 4.0) * 0.5)
  let w = s278_tensor([n, k], wd, false)
  let b = s278_tensor([n], bd, false)
  for rows in [2, 3, 16, 32] {
    let xd = Array::makei(rows * k, i => {
      (i * 11 % 7).to_double() * 0.71 - 1.3 + (i / k).to_double() * 0.125
    })
    let x = s278_tensor([rows, k], xd, false)
    let fast = linear_transposed(x, w, Some(b))
    let slow = add(matmul(x, w.t()), b)
    assert_eq(fast.shape, [rows, n])
    for i in 0..<(rows * n) {
      assert_eq(fast.data[i], slow.data[i])
    }
  }
}

///|
test "s278 the row threshold is 32: row 32 is on the fast path and row 33 falls back, both exact" {
  // Both sides must agree with matmul bit for bit; 33 must not silently keep the
  // 32-row assumption. The rows are distinct (the linear ramp in row index) so a
  // row offset off by one changes values.
  let k : Int32 = 5
  let n : Int32 = 9
  let wd = Array::makei(n * k, i => (i * 5 % 11).to_double() * 0.25 - 0.9)
  let w = s278_tensor([n, k], wd, false)
  for rows in [1, 32, 33, 64] {
    let xd = Array::makei(rows * k, i => {
      (i % 13).to_double() * 0.125 + (i / k).to_double() * 0.0625
    })
    let x = s278_tensor([rows, k], xd, false)
    let fast = linear_transposed(x, w, None)
    let slow = matmul(x, w.t())
    assert_eq(fast.shape, [rows, n])
    for i in 0..<(rows * n) {
      assert_eq(fast.data[i], slow.data[i])
    }
  }
}

///|
test "s278 multi-row with a tracking weight still records and sends gradients to both operands" {
  // rows = 4 lies inside the fast range, so only the `!tracks` gate keeps this on
  // the traced route. If the gate is dropped, y.requires_grad becomes false and
  // backward fails. Closed forms: dX[r,p] = sum_j g[r,j] * W[j,p],
  // dW[j,p] = sum_r g[r,j] * x[r,p] with g[r,j] = r - j.
  let rows : Int32 = 4
  let k : Int32 = 3
  let n : Int32 = 5
  let xd = Array::makei(rows * k, i => (i * 5 % 7).to_double() * 0.25 - 0.75)
  let wd = Array::makei(n * k, i => (i * 7 % 11).to_double() * 0.125 - 0.5)
  let gd = Array::makei(rows * n, i => (i / n - i % n).to_double())
  let x = s278_tensor([rows, k], xd, true)
  let w = s278_tensor([n, k], wd, true)
  let y = linear_transposed(x, w, None)
  assert_true(y.requires_grad)
  y.backward_with(s278_tensor([rows, n], gd, false))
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

///|
test "s278 rank-3 multi-row outside no_grad keeps its shape and matches matmul bit for bit" {
  // [2, 3, 7] flattens to 6 rows (inside 1..32) and must come back as [2, 3, 13].
  let k : Int32 = 7
  let n : Int32 = 13
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.37 - 2.1)
  let bd = Array::makei(n, i => (i.to_double() - 4.0) * 0.5)
  let xd = Array::makei(2 * 3 * k, i => (i * 11 % 7).to_double() * 0.71 - 1.3)
  let x = s278_tensor([2, 3, k], xd, false)
  let w = s278_tensor([n, k], wd, false)
  let b = s278_tensor([n], bd, false)
  let fast = linear_transposed(x, w, Some(b))
  let flat = s278_tensor([6, k], xd, false)
  let slow = add(matmul(flat, w.t()), b)
  assert_eq(fast.shape, [2, 3, n])
  for i in 0..<(2 * 3 * n) {
    assert_eq(fast.data[i], slow.data[i])
  }
}
