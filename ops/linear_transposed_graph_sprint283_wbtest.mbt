///|
/// S283 / 0.1.438：`linear_transposed` 记录路径成为带独立反向的图节点
///
/// 0.1.437 以前免转置只对「本次调用不记录」开放，训练/梯度开着时仍回退
/// `matmul(x, w.t())`，每次前向都物化整张 `[in, out]` 转置。0.1.438 起
/// `rows <= 32` 与 `rows >= 65` 直接走 `tracked_output` + 自写 VJP：
/// `dX = G @ W`、`dW = Gᵀ @ X`，权重始终按 `[out, in]` 原位读，不生成 `Wᵀ`。
/// 判据：前向与 `matmul(x,w.t())(+b)` 逐位相同；`dX` 与闭式逐位相同，`dW` 因复用\n/// `matmul_kernel` 的 4x4 tile + 余数 `dot_transposed` 组合，按 `1e-12` 相对容差核对闭式；
/// `no_grad` 仍不建图；冻结权重只给 `x` 回梯度。

///|
fn s283_close(got : Double, want : Double) -> Bool {
  (got - want).abs() <= 1.0e-12 * (1.0 + want.abs())
}

///|
fn s283_tensor(
  shape : Array[Int32],
  data : Array[Double],
  rg : Bool,
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=rg)
}

///|
test "s283 recorded linear_transposed small rows matches matmul and closed-form VJP" {
  // rows=9 (two 4-row blocks + 1), n=7 (4+3), k=5 (4+1): every tile path and
  // every remainder path is exercised in one shape. Values are non-dyadic so a
  // wrong index or wrong accumulation order changes the last bits.
  let rows : Int32 = 9
  let n : Int32 = 7
  let k : Int32 = 5
  let xd = Array::makei(rows * k, i => (i * 11 % 7).to_double() * 0.71 - 1.3)
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.37 - 2.1)
  let bd = Array::makei(n, i => (i.to_double() - 3.0) * 0.25)
  let gd : Array[Double] = Array::makei(rows * n, i => {
    (i * 5 % 11 - 5).to_double()
  })
  let x = s283_tensor([rows, k], xd, true)
  let w = s283_tensor([n, k], wd, true)
  let b = s283_tensor([n], bd, true)
  let y = linear_transposed(x, w, Some(b))
  assert_true(y.requires_grad)
  let want_y = add(matmul(x, w.t()), b)
  assert_eq(y.shape, [rows, n])
  for i in 0..<(rows * n) {
    assert_eq(y.data[i], want_y.data[i])
  }
  y.backward_with(s283_tensor([rows, n], gd, false))
  let gx = x.grad.unwrap()
  let gw = w.grad.unwrap()
  let gb = b.grad.unwrap()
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
      assert_true(s283_close(gw[j * k + p], want))
    }
  }
  for j in 0..<n {
    let mut want = 0.0
    for r in 0..<rows {
      want = want + gd[r * n + j]
    }
    assert_eq(gb[j], want)
  }
}

///|
test "s283 recorded linear_transposed 65+ rows restores rank and sends exact gradients" {
  // [6, 11, 7] flattens to 66 rows (>= 65, 4-row block + 2 remainder rows);
  // n=9, k=7 cover 4-row/4-col tiles plus remainders in the weight gradient.
  let rows : Int32 = 66
  let n : Int32 = 9
  let k : Int32 = 7
  let xd = Array::makei(rows * k, i => {
    (i * 11 % 7).to_double() * 0.71 - 1.3 + (i / k).to_double() * 0.0625
  })
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.37 - 2.1)
  let bd = Array::makei(n, i => (i.to_double() - 4.0) * 0.5)
  let gd : Array[Double] = Array::makei(rows * n, i => {
    (i * 3 % 13 - 6).to_double()
  })
  let x = s283_tensor([6, 11, k], xd, true)
  let w = s283_tensor([n, k], wd, true)
  let b = s283_tensor([n], bd, true)
  let y = linear_transposed(x, w, Some(b))
  assert_eq(y.shape, [6, 11, n])
  let flat_x = s283_tensor([rows, k], xd, false)
  let want_y = add(matmul(flat_x, w.t()), b).reshape([6, 11, n])
  for i in 0..<(rows * n) {
    assert_eq(y.data[i], want_y.data[i])
  }
  y.backward_with(s283_tensor([6, 11, n], gd, false))
  let gx = x.grad.unwrap()
  let gw = w.grad.unwrap()
  let gb = b.grad.unwrap()
  assert_eq(gx.length(), rows * k)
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
      assert_true(s283_close(gw[j * k + p], want))
    }
  }
  for j in 0..<n {
    let mut want = 0.0
    for r in 0..<rows {
      want = want + gd[r * n + j]
    }
    assert_eq(gb[j], want)
  }
}

///|
test "s283 linear_transposed no_grad on the direct route stays a leaf" {
  // x and w both require grad, but no_grad must switch the graph off without
  // switching off the copy-free route (rows=80 is in the tiled range).
  let rows : Int32 = 80
  let n : Int32 = 13
  let k : Int32 = 7
  let xd = Array::makei(rows * k, i => (i * 11 % 7).to_double() * 0.25 - 0.5)
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.125 - 1.0)
  let bd = Array::makei(n, i => (i.to_double() - 4.0) * 0.5)
  let x = s283_tensor([rows, k], xd, true)
  let w = s283_tensor([n, k], wd, true)
  let b = s283_tensor([n], bd, true)
  let y = @core.no_grad(() => linear_transposed(x, w, Some(b)))
  assert_false(y.requires_grad)
  assert_eq(y.graph_size(), 1)
  let expect = @core.no_grad(() => add(matmul(x, w.t()), b))
  for i in 0..<(rows * n) {
    assert_eq(y.data[i], expect.data[i])
  }
}

///|
test "s283 linear_transposed direct VJP skips a frozen weight" {
  // Only x requires grad: the custom node still computes x's gradient from the
  // same VJP, while acc_grad must leave the frozen weight untouched.
  let rows : Int32 = 8
  let n : Int32 = 7
  let k : Int32 = 5
  let xd = Array::makei(rows * k, i => (i * 11 % 7).to_double() * 0.5 - 1.0)
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.25 - 2.0)
  let gd : Array[Double] = Array::makei(rows * n, i => {
    (i * 5 % 11 - 5).to_double()
  })
  let x = s283_tensor([rows, k], xd, true)
  let w = s283_tensor([n, k], wd, false)
  let y = linear_transposed(x, w, None)
  assert_true(y.requires_grad)
  y.backward_with(s283_tensor([rows, n], gd, false))
  let gx = x.grad.unwrap()
  for r in 0..<rows {
    for p in 0..<k {
      let mut want = 0.0
      for j in 0..<n {
        want = want + gd[r * n + j] * wd[j * k + p]
      }
      assert_eq(gx[r * k + p], want)
    }
  }
  assert_true(w.grad is None)
}

///|
test "s283 linear_transposed direct node invalidates a graph when weight changes" {
  // The custom node registers both operands as parents, so an in-place write to
  // the weight after the forward must make backward refuse the stale graph.
  let rows : Int32 = 4
  let n : Int32 = 3
  let k : Int32 = 3
  let x = s283_tensor([rows, k], Array::make(rows * k, 1.0), false)
  let w = s283_tensor([n, k], Array::make(n * k, 2.0), true)
  let y = linear_transposed(x, w, None)
  w.set_at([0, 0], 99.0)
  let refused = try {
    y.backward_with(s283_tensor([rows, n], Array::make(rows * n, 1.0), false))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(refused)
}
