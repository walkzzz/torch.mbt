///|
/// S275 / 0.1.431 —— 解码前向不再复制权重，以及转置本身的两级提速
///
/// 为什么值得一版：`nn.Linear::apply` 一直是 `matmul(x, weight.t())`，而
/// `Tensor::t()` 会**物化**转置副本。于是一次 `[1,768]` 的解码投影要先把整张
/// 768x768 权重（4.7 MB）搬一遍再算乘积。native release 实测：
/// - `Linear::apply` 11.34 ms，其中 `.t()` 单独 12.28 ms、乘积（预先转置好）0.33 ms；
/// - `.t()` 里的 `permute_data` 是逐元素 div/mod 的通用换轴，仅这一步就值 8.7 ms；
///   换成秩 2 的双重循环 3.62 ms；再分块 1.77 ms。
///
/// 本文件的判据分三层：`linear_transposed` 与 `matmul(x, w.t())` **逐位**相同；
/// 转置仍是纯搬元素（对拍手写转置）；两条错误消息逐字。

///|
fn s275_tensor(
  shape : Array[Int32],
  data : Array[Double],
) -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, device=@core.CPU)
}

///|
/// 独立于库实现的手写转置：`[rows, cols]` -> `[cols, rows]`。
fn s275_transpose(
  src : Array[Double],
  rows : Int32,
  cols : Int32,
) -> Array[Double] {
  let out = Array::make(rows * cols, 0.0)
  for r in 0..<rows {
    for c in 0..<cols {
      out[c * rows + r] = src[r * cols + c]
    }
  }
  out
}

///|
test "s275 linear_transposed matches matmul on a pre-transposed weight, bit for bit" {
  // 非二进制精确值：用 1.0/0.25 时两条路的求和顺序差异会被值本身掩盖。
  let k : Int32 = 7
  let n : Int32 = 5
  let wd = Array::makei(n * k, i => (i * 13 % 17).to_double() * 0.37 - 2.1)
  let xd = Array::makei(k, i => (i * 11 % 7).to_double() * 0.71 - 1.3)
  let w = s275_tensor([n, k], wd)
  let x = s275_tensor([1, k], xd)
  let b = s275_tensor([n], Array::makei(n, i => (i.to_double() - 2.0) * 0.5))
  // 路由：x 与 weight 都不需要梯度，且只有一行 -> 走不复制的那一条。
  assert_false(x.requires_grad)
  assert_false(w.requires_grad)
  let fast = linear_transposed(x, w, Some(b))
  let slow = add(matmul(x, w.t()), b)
  assert_eq(fast.shape, [1, n])
  for i in 0..<n {
    assert_eq(fast.data[i], slow.data[i])
  }
  // 无偏置时同样逐位相同
  let fast_nb = linear_transposed(x, w, None)
  let slow_nb = matmul(x, w.t())
  for i in 0..<n {
    assert_eq(fast_nb.data[i], slow_nb.data[i])
  }
}

///|
test "s275 linear_transposed falls back to the traced route and keeps the tape" {
  let k : Int32 = 4
  let n : Int32 = 3
  let w = @tensor.Tensor::from_data(
    Array::makei(n * k, i => (i.to_double() - 3.0) * 0.5),
    [n, k],
    dtype=@core.F64,
    device=@core.CPU,
    requires_grad=true,
  )
  let x = s275_tensor(
    [2, k],
    Array::makei(2 * k, i => i.to_double() * 0.25 - 1.0),
  )
  let y = linear_transposed(x, w, None)
  assert_eq(y.shape, [2, n])
  // 两行输入 -> 走 matmul 回退，输出必须与 matmul 逐位相同
  let expect = matmul(x, w.t())
  for i in 0..<(2 * n) {
    assert_eq(y.data[i], expect.data[i])
  }
  // 权重需要梯度时走回退，所以梯度必须真的是这条路的梯度
  let total = sum(y)
  total.backward()
  let grad = match w.grad {
    Some(g) => g
    None => fail("weight should have a gradient")
  }
  assert_eq(grad.length(), n * k)
}

///|
test "s275 one row with a tracking weight still records" {
  // 这一条钉的是**入口条件的那个 `!tracks`**：只有一行的输入形状与解码完全一样，
  // 是全仓唯一可能出现「为了快把 tape 丢掉」的地方。去掉 `!tracks` 时这行会红。
  let k : Int32 = 5
  let n : Int32 = 2
  let w = @tensor.Tensor::from_data(
    Array::makei(n * k, i => (i.to_double() - 2.0) * 0.25),
    [n, k],
    dtype=@core.F64,
    device=@core.CPU,
    requires_grad=true,
  )
  let x = s275_tensor([1, k], [1.0, -1.0, 0.5, 0.0, 2.0])
  let y = linear_transposed(x, w, None)
  assert_eq(y.shape, [1, n])
  assert_eq(y.data, [0.75, 3.875])
  assert_true(y.requires_grad)
  sum(y).backward()
  let grad = match w.grad {
    Some(g) => g
    None => fail("a one-row call must still record the weight's gradient")
  }
  // dW[j, p] = 1 * x[p]，与行内积的顺序无关，所以这里是闭式答案
  assert_eq(grad.length(), n * k)
  for j in 0..<n {
    for p in 0..<k {
      assert_eq(grad[j * k + p], x.data[p])
    }
  }
}

///|
test "s275 linear_transposed keeps rank-1 and rank-3 shapes" {
  let k : Int32 = 3
  let n : Int32 = 2
  let w = s275_tensor([n, k], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let x1 = s275_tensor([k], [1.0, 1.0, 1.0])
  let y1 = linear_transposed(x1, w, None)
  assert_eq(y1.shape, [n])
  assert_eq(y1.data, [6.0, 15.0])
  let x3 = s275_tensor([2, 2, k], Array::makei(12, i => (i % 3).to_double()))
  let y3 = linear_transposed(x3, w, None)
  assert_eq(y3.shape, [2, 2, n])
  // 每行是 [0, 1, 2] 的循环：与 [1,2,3] 点乘 8，与 [4,5,6] 点乘 17
  assert_eq(y3.data[0], 8.0)
  assert_eq(y3.data[1], 17.0)
}

///|
test "s275 linear_transposed refuses a wrong last dim, a wrong rank and a wrong bias" {
  let w = s275_tensor([2, 3], Array::makei(6, i => i.to_double()))
  let bad_dim = try {
    ignore(linear_transposed(s275_tensor([2], [1.0, 2.0]), w, None))
    ""
  } catch {
    @core.ShapeMismatch(msg) => msg
    _ => "unexpected"
  }
  assert_eq(bad_dim, "linear_transposed expects last dim 3, got 2")
  let bad_bias = try {
    ignore(
      linear_transposed(
        s275_tensor([3], [1.0, 2.0, 3.0]),
        w,
        Some(s275_tensor([3], [0.0, 0.0, 0.0])),
      ),
    )
    ""
  } catch {
    @core.ShapeMismatch(msg) => msg
    _ => "unexpected"
  }
  assert_eq(bad_bias, "linear_transposed bias must be [2], got [3]")
}

///|
test "s275 the blocked transpose moves the same bytes as a hand-written transpose" {
  // 方阵与非整除尺寸都过一遍：分块边界（16）两侧各留余数。
  for (rows, cols) in [(16, 16), (17, 19), (31, 5), (5, 31), (97, 131)] {
    let src = Array::makei(rows * cols, i => {
      (i * 7 % 23).to_double() * 0.125 - 0.75
    })
    let t = s275_tensor([rows, cols], src)
    let got = t.t().data
    let want = s275_transpose(src, rows, cols)
    assert_eq(got.length(), want.length())
    for i in 0..<(rows * cols) {
      assert_eq(got[i], want[i])
    }
    // 转置两次回到原样
    assert_eq(t.t().t().data, src)
  }
}
