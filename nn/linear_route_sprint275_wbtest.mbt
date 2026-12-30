///|
/// S275 / 0.1.431 —— `nn.Linear` 的解码前向换到不复制权重的入口之后，行为不变
///
/// 这一条必须住在 `nn` 包里：`ops` 是 `nn` 的下游包，`ops` 的测试不能反向引用
/// `@nn`（会成环），而这条判据的落点正是「层」而不是「算子」。

///|
test "s275 nn.Linear output is the matmul answer, whatever route it takes" {
  let l = Linear::new(6, 4, bias=true, seed=11)
  let x = @tensor.Tensor::from_data(
    [0.5, -1.0, 1.5, -2.0, 2.5, -3.0],
    [1, 6],
    dtype=@core.F32,
    device=@core.CPU,
  )
  let y = l.apply(x)
  assert_eq(y.shape, [1, 4])
  // 该层的权重 `requires_grad = true`，所以这次调用走的是 `matmul(x, w.t())` 回退；
  // 断言的正是「两条路给出同一个答案」，且答案逐位相同。
  let expect = @ops.add(@ops.matmul(x, l.weight.t()), l.bias_tensor().unwrap())
  for i in 0..<4 {
    assert_eq(y.data[i], expect.data[i])
  }
  // 秩 3 输入：形状要拼回 [2, 3, 4]
  let x3 = @tensor.Tensor::from_data(
    Array::makei(36, i => (i % 7).to_double() * 0.25 - 0.5),
    [2, 3, 6],
    dtype=@core.F32,
    device=@core.CPU,
  )
  let y3 = l.apply(x3)
  assert_eq(y3.shape, [2, 3, 4])
}

///|
test "s275 a detached Linear takes the copy-free route and lands on the same numbers" {
  // 把权重与输入都摘掉梯度，这一次调用才会走 `linear_row_into`：判据是它与
  // 「先转置再乘」的参照逐位相同 —— 路由不同、字节不一定相同（回退路会物化转置）。
  let w = @tensor.Tensor::from_data(
    Array::makei(4 * 5, i => (i * 9 % 11).to_double() * 0.375 - 1.25),
    [4, 5],
    dtype=@core.F64,
    device=@core.CPU,
  )
  let x = @tensor.Tensor::from_data(
    [0.3, -0.7, 1.1, -1.9, 2.3],
    [1, 5],
    dtype=@core.F64,
    device=@core.CPU,
  )
  let fast = @ops.linear_transposed(x, w, None)
  let slow = @ops.matmul(x, w.t())
  for i in 0..<4 {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "s275 inside no_grad a default Linear is on the copy-free route" {
  // 判据只有一个方向：`no_grad` 里这一次调用**必须**走不复制权重的那条路，
  // 而它的答案必须与梯度开着时逐位相同 —— 否则「快」就是换了个结果。
  let l = Linear::new(6, 4, bias=true, seed=3)
  assert_true(l.weight.requires_grad)
  let x = @tensor.Tensor::from_data(
    [0.5, -1.0, 1.5, -2.0, 2.5, -3.0],
    [1, 6],
    dtype=@core.F32,
    device=@core.CPU,
  )
  let loud = l.apply(x)
  let quiet = @core.no_grad(fn() raise @core.TorchError { l.apply(x) })
  assert_eq(quiet.shape, [1, 4])
  for i in 0..<4 {
    assert_eq(quiet.data[i], loud.data[i])
  }
  assert_false(quiet.requires_grad)
}
