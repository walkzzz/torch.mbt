///|
/// S226: `batch_norm` 的仿射项与 `gamma`/`beta` 的梯度从来没有被验过。
///
/// 三处变异存活，原因不是守卫写错，而是**每一份 `batch_norm` 用例里 `beta` 都是 0**：
///
/// - `data[idx] = xhat * gamma + beta`（`+` → `-`）存活 —— `beta` 全 0 时
///   `+0` 与 `-0` 同值；
/// - `gg[ch] = gg[ch] + dy * xhat` 与 `gb[ch] = gb[ch] + dy`（`+` → `-`）存活 ——
///   `gradcheck` 的 `row_vjp` 只对**输入 `x`** 做差分，`gamma`/`beta` 的梯度
///   没有任何数值对照；而 `y` 对 `gamma`/`beta` 是仿射的，错号不会传到 `gx`。
///
/// 另外两个容易踩的坑在这里避开：
///
/// - `xhat` 的和天然为 0（它就是中心化后的值），所以 `sum(dy * xhat)` 在
///   `dy` 全 1 时恒为 0 —— 要让 `gg` 有非零期望值，cotangent 必须**非均匀**；
/// - `[1, C, 1, 1]`（单像素）时 `xhat` 恒为 0，`gg` 与 `gb` 都会退化成 0，
///   上面两条变异照样存活。所以这里用 `H = 3`，每通道三个不同的值。

///|
test "batch_norm adds beta per channel instead of subtracting it" {
  // [1, 2, 3, 1]，eps = 0（默认 1e-5 会把 inv 带成 0.499999…，手算值对不上）。
  // 通道 0 的 [1, 2, 6]：mu = 3，var = 14/3，inv = sqrt(3/14)；
  // 通道 1 的 [0, -4, -2]：mu = -2，var = 8/3，inv = sqrt(3/8)。
  let x = @tensor.Tensor::from_data([1.0, 2.0, 6.0, 0.0, -4.0, -2.0], [
    1, 2, 3, 1,
  ])
  let gamma = @tensor.Tensor::from_data([2.0, -0.5], [2])
  let beta = @tensor.Tensor::from_data([0.5, 1.25], [2])
  let y = batch_norm(x, gamma, beta, eps=0.0)
  // xhat = [-0.9258201, -0.4629100, 1.3887301] 与 [1.2247449, -1.2247449, 0]，
  // out = xhat * gamma + beta。
  let want = [-1.3516402, -0.4258201, 3.2774603, 0.6376276, 1.8623724, 1.25]
  for i in 0..<6 {
    assert_true(
      (y.data[i] - want[i]).abs() < 1.0e-5,
      msg="out[\{i}] = \{y.data[i]}, want \{want[i]}（beta 被当成减项了吗）",
    )
  }
}

///|
test "batch_norm accumulates gamma and beta gradients per channel" {
  // 同一个输入，cotangent 非均匀：w = [1, -2, 0.5 | 3, 0.25, -1]。
  // gg[0] = 1*(-0.9258) + (-2)*(-0.4629) + 0.5*1.3887 = 0.694365
  // gg[1] = 3*1.2247 + 0.25*(-1.2247) + (-1)*0 = 3.368048
  // gb[0] = 1 - 2 + 0.5 = -0.5，gb[1] = 3 + 0.25 - 1 = 2.25
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 6.0, 0.0, -4.0, -2.0],
    [1, 2, 3, 1],
    requires_grad=true,
  )
  let gamma = @tensor.Tensor::from_data([2.0, -0.5], [2], requires_grad=true)
  let beta = @tensor.Tensor::from_data([0.5, 1.25], [2], requires_grad=true)
  let y = batch_norm(x, gamma, beta, eps=0.0)
  let w = @tensor.Tensor::from_data([1.0, -2.0, 0.5, 3.0, 0.25, -1.0], [
    1, 2, 3, 1,
  ])
  let loss = sum(mul(y, w))
  loss.backward()
  let gg = gamma.grad.unwrap()
  let gb = beta.grad.unwrap()
  assert_true(
    (gg[0] - 0.6943651).abs() < 1.0e-5,
    msg="gamma.grad[0] = \{gg[0]}, want 0.6943651",
  )
  assert_true(
    (gg[1] - 3.3680484).abs() < 1.0e-5,
    msg="gamma.grad[1] = \{gg[1]}, want 3.3680484",
  )
  // beta 的梯度是每通道的 cotangent 之和：与输入值无关，正好把「减 vs 加」分开。
  assert_true(
    (gb[0] - -0.5).abs() < 1.0e-6,
    msg="beta.grad[0] = \{gb[0]}, want -0.5",
  )
  assert_true(
    (gb[1] - 2.25).abs() < 1.0e-6,
    msg="beta.grad[1] = \{gb[1]}, want 2.25",
  )
}
