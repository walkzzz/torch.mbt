///|
/// S151: `batch_norm` 对所有空批形状给出「没有统计量」的明确结果。
///
/// 旧实现按 `[N, C, H, W]` 手写循环，`per_channel = N*H*W` 为 0 时 `sum / per_channel`
/// 是 `0/0 = NaN`，均值与方差都成了 NaN。它当时「看起来没问题」，只因为输出缓冲
/// 本身是空的，NaN 没有元素可写——那不是处理了空批，是没地方写出错误。
///
/// 现在 `per_channel == 0` 直接返回同形状的空张量。三种情形都要覆盖：
/// `N = 0`（最常见：最后一批不满）、`H = 0`、`W = 0`（形状退化）。

///|
test "an empty batch returns an empty tensor of the same shape, without panicking" {
  let g = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let b = @tensor.Tensor::from_data([0.0, 0.0], [2])
  let shapes : Array[Array[Int32]] = [[0, 2, 2, 2], [1, 2, 0, 3], [1, 2, 3, 0]]
  let got = []
  for shape in shapes {
    let x = @tensor.zeros(shape)
    let y = batch_norm(x, g, b)
    got.push((y.shape, y.numel()))
  }
  assert_eq(got, [([0, 2, 2, 2], 0), ([1, 2, 0, 3], 0), ([1, 2, 3, 0], 0)])
}

///|
test "an empty batch's gradient puts zero into gamma and beta, and nothing into input" {
  let g = @tensor.Tensor::from_data([1.0, 1.0], [2], requires_grad=true)
  let b = @tensor.Tensor::from_data([0.0, 0.0], [2], requires_grad=true)
  let x = @tensor.zeros([0, 2, 2, 2], requires_grad=true)
  let y = batch_norm(x, g, b)
  assert_eq(y.numel(), 0)
  let loss = sum(y)
  loss.backward()
  // 没有样本，仿射参数的梯度必须是 0 而不是 NaN；输入梯度为空。
  assert_eq(g.grad.unwrap(), [0.0, 0.0])
  assert_eq(b.grad.unwrap(), [0.0, 0.0])
  assert_eq(x.grad.unwrap().length(), 0)
}

///|
test "a non-empty batch is untouched by the empty-batch branch" {
  let g = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let b = @tensor.Tensor::from_data([0.0, 0.0], [2])
  // 单样本、单像素：均值就是它自己，方差为 0，输出必须全 0（eps 只影响分母）。
  let x = @tensor.Tensor::from_data([3.0, -5.0], [1, 2, 1, 1])
  let y = batch_norm(x, g, b)
  assert_eq(y.shape, [1, 2, 1, 1])
  assert_eq(y.data, [0.0, 0.0])
}
