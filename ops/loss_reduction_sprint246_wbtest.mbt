///|
/// S246 / G08 收尾：`reduction` 的三个取值，五个损失各一遍。
///
/// 此前五个损失只返回标量均值，`reduction` 完全没有入口：批次里想给样本加权、想拿到
/// 逐样本损失做难例挖掘、想自己按 token 数归一，都得先手工拆开 logits 再自己算，
/// 而"自己算"那一步的梯度往往就断了。
///
/// 三个取值共用同一个未归约缓冲区（`reduce_loss`），所以"少一个参数"和"换一种汇总"
/// 不会变成三份实现：`mean` 是默认值，不传参数的老调用逐字节不变。

///|
fn ce_two_class() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  // [N=3, C=2]，两类的 logits 差值决定 loss；target = [0, 1, 0]。
  let logits = @tensor.Tensor::from_data(
    [2.0, 0.5, 0.5, 2.0, 1.0, 1.0],
    [3, 2],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([0.0, 1.0, 0.0], [3])
  (logits, target)
}

///|
test "s246 cross_entropy reduction=none returns one value per sample" {
  let (logits, target) = ce_two_class()
  let per = cross_entropy(logits, target, reduction="none")
  assert_eq(per.shape.length(), 1)
  assert_eq(per.shape[0], 3)
  // mean 就是这三项的算术平均，所以两者必须对得上。
  let m = cross_entropy(logits, target)
  let manual = (per.data[0] + per.data[1] + per.data[2]) / 3.0
  assert_true((manual - m.data[0]).abs() < 1.0e-6)
}

///|
test "s246 cross_entropy reduction=sum is the mean times the valid count" {
  let (logits, target) = ce_two_class()
  let sum = cross_entropy(logits, target, reduction="sum")
  let mean = cross_entropy(logits, target)
  assert_true((sum.data[0] - mean.data[0] * 3.0).abs() < 1.0e-6)
}

///|
test "s246 reduction=none keeps ignored samples at zero, not at NaN" {
  let (logits, _) = ce_two_class()
  let padded = @tensor.Tensor::from_data([0.0, -100.0, 0.0], [3])
  let per = cross_entropy(logits, padded, ignore_index=-100, reduction="none")
  assert_eq(per.data[1], 0.0)
  // And the mean divides by the two surviving samples, not by three.
  let mean = cross_entropy(logits, padded, ignore_index=-100)
  let manual = (per.data[0] + per.data[2]) / 2.0
  assert_true((manual - mean.data[0]).abs() < 1.0e-6)
}

///|
test "s246 reduction=none scales each row of the gradient by its own value" {
  let (logits, target) = ce_two_class()
  let per = cross_entropy(logits, target, reduction="none")
  let seed = @tensor.Tensor::from_data([1.0, 0.0, 2.0], [3])
  per.backward_with(seed)
  let g = logits.grad.unwrap()
  // Row 1 was weighted 0, so its two entries carry no gradient at all.
  assert_eq(g[2], 0.0)
  assert_eq(g[3], 0.0)
  assert_true(g[0] != 0.0)
  assert_true(g[4] != 0.0)
}

///|
test "s246 nll_loss honours all three reductions" {
  let log_probs = @tensor.Tensor::from_data(
    [-0.1, -2.4, -2.0, -0.2],
    [2, 2],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([1.0, 0.0], [2])
  let per = nll_loss(log_probs, target, reduction="none")
  assert_eq(per.shape[0], 2)
  assert_true((per.data[0] - 2.4).abs() < 1.0e-6)
  assert_true((per.data[1] - 2.0).abs() < 1.0e-6)
  let sum = nll_loss(log_probs, target, reduction="sum")
  assert_true((sum.data[0] - 4.4).abs() < 1.0e-6)
  let mean = nll_loss(log_probs, target)
  assert_true((mean.data[0] - 2.2).abs() < 1.0e-6)
}

///|
test "s246 mse reduction=none keeps the element shape" {
  let pred = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([1.0, 4.0, 3.0, 6.0], [2, 2])
  let per = mse_loss(pred, target, reduction="none")
  assert_eq(per.shape.length(), 2)
  assert_eq(per.data[0], 0.0)
  assert_eq(per.data[1], 4.0)
  let mean = mse_loss(pred, target)
  assert_eq(mean.data[0], 2.0)
  let sum = mse_loss(pred, target, reduction="sum")
  assert_eq(sum.data[0], 8.0)
}

///|
test "s246 bce reduction=none is elementwise and sums to the mean times numel" {
  let pred = @tensor.Tensor::from_data([0.5, 0.9], [2], requires_grad=true)
  let target = @tensor.Tensor::from_data([1.0, 0.0], [2])
  let per = bce_loss(pred, target, reduction="none")
  assert_eq(per.shape[0], 2)
  let mean = bce_loss(pred, target)
  let sum = bce_loss(pred, target, reduction="sum")
  assert_true(((per.data[0] + per.data[1]) / 2.0 - mean.data[0]).abs() < 1.0e-6)
  assert_true((sum.data[0] - mean.data[0] * 2.0).abs() < 1.0e-6)
}

///|
test "s246 bce_with_logits reduction=none is elementwise" {
  let logits = @tensor.Tensor::from_data([0.0, 2.0], [2], requires_grad=true)
  let target = @tensor.Tensor::from_data([1.0, 0.0], [2])
  let per = bce_with_logits_loss(logits, target, reduction="none")
  assert_eq(per.shape[0], 2)
  assert_true(per.data[0] > 0.0)
  let sum = bce_with_logits_loss(logits, target, reduction="sum")
  assert_true((sum.data[0] - (per.data[0] + per.data[1])).abs() < 1.0e-6)
}

///|
test "s246 none scales each element of the bce gradient by its own value" {
  // This is the case the whole `none` mode exists for: per-sample weighting.
  // A gradient that reads only `g[0]` still trains, still converges, and is
  // wrong for every element after the first -- so the assertion has to look at
  // an element whose upstream value differs from element 0's.
  let logits = @tensor.Tensor::from_data([0.0, 2.0], [2], requires_grad=true)
  let target = @tensor.Tensor::from_data([1.0, 0.0], [2])
  let per = bce_with_logits_loss(logits, target, reduction="none")
  let seed = @tensor.Tensor::from_data([1.0, 3.0], [2])
  per.backward_with(seed)
  let g = logits.grad.unwrap()
  // d/dx = sigmoid(x) - t, times that element's seed.
  let s0 = 1.0 / (1.0 + @math.exp(0.0)) - 1.0
  let s1 = 1.0 / (1.0 + @math.exp(-2.0)) - 0.0
  assert_true((g[0] - s0 * 1.0).abs() < 1.0e-6)
  assert_true((g[1] - s1 * 3.0).abs() < 1.0e-6)
  // Reading `g[0]` twice would land element 1 on `s1 * 1.0`, off by 3x.
  assert_true((g[1] - s1).abs() > 1.0e-3)
}

///|
test "s246 an unknown reduction is refused instead of silently meaning mean" {
  let (logits, target) = ce_two_class()
  let err = try {
    ignore(cross_entropy(logits, target, reduction="average"))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("loss reduction must be one of mean/sum/none"))
}
