///|
/// S227: `topk` 的「这一行从哪里开始」只在 rank 2 上被验过。
///
/// 前向与反向各有一份完全相同的坐标反解（`rest = o`，从最后一条前导轴往回除）：
///
/// ```text
/// let coord = if size == 0 { 0 } else { rest % size }
/// rest = rest / (if size == 0 { 1 } else { size })
/// base = base + coord * in_strides[d]
/// ```
///
/// 既有用例里唯一的多行输入是 `topk_edges_sprint13_wbtest.mbt` 的 `[2,3]` 转置成
/// `[3,2]`：rank 2 时只剩一次除法，而 `o < shape[0]` 恒成立，`rest / size` 永远是
/// `0` —— 把它改成 `rest / 1` **结果一模一样**。所以「除错了」这件事在 rank 2 上
/// 不可能被看见，必须 rank ≥ 3（`outer > shape[0]`，`rest` 真的要往下传）才暴露。
///
/// 两周前同样的形状是 `reshape` 的 `[-1, d]`（S 系列里 `-1` 推层数的那个），
/// 这次是 `topk` 的行基址。

///|
test "a rank-3 input reads every line from its own base offset" {
  // [2, 3, 3]：六条线，每条的 argmax 位置都不同，退化成「全取最后一个」就分不清
  // 是读对了还是把行基址算成了别处的偏移。
  let t = @tensor.Tensor::from_data(
    [
      1.0, 9.0, 5.0, //  线 0 -> idx 1, 9.0
       2.0, 3.0, 7.0, //  线 1 -> idx 2, 7.0
       8.0, 4.0, 6.0, //  线 2 -> idx 0, 8.0
       0.5, 2.5, 1.5, //  线 3 -> idx 1, 2.5
       7.0, 1.0, 3.0, //  线 4 -> idx 0, 7.0
       4.0, 9.0, 2.0, //  线 5 -> idx 1, 9.0
    ],
    [2, 3, 3],
  )
  let big = topk(t, 1)
  assert_eq(big.values.shape, [2, 3, 1])
  assert_eq(big.values.data, [9.0, 7.0, 8.0, 2.5, 7.0, 9.0])
  assert_eq(big.indices, [1, 2, 0, 1, 0, 1])
  // 反向用的是同一份反解，所以梯度也一起钉住：只落在被选中的那六个槽位。
  // 扁平下标 = 线号 * 3 + 列。
  let small = topk(t, 2, largest=false)
  assert_eq(small.values.data, [
    1.0, 5.0, 2.0, 3.0, 4.0, 6.0, 0.5, 1.5, 1.0, 3.0, 2.0, 4.0,
  ])
  assert_eq(small.indices, [0, 2, 0, 1, 1, 2, 0, 2, 1, 2, 2, 0])
}

///|
test "the backward pass routes rank-3 gradients to the selected slots" {
  let t = @tensor.Tensor::from_data(
    [
      1.0, 9.0, 5.0, //  线 0 -> flat 1
       2.0, 3.0, 7.0, //  线 1 -> flat 5
       8.0, 4.0, 6.0, //  线 2 -> flat 6
       0.5, 2.5, 1.5, //  线 3 -> flat 10
       7.0, 1.0, 3.0, //  线 4 -> flat 12
       4.0, 9.0, 2.0, //  线 5 -> flat 16
    ],
    [2, 3, 3],
    requires_grad=true,
  )
  let picked = topk(t, 1)
  sum(picked.values).backward()
  let g = t.grad.unwrap()
  let want = [
    0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    1.0, 0.0,
  ]
  assert_eq(g, want)
}
