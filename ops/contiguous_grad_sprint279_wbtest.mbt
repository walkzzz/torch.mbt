///|
/// S279 / 0.1.434：`Tensor::contiguous()` 不再在图中间断链
///
/// Issue #6（N-G12）：`contiguous()` 被实现成一次普通的 `from_data(data.copy())`，
/// 既没有把输入登记为 parent，也没有透传 `grad_fn`，于是
/// `matmul(w, x.t()).transpose(0, 1).contiguous()` 在这里悄悄变成叶子：
/// `requires_grad = false`，`backward()` 抛 `backward() called on a tensor that
/// does not require grad`。0.1.219 已把 `copy()` 改成「独立缓冲 + 接链路」，
/// 本版让 `contiguous()` 直接复用 `copy()`：保留 `requires_grad`、登记 parent、
/// 转发上游梯度；`no_grad` 下仍不记录。要独立缓冲且断链请用 `detach().copy()`。

///|
test "s279 contiguous after matmul and transpose keeps requires_grad and sends gradients home" {
  // Issue #6 的五行探针：w 要梯度、x 不要梯度，matmul(w, x^T) 的结果接得住，
  // transpose 是复制视图也接得住，contiguous 必须同样接得住。
  let w = @tensor.Tensor::from_data(
    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0],
    [3, 4],
    requires_grad=true,
  )
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [
    2, 4,
  ])
  let y = matmul(w, x.t())
  assert_true(w.requires_grad)
  assert_false(x.requires_grad)
  assert_true(y.requires_grad)
  let yt = y.transpose(0, 1)
  assert_true(yt.requires_grad)
  let z = yt.contiguous()
  assert_true(z.requires_grad)
  assert_eq(z.shape, [2, 3])
  // z -> yt -> y -> w，以及 y 的另一个 parent x（即使 x 不要梯度也会被链上）。
  assert_eq(z.graph_size(), 5)
  sum(z).backward()
  match w.grad_tensor() {
    Some(g) => {
      // sum(y^T) = sum(y)；y[i,k] = sum_j w[i,j] * x[k,j]，所以
      // dL/dw[i,j] = sum_k x[k,j] = [6, 8, 10, 12]，三行相同。
      let expected = [
        6.0, 8.0, 10.0, 12.0, 6.0, 8.0, 10.0, 12.0, 6.0, 8.0, 10.0, 12.0,
      ]
      for i in 0..<12 {
        assert_eq(g.data[i], expected[i])
      }
    }
    None => assert_true(false)
  }
}

///|
test "s279 contiguous of a transposed view forwards non-unit gradients elementwise" {
  // 权重不是 1，且矩阵矩形：dX[i,j] = W^T[j,i]，转错轴或丢一项都会在具体位置红。
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  let wt = @tensor.Tensor::from_data([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [
    3, 2,
  ])
  let c = x.transpose(0, 1).contiguous()
  assert_eq(c.shape, [3, 2])
  assert_true(c.requires_grad)
  sum(mul(c, wt)).backward()
  match x.grad_tensor() {
    Some(g) => {
      let expected = [10.0, 30.0, 50.0, 20.0, 40.0, 60.0]
      for i in 0..<6 {
        assert_eq(g.data[i], expected[i])
      }
    }
    None => assert_true(false)
  }
}

///|
test "s279 contiguous under no_grad stays an unlinked plain copy" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let c = @core.no_grad(() => x.contiguous())
  assert_false(c.requires_grad)
  assert_eq(c.graph_size(), 1)
}

///|
test "s279 contiguous still owns an independent buffer" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let c = x.contiguous()
  assert_true(c.requires_grad)
  c.set_at([0], 99.0)
  assert_eq(x.get1(0), 1.0)
  assert_eq(c.get1(0), 99.0)
}
