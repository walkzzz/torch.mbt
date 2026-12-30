///|
/// S282 / 0.1.437：`concat` 从逐元素 `coords_of` + 步长点积改为按连续块拷贝。
///
/// 判据：前向与反向都与旧实现逐位相同（数据顺序不变、只是搬法变了）。
/// 这里用互不相同的值把「块放在哪」钉死：轴不在首尾（`dim=1` 的
/// `[2,2,3] + [2,1,3]`）、负 `dim`、零长块、rank-1 与空外轴各一条。

///|
test "s282 concat middle axis copies outer blocks in order" {
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    [2, 2, 3],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
    [2, 1, 3],
    requires_grad=true,
  )
  let c = concat(a, b, dim=1)
  assert_eq(c.shape, [2, 3, 3])
  assert_eq(c.data, [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 101.0, 102.0, 103.0, 7.0, 8.0, 9.0, 10.0, 11.0,
    12.0, 104.0, 105.0, 106.0,
  ])
  let w = @tensor.Tensor::from_data(
    [
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
      15.0, 16.0, 17.0, 18.0,
    ],
    [2, 3, 3],
  )
  let loss = sum(mul(c, w))
  loss.backward()
  let ga = match a.grad {
    Some(v) => v
    None => abort("concat produced no gradient for a")
  }
  let gb = match b.grad {
    Some(v) => v
    None => abort("concat produced no gradient for b")
  }
  assert_eq(ga, [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
  ])
  assert_eq(gb, [7.0, 8.0, 9.0, 16.0, 17.0, 18.0])
}

///|
test "s282 concat negative dim copies the trailing axis" {
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    [2, 2, 2],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [51.0, 52.0, 53.0, 54.0],
    [2, 2, 1],
    requires_grad=true,
  )
  let c = concat(a, b, dim=-1)
  assert_eq(c.shape, [2, 2, 3])
  assert_eq(c.data, [
    1.0, 2.0, 51.0, 3.0, 4.0, 52.0, 5.0, 6.0, 53.0, 7.0, 8.0, 54.0,
  ])
  let loss = sum(c)
  loss.backward()
  assert_eq(a.grad, Some([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
  assert_eq(b.grad, Some([1.0, 1.0, 1.0, 1.0]))
}

///|
test "s282 concat zero-length blocks leave the other operand intact" {
  let empty = @tensor.Tensor::from_data([], [2, 0, 3], requires_grad=true)
  let b = @tensor.Tensor::from_data(
    [11.0, 12.0, 13.0, 21.0, 22.0, 23.0],
    [2, 1, 3],
    requires_grad=true,
  )
  let c = concat(empty, b, dim=1)
  assert_eq(c.shape, [2, 1, 3])
  assert_eq(c.data, [11.0, 12.0, 13.0, 21.0, 22.0, 23.0])
  let loss = sum(mul(c, c))
  loss.backward()
  let gb = match b.grad {
    Some(v) => v
    None => abort("concat produced no gradient for b")
  }
  assert_eq(gb, [22.0, 24.0, 26.0, 42.0, 44.0, 46.0])
  let d = concat(b, empty, dim=1)
  assert_eq(d.shape, [2, 1, 3])
  assert_eq(d.data, [11.0, 12.0, 13.0, 21.0, 22.0, 23.0])
  let e = concat(
    @tensor.Tensor::from_data([], [0, 2, 3]),
    @tensor.Tensor::from_data([], [0, 1, 3]),
    dim=1,
  )
  assert_eq(e.shape, [0, 3, 3])
  assert_eq(e.numel(), 0)
}

///|
test "s282 concat rank-one covers unrolled and remainder copy lengths" {
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0],
    [5],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [6.5, 7.5, 8.5, 9.5, 10.5, 11.5],
    [6],
    requires_grad=true,
  )
  let c = concat(a, b)
  assert_eq(c.shape, [11])
  assert_eq(c.data, [1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5])
  let loss = sum(mul(c, @tensor.arange(1.0, 12.0)))
  loss.backward()
  assert_eq(a.grad, Some([1.0, 2.0, 3.0, 4.0, 5.0]))
  assert_eq(b.grad, Some([6.0, 7.0, 8.0, 9.0, 10.0, 11.0]))
}
