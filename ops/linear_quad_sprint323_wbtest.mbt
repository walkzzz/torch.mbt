///|
/// S323 / 0.1.476 —— `linear_transposed` 的 `rows <= 32` 分支从「逐行扫权重」
/// 换成「四行 × 四行一块复用权重」
///
/// 为什么需要新判据：`linear_row_quad_into` 把内层循环的遍历顺序从
/// 「一行输入走完所有权重行」改成「四行输入共享一遍权重行」，累加器虽然还是
/// 每个输出各自的 `p` 升序单链，但**代码已经是另一段**：块边界、尾部列、
/// 尾部行都是新写的。既有 582 条 ops 用例里，`linear_transposed` 的判据只覆盖了
/// rows = 1 和 33..64 / >= 65 两档（`nn/linear_route_sprint275_wbtest.mbt` 那三条
/// 都在 rows = 1），四行块、两行尾块、单行尾块、以及 `n` 不是 4 的倍数的尾部列
/// **一条都没有**——那正是这次新代码最容易写错的地方。
///
/// 判据一律是「逐位等于 `matmul(x, w.t())`」：这条路本来就是这么定义的
/// （`linear_row_into` 的注释钉了这条等价关系），换成容差就等于放走了 bug。
/// helper 返回 `Result` 而不是用 `assert_eq`：`assert_eq` 抛的是通用 `Error`，
/// 装不进 `raise @core.TorchError` 的 helper 里；返回值里带上是哪一档、第几个元素，
/// 失败时才看得出是块边界还是尾部列。

///|
fn lq_filled(
  shape : Array[Int32],
  seed : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let mut n = 1
  for i in 0..<shape.length() {
    n = n * shape[i]
  }
  @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * seed % 17).to_double() - 8.0) * 0.125),
    shape,
    dtype=@core.F64,
    device=@core.CPU,
  )
}

///|
/// 同一组形状上把 `linear_transposed` 与 `matmul(x, w.t())` 逐位比一遍；
/// `Err` 里写清是哪一档（rows / k / n）和第几个元素。
fn lq_check(rows : Int32, k : Int32, n : Int32) -> Result[Unit, String] {
  let w = lq_filled([n, k], 5) catch {
    e => return Err("fixture raised: \{e.to_str()}")
  }
  let x = lq_filled([rows, k], 3) catch {
    e => return Err("fixture raised: \{e.to_str()}")
  }
  let fast = linear_transposed(x, w, None) catch {
    e => return Err("linear_transposed raised: \{e.to_str()}")
  }
  let slow = matmul(x, w.t()) catch {
    e => return Err("matmul raised: \{e.to_str()}")
  }
  if fast.shape != slow.shape {
    return Err(
      "shape: rows=\{rows} k=\{k} n=\{n} fast=\{@core.shape_to_str(fast.shape)} slow=\{@core.shape_to_str(slow.shape)}",
    )
  }
  let mut i = 0
  while i < rows * n {
    if fast.data[i] != slow.data[i] {
      return Err(
        "bit mismatch at \{i} (row \{i / n}, col \{i % n}) for rows=\{rows} k=\{k} n=\{n}: \{fast.data[i]} vs \{slow.data[i]}",
      )
    }
    i = i + 1
  }
  Ok(())
}

///|
fn lq_or_fail(r : Result[Unit, String]) -> Unit raise @core.TorchError {
  match r {
    Ok(_) => ()
    Err(msg) => raise @core.InvalidArgument(msg)
  }
}

///|
test "s323 four-row block lands bit-for-bit on the matmul answer" {
  // rows = 4 是一整块：`linear_row_quad_into` 的 4x4 主循环单独走完，没有尾块。
  lq_or_fail(lq_check(4, 768, 2048))
}

///|
test "s323 several four-row blocks still land bit-for-bit" {
  // rows = 8 与 32 是 1..8 个整块，主循环重复进入；32 正好是 `rows <= 32` 的上沿。
  lq_or_fail(lq_check(8, 96, 256))
  lq_or_fail(lq_check(32, 64, 128))
}

///|
test "s323 the one-row and two-row tails land bit-for-bit" {
  // rows = 5 是「一块 + 单行尾」，rows = 6 是「一块 + 两行尾」，rows = 7 是
  // 「一块 + 两行尾 + 单行尾」——三种尾块各自都要与 matmul 逐位相同。
  lq_or_fail(lq_check(5, 48, 64))
  lq_or_fail(lq_check(6, 48, 64))
  lq_or_fail(lq_check(7, 48, 64))
}

///|
test "s323 a width that is not a multiple of four lands bit-for-bit" {
  // n = 6 / 10 / 1 让 4x4 主循环提前退出，剩下的列必须由尾部列循环补齐；
  // n = 1 更极端：主循环一次都不进，四行全走尾部列。
  lq_or_fail(lq_check(4, 32, 6))
  lq_or_fail(lq_check(4, 32, 10))
  lq_or_fail(lq_check(4, 32, 1))
  lq_or_fail(lq_check(7, 32, 10))
}

///|
test "s323 bias is added on top of the four-row block without moving a bit" {
  // 块化只换了乘加的遍历顺序，bias 相加仍是 `linear_transposed` 自己的那一段；
  // 这一条钉住「块化之后的输出 + bias」与「matmul 的答案 + bias」同一串数值。
  let rows = 6
  let k = 40
  let n = 12
  let w = lq_filled([n, k], 7)
  let x = lq_filled([rows, k], 11)
  let b = lq_filled([n], 13)
  let fast = linear_transposed(x, w, Some(b))
  let slow = add(matmul(x, w.t()), b)
  assert_eq(fast.shape, [rows, n])
  for i in 0..<(rows * n) {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "s323 a rank-3 input is block-wise on every leading row" {
  // `linear_transposed` 把前导轴摊成 rows，块化是按摊平后的行算的：
  // [2, 3, k] 摊成 6 行，正好是「一块 + 两行尾」。形状还要拼回 [2, 3, n]。
  let k = 24
  let n = 16
  let w = lq_filled([n, k], 9)
  let x = lq_filled([2, 3, k], 15)
  let fast = linear_transposed(x, w, None)
  let slow = matmul(x, w.t())
  assert_eq(fast.shape, [2, 3, n])
  for i in 0..<(2 * 3 * n) {
    assert_eq(fast.data[i], slow.data[i])
  }
}
