///|
/// S155: `view.mbt` 里另有一份 `numel` —— 未经校验的 `Int32` 累乘。
///
/// `core/shape.mbt` 的 `numel` 在 0.1.216 就改成了「`Int64` 累乘 + 越限抛错」：
/// `[65536, 65536]` 的乘积是 `2^32`，在 `Int32` 里回绕成 `0`，于是「形状说四十亿、
/// 缓冲区为空」的张量能造出来，而 `from_data` 的长度校验用了同一个回绕值，查不出来。
///
/// 但 `tensor/view.mbt` 的 `numel_of` 是同一判据的另一份实现，**没有跟着改**。
/// 它挡在 `reshape` 的长度校验前面：`numel_of(target) != self.numel()` 用的是回绕后的
/// 乘积，于是 `[65536, 65536]` 与 `[0]` 的 `numel` 都算成 `0`，两者相等，**校验通过**。
///
/// 用户能构造出来：`zeros([0]).reshape([65536, 65536])` 拿到一个形状声称四十亿、
/// 缓冲区长度为 0 的张量；再对它调 `numel()` 会抛 `needs 4294967296 elements`——
/// 同一个对象，`reshape` 说合法、`numel` 说非法。
///
/// `cat` 的 `total` 是 `Int32` 累加，同一族：四个 `[2^30, 0]`（`numel` 为 0，
/// 实际不占内存）拼起来的首轴本应是 `2^32`，回绕成 `0`，`numel_of([0, 0])` 也是 `0`，
/// 于是静默返回一个 `[0, 0]` 的空张量。

///|
fn reshape_message(t : Tensor, shape : Array[Int32]) -> String {
  try {
    t.reshape(shape) |> ignore
    ""
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "other error kind"
  }
}

///|
fn cat_message(tensors : Array[Tensor]) -> String {
  try {
    cat(tensors) |> ignore
    ""
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "other error kind"
  }
}

///|
test "s155 reshape rejects a shape whose product wraps to numel" {
  let empty = zeros([0])
  let msg = reshape_message(empty, [65536, 65536])
  assert_true(msg.contains("4294967296"))
  assert_true(msg.contains("2147483647"))
}

///|
/// 同一条判据的另一个入口：`cat` 把各块的首轴用 `Int32` 加起来。
test "s155 cat rejects a leading axis that wraps" {
  let a = zeros([1073741824, 0])
  let b = zeros([1073741824, 0])
  let c = zeros([1073741824, 0])
  let d = zeros([1073741824, 0])
  let msg = cat_message([a, b, c, d])
  assert_true(msg.contains("4294967296"))
}

///|
/// 合法路径一个字都不该变：`numel` 分担得起的形状照旧通过。
test "s155 legal reshape and cat unchanged" {
  let t = zeros([2, 3])
  assert_eq(t.reshape([6]).shape, [6])
  assert_eq(t.reshape([3, 2]).shape, [3, 2])
  let joined = cat([zeros([2, 3]), zeros([1, 3])])
  assert_eq(joined.shape, [3, 3])
  assert_eq(joined.numel(), 9)
  // 首轴为 0 的块仍然合法（空拼接不该被上面的判据误伤）。
  let empties = cat([zeros([0, 3]), zeros([2, 3])])
  assert_eq(empties.shape, [2, 3])
}
