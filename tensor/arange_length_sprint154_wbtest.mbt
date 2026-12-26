///|
/// S154: `arange` 的长度算完之后直接 `ceil(...).to_int()`，而长度是 `Int32`。
///
/// `arange(0.0, 4.0e9)` 要 40 亿个元素——`Int32` 装不下。`to_int()` 把
/// `4.0e9` 回绕成 `-294967296`（`4e9 - 2^32`），随后 `Tensor::from_owned` 调
/// `@core.numel([-294967296])`，报的是 **`negative dimension in shape`**：
/// 文案指向「形状里有负数」，可调用方从头到尾没给过形状，它给的是区间和步长。
///
/// 这不是「没拦住」，是**拦错了地方、说错了原因**。更坏的一半在另一种回绕方向：
/// 若回绕成正数（例如 `1.0e10` → `1410065408`），`numel` 会认为形状完全合法，
/// 于是真的去分配一个十几 GB 的数组——一个写在参数里的量词错误，被读成一次合法的大分配。
///
/// 判据：长度必须在 `numel_limit`（`core/shape.mbt`，`Int32` 上限）之内，且计算结果
/// 必须是有限值（`(end - start)` 自己也可能溢出成 `+inf`，那时 `ceil(inf).to_int()`
/// 没有任何有意义的答案）。
///
/// 这条测试只用 `4.0e9`：它回绕成负数，`numel` 直接拒，不会真的分配。
/// 正回绕那一侧（`1.0e10`）写成论证而不是用例——**一条会尝试分配 11 GB 的红测试
/// 不是证据，是事故。**

///|
test "arange refuses a length it cannot represent, instead of blaming the shape" {
  let msg = try {
    ignore(arange(0.0, 4.0e9))
    ""
  } catch {
    e => e.to_str()
  }
  // 旧实现给的是 `InvalidArgument: negative dimension in shape`——一个调用方
  // 从未提供过的对象被当成了错误来源。
  assert_eq(
    msg, "InvalidArgument: arange range needs 4000000000 elements, above the 2147483647 limit",
  )
}

///|
test "the largest length that still fits keeps working" {
  // 0..<2147483647 会真的分配 2G 元素，测不起；用步长把它压回可测的规模，
  // 但**长度**仍按 `(end - start) / step` 算：3141.0 / 0.001 是 3141000。
  let t = arange(0.0, 3141.0, step=0.001)
  assert_eq(t.shape, [3141000])
  // 上界本身不该被误伤：`(2147483647.0)` 是允许的长度，`+1` 才是拒绝线。
  // 这里只断言区间计算没被新判据改坏（真实断言在上面那条与下面的空区间）。
  assert_true(t.data[3140999] < 3141.0)
  assert_eq(arange(0.0, 0.0).shape, [0])
}
