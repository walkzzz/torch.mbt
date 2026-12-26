///|
/// S164：`tensor/view.mbt::numel_of` 是第三份、也是最后一份「形状一共多少元素」。
///
/// 它是私有的，只服务两处：`reshape` 的长度校验、`cat` 的缓冲分配。
/// 0.1.320 之前仍是 `n = n * d` 的 Int32 累乘——于是 `zeros([0]).reshape([65536, 65536])`
/// 的校验是 `0 != 0` 为假，**通过**：一个空张量被承认可以变成 2^32 个元素，
/// 直到下游 `@core.numel` 才发现不对。报错点在 reshape 之后，读栈的人先怀疑 reshape 的调用方。
///
/// S155 当时把这条链钉住了，但钉的是「下游会拒」——那是对现状的容忍，不是对判据的要求。
/// 这一版让 reshape 自己拒，`:@core.numel` 不再是唯一那道闸。

///|
fn s164_msg(f : () -> Unit raise) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "other"
  }
}

///|
test "s164 reshape refuses an over-limit target instead of deferring downstream" {
  // 旧行为：校验通过（0 == 0），下游报同一句话但地点在 tracked_output。
  // 新行为：reshape 自己报，且带的是完整的元素数。
  assert_eq(
    s164_msg(fn() raise { zeros([0]).reshape([65536, 65536]) |> ignore }),
    "shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // 非空输入同样在这里就拒，不必等到分配。
  assert_eq(
    s164_msg(fn() raise { zeros([2]).reshape([65536, 65536]) |> ignore }),
    "shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // 逐步停：第二步就越限，报的是积累值。
  assert_eq(
    s164_msg(fn() raise { zeros([0]).reshape([2, 1073741824, 2]) |> ignore }),
    "shape [2, 1073741824, 2] needs 2147483648 elements, above the 2147483647 limit",
  )
}

///|
test "s164 reshape keeps the zero-axis and legal cases intact" {
  // 0 轴先短路：`[2^30, 2, 0]` 一共 0 个元素，是合法的空张量。
  let t = zeros([0]).reshape([1073741824, 2, 0])
  assert_eq(t.numel(), 0)
  assert_eq(t.shape, [1073741824, 2, 0])
  // 常规 reshape 不变。
  let u = zeros([6]).reshape([2, 3])
  assert_eq(u.shape, [2, 3])
  assert_eq(u.numel(), 6)
  // 长度不符仍然报原来的那句（不是上限那句）。
  assert_true(
    s164_msg(fn() raise { zeros([6]).reshape([4, 2]) |> ignore }).contains(
      "cannot reshape",
    ),
  )
}

///|
test "s164 transpose does not recompute the element count" {
  // `permute_data` 曾用 `numel_of(shape)` 求元素数，而交换两轴根本不改变元素个数。
  // 现在直接取 `data.length()`：少一次可能算错的乘法。
  let t = zeros([2, 3, 4])
  let p = t.transpose(0, 2)
  assert_eq(p.shape, [4, 3, 2])
  assert_eq(p.numel(), 24)
  assert_eq(p.data.length(), 24)
}
