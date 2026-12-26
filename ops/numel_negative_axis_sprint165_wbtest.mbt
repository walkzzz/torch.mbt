///|
/// S165：负轴曾经能穿过两份手写的 `numel_of`。
///
/// `@core.numel` 一直在拒负轴（`negative dimension in shape`），而 `ops/util.mbt` 与
/// `tensor/view.mbt` 各自手写的版本不会：`numel_of([-1, 4])` 一路算到 `-4` 并**原样返回**，
/// 调用方拿它去 `Array::make(-4)`，那是一个 `PanicError`——测试进程当场退出，调用方的
/// `try` 救不了，因为那不是 `TorchError`。
///
/// 之前几轮把这三份实现当成「同一个算法的三个写法」，所以只对齐了上限、0 轴、文案。
/// 0.1.321 收敛时才发现它们本来就是**三份不同的规矩**：一份拒负轴，两份不拒。
/// 现在只剩 `@core.numel` 一处判据，`numel_of` 是它的入口。

///|
fn s165_msg(f : () -> Unit raise) -> String {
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
test "s165 numel_of refuses a negative axis like core.numel does" {
  // 旧行为：`no error`，返回 -4。
  assert_eq(
    s165_msg(fn() raise { numel_of([-1, 4]) |> ignore }),
    "negative dimension in shape",
  )
  // 负轴不在首位也一样。
  assert_eq(
    s165_msg(fn() raise { numel_of([4, -3]) |> ignore }),
    "negative dimension in shape",
  )
  // 两份实现现在是同一个判据，逐字相同。
  assert_eq(
    s165_msg(fn() raise { @core.numel([-1, 4]) |> ignore }),
    s165_msg(fn() raise { numel_of([-1, 4]) |> ignore }),
  )
}

///|
test "s165 numel_of keeps the upper-limit and zero-axis behaviour" {
  // 上限仍在，文案仍是 core 的那一句。
  assert_eq(
    s165_msg(fn() raise { numel_of([65536, 65536]) |> ignore }),
    "shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // 0 轴合法：`[2^30, 2, 0]` 一共 0 个元素。
  assert_eq(
    s165_msg(fn() raise { numel_of([1073741824, 2, 0]) |> ignore }),
    "no error",
  )
  // 常规形状与空形状不变。
  assert_eq(s165_msg(fn() raise { numel_of([2, 3, 4]) |> ignore }), "no error")
  assert_eq(s165_msg(fn() raise { numel_of([]) |> ignore }), "no error")
}
