///|
/// S157：`concat` 的单轴和与 `broadcast` 的乘积一旦超出 `numel_limit`，
/// 必须得到一个 `TorchError`（带正确的诊断），而不是 `PanicError` 或
/// 「负维度」这类把排查带偏的文案。
///
/// `concat` 原来是 `a.shape[d] + b.shape[d]`（`Int32`）：两块各 `2^30` 行的
/// 空张量（`numel` 为 0，不占内存）拼起来是 `2^31`，回绕成 `-2^31`，下游
/// `@core.numel` 报 `negative dimension in shape` —— 用户看到「负维度」，
/// 真相是「首轴装不下」。`cat` 在 0.1.311 修的是 `view.mbt` 的另一份实现，
/// 这条同族缺陷没跟着改。
///
/// 广播侧本来就有判据（`broadcast_shape` 返回前问一次 `numel`），这条把它
/// 钉住：`[1, 65536]` 与 `[65536, 1]` 相加声明 `[65536, 65536]`，正好是 `2^32`。
fn s157_message(f : () -> Unit raise) -> String {
  try {
    f()
    ""
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "other error kind (panic or unexpected)"
  }
}

///|
test "s157 concat refuses an axis that wraps" {
  let a = @tensor.zeros([1073741824, 0])
  let b = @tensor.zeros([1073741824, 0])
  let msg = s157_message(fn() raise { concat(a, b, dim=0) |> ignore })
  assert_true(msg.contains("2147483648"))
  assert_true(msg.contains("concat result needs"))
  assert_true(!msg.contains("negative dimension"))
}

///|
/// 广播把两个空张量声明成 `[65536, 65536]`：乘积是 `2^32`，`numel` 必须拒，
/// 且拒绝来自广播那一层（`needs 4294967296 elements`），不是缓冲区分配。
test "s157 broadcast addition refuses a product that wraps" {
  let a = @tensor.zeros([1, 65536])
  let b = @tensor.zeros([65536, 1])
  let msg = s157_message(fn() raise { add(a, b) |> ignore })
  assert_true(msg.contains("4294967296"))
}

///|
/// 合法路径：常规拼接（含 0 行块）与常规广播不变。
test "s157 legal concat and broadcast unchanged" {
  let joined = concat(@tensor.zeros([2, 3]), @tensor.zeros([1, 3]), dim=0)
  assert_eq(joined.shape, [3, 3])
  assert_eq(joined.numel(), 9)
  let empty_first = concat(@tensor.zeros([0, 3]), @tensor.zeros([2, 3]), dim=0)
  assert_eq(empty_first.shape, [2, 3])
  let by_column = concat(@tensor.zeros([2, 1]), @tensor.zeros([2, 2]), dim=1)
  assert_eq(by_column.shape, [2, 3])
  let summed = add(@tensor.ones([2, 1]), @tensor.ones([1, 3]))
  assert_eq(summed.shape, [2, 3])
  assert_eq(summed.data[0], 2.0)
}
