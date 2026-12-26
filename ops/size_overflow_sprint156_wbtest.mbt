///|
/// S156：尺寸算术在 `Int32` 里溢出，把「参数写错」变成「进程退出」。
///
/// `pad` 与 `conv2d` 都是「合法输入 + 离谱参数」就能放大输出形状的入口：
///
/// - `pad(zeros([1,1,1]), [2147483647, 0])`：单轴和是 `2^31`，回绕成 `-2^31`，
///   `numel_of` 跟着负，`Array::make` 的负长度直接 `PanicError` —— 宿主进程退出，
///   拿不到 `TorchError`，调用方连 `try` 都救不了。
/// - `conv2d(zeros([1,1,1,1]), zeros([1,1,1,1]), padding=1073741823)`：`out_h` 是
///   `2^31 - 1`，`n * o * out_h * out_w` 回绕成 1，`Array::make` 拿到一个「合法」的
///   小长度，后面的坐标却按四十亿个位置算，越界写同样 `PanicError`。
///
/// 修复把两处算术抬到 `Int64` 并在分配之前判 `numel_cap`。`conv2d` 还要防**判据自己**
/// 溢出：`out_h` 单独就能到 `2^33`（`padding` 是 `Int32`），连乘会溢出 `Int64`，
/// 回绕成负数之后 `> cap` 是假 —— 判据会漏。所以改成逐步乘、越限即停。
///
/// 下面是这三条的回归，加上「合法路径一个字都没变」的对照。
fn probe_message(f : () -> Unit raise) -> String {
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
test "s156 pad refuses a single axis that wraps" {
  let msg = probe_message(fn() raise {
    pad(@tensor.zeros([1, 1, 1]), [2147483647, 0, 0, 0]) |> ignore
  })
  assert_true(msg.contains("2147483648"))
  assert_true(msg.contains("above the 2147483647 limit"))
}

///|
test "s156 conv2d refuses an output that wraps to a small buffer" {
  let x = @tensor.zeros([1, 1, 1, 1])
  let w = @tensor.zeros([1, 1, 1, 1])
  let msg = probe_message(fn() raise {
    conv2d(x, w, None, padding=1073741823) |> ignore
  })
  assert_true(msg.contains("4611686014132420609"))
  assert_true(msg.contains("conv2d output needs"))
}

///|
/// 判据自己也不能溢出：`padding = 2^31 - 1` 让 `out_h` 单独就是 `2^33`，
/// 连乘会溢出 `Int64` 回绕成负数，`> cap` 为假 —— 漏判之后又是 `Array::make`。
test "s156 conv2d limit check does not overflow Int64" {
  let x = @tensor.zeros([1, 1, 1, 1])
  let w = @tensor.zeros([1, 1, 1, 1])
  let msg = probe_message(fn() raise {
    conv2d(x, w, None, padding=2147483647) |> ignore
  })
  assert_true(msg.contains("4294967295"))
  assert_true(msg.contains("conv2d output needs"))
}

///|
/// 合法路径：常规 padding、非 1 的 stride、真正的卷积结果都不该变。
test "s156 legal pad and conv2d unchanged" {
  let padded = pad(@tensor.zeros([2, 2]), [1, 1, 1, 1])
  assert_eq(padded.shape, [4, 4])
  assert_eq(padded.numel(), 16)
  let x = @tensor.ones([1, 1, 3, 3])
  let w = @tensor.ones([1, 1, 3, 3])
  let full = conv2d(x, w, None)
  assert_eq(full.shape, [1, 1, 1, 1])
  assert_eq(full.data[0], 9.0)
  let strided = conv2d(x, @tensor.ones([1, 1, 1, 1]), None, stride=2)
  assert_eq(strided.shape, [1, 1, 2, 2])
  assert_eq(strided.data[0], 1.0)
}
