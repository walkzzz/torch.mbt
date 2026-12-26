///|
/// S161：`conv2d` 的 `padding` 是一个 `Int32`，调用方可以写负数。
///
/// 负 padding 的语义是「裁掉边缘」而不是 pad，这里不支持——但此前它也不是被「不支持」拒的：
/// `padding = -10` 让 `padded_h` 变成负数，撞上的是下游那句 `kernel larger than padded input`。
/// **用户读到的意思是他 kernel 写大了，真正的错在 padding 的符号上**，而 kernel 那一行他检查半天也是对的。
///
/// 同一族的 `stride` 早就在参数这一行报（`stride must be positive`）；padding 缺了这一句。
/// 判据的价值不只在「挡住了」，还在**指对了地方**。

///|
fn s161_msg(f : () -> Unit raise) -> String {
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
test "s161 conv2d rejects a negative padding at the parameter" {
  let input = @tensor.zeros([1, 1, 4, 4])
  let weight = @tensor.zeros([1, 1, 2, 2])
  assert_eq(
    s161_msg(fn() raise { conv2d(input, weight, None, padding=-1) |> ignore }),
    "conv2d padding must not be negative",
  )
  // 此前这一句报的是「kernel larger than padded input」——把方向指错。
  assert_eq(
    s161_msg(fn() raise { conv2d(input, weight, None, padding=-10) |> ignore }),
    "conv2d padding must not be negative",
  )
  // bias 路径同一判据。
  assert_eq(
    s161_msg(fn() raise {
      conv2d(input, weight, Some(@tensor.zeros([1])), padding=-2) |> ignore
    }),
    "conv2d padding must not be negative",
  )
}

///|
test "s161 conv2d keeps the legal parameter range intact" {
  let input = @tensor.zeros([1, 1, 4, 4])
  let weight = @tensor.zeros([1, 1, 2, 2])
  // padding = 0 与正的 padding 都要照常出水。
  assert_eq(
    s161_msg(fn() raise { conv2d(input, weight, None) |> ignore }),
    "no error",
  )
  assert_eq(
    s161_msg(fn() raise { conv2d(input, weight, None, padding=1) |> ignore }),
    "no error",
  )
  // stride 的判据仍在原位，没有被这次改动挤掉。
  assert_eq(
    s161_msg(fn() raise { conv2d(input, weight, None, stride=0) |> ignore }),
    "conv2d stride must be positive",
  )
  // kernel 比输入大仍然是那句（padding 合法时它才是真的结论）。
  assert_eq(
    s161_msg(fn() raise {
      conv2d(@tensor.zeros([1, 1, 2, 2]), @tensor.zeros([1, 1, 5, 5]), None)
      |> ignore
    }),
    "conv2d kernel larger than padded input",
  )
}
