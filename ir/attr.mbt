///|
/// 图属性的读取与判定：执行（`ir/exec.mbt`）与形状推断（`ir/shape_infer.mbt`）
/// 共用同一份。
///
/// S205：这份判据原本只住在 `ir/exec.mbt` 里。S164 把执行路径上二十余处
/// `attr(...).to_int()` 收进 `int_attr_value` 之后，形状推断那一侧仍是裸 `to_int()`，
/// 于是同一个非整数属性在两条路上得到两个结论：
///
/// ```
/// max_pool2d kernel = 2.5
///   infer_shapes  -> 接受，按 k = 2 推出 [1, 1, 2, 2]
///   execute       -> 拒：max_pool2d kernel must be an integer, got 2.5
/// ```
///
/// 更坏的是**拒绝的理由会被截断改写**：`reshape` 目标 `2.5` 在推断侧先被截成 `2`，
/// 于是用户看到的是一句 `reshape target [2] has 2 elements, input has 3`——
/// 它把「你给了个小数」说成了「你的元素数不对」。
///
/// 判据只有一份，住在它到达的那一行旁边；两张表（执行、推断）各自调用它。
fn attr(attrs : Array[Double], index : Int32, fallback : Double) -> Double {
  if index < attrs.length() {
    attrs[index]
  } else {
    fallback
  }
}

///|
/// One attribute value, judged as an integer *before* the cast.
///
/// S167 fixed the same mistake in `ops/gather.mbt`: `to_int` saturates rather
/// than trapping, so `4294967296` arrives as `2147483647` and a range test
/// written after the cast is testing the saturator. Graph attributes are
/// `Double`s that a hand-built graph (one that never went through
/// `ir/serialize.mbt::ints_of`) can put anything into, and the value lands in an
/// axis, a stride or a pool kernel where being wrong is silent.
///
/// `inf` passes the integer test (its floor is itself) and is caught by the range
/// test; `NaN` fails the integer test because `NaN != NaN`.
fn int_attr_value(v : Double, what : String) -> Int32 raise @core.TorchError {
  if v != v.floor() {
    raise @core.InvalidArgument("\{what} must be an integer, got \{v}")
  }
  if v < -2147483648.0 || v > 2147483647.0 {
    raise @core.InvalidArgument("\{what} \{v} is outside the Int32 range")
  }
  v.to_int()
}

///|
/// `attr` followed by the integer judgement above.
fn attr_int(
  attrs : Array[Double],
  index : Int32,
  fallback : Double,
  what : String,
) -> Int32 raise @core.TorchError {
  int_attr_value(attr(attrs, index, fallback), what)
}
