///|
/// S208：`pad` 的同一道上限，装载校验与执行两条路只有一条在判。
///
/// 0.1.312（S156）给 `ops/pad.mbt` 加了 `numel_cap` 上限：单个轴被 padding 撑过
/// `2^31 - 1` 时拒，消息 `pad result needs {N} elements on axis {k}, above the {cap} limit`。
/// 形状推断那边（`ir/shape_infer.mbt` 的 `Pad` 分支）还是 `out[axis] + left + right` 的
/// `Int32` 加法：
///
/// ```
/// pad([1, 1, 1], 最后一轴 pad [2^31 - 1, 0])
///   infer_shapes -> 接受，且把轴长算成 -2147483648（2^31 回绕）
///   execute      -> 拒：pad result needs 2147483648 elements on axis 2, above the 2147483647 limit
/// ```
///
/// 推断侧不只是「放过」：它返回了一个**负数轴长**，下游 `numel` 跟着为负，
/// `ShapeMismatch` 于是会说一句与真实原因无关的话。
///
/// 判据与 S207 相同：先取执行侧那句话，再要求推断侧**说出同一句**。
fn s208_infer(g : Graph, shapes : Array[Array[Int32]]) -> String {
  try {
    ignore(g.infer_shapes(shapes))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
}

///|
fn s208_exec(g : Graph, xs : Array[@tensor.Tensor]) -> String {
  try {
    ignore(execute(g, xs))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
}

///|
/// `attrs` 是图上的形态：每轴一对 pad 值，最后一个是 fill。`in_shape` 是输入形状。
fn s208_pad(
  attrs : Array[Double],
  in_shape : Array[Int32],
) -> (Graph, Array[@tensor.Tensor]) raise @core.TorchError {
  let n = @core.numel(in_shape)
  let x = @tensor.Tensor::from_data(Array::make(n, 1.0), in_shape)
  let g = Graph::new(1)
  let y = g.add_node(Pad, [0], in_shape, attrs~)
  g.set_outputs([y])
  (g, [x])
}

///|
test "s208 a pad that overflows one axis is refused the same way on both paths" {
  // 2^31 - 1 的 padding 让轴长恰好成 2^31：执行侧拒，推断侧在 Int32 里回绕成负数。
  let (g, xs) = s208_pad([2147483647.0, 0.0, 0.0], [1, 1, 1])
  let ran = s208_exec(g, xs)
  assert_eq(
    ran, "InvalidArgument: pad result needs 2147483648 elements on axis 2, above the 2147483647 limit",
  )
  assert_eq(s208_infer(g, xs.map(fn(t) { t.shape })), ran)
}

///|
test "s208 the other pad refusals already agree" {
  // 负数 pad：两侧同一句。
  let (g1, xs1) = s208_pad([-1.0, 0.0, 0.0], [1, 1, 1])
  let r1 = s208_exec(g1, xs1)
  assert_eq(r1, "InvalidArgument: pad amounts must be non-negative")
  assert_eq(s208_infer(g1, xs1.map(fn(t) { t.shape })), r1)
  // 轴数超过秩：两侧同一句。四个 pad 对（8 个数）+ fill = 9 个 attr，输入秩 3。
  let (g2, xs2) = s208_pad([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [
    1, 1, 1,
  ])
  let r2 = s208_exec(g2, xs2)
  assert_eq(r2, "InvalidArgument: pad names 4 axes but the input has rank 3")
  assert_eq(s208_infer(g2, xs2.map(fn(t) { t.shape })), r2)
}

///|
/// 对照：小 padding 两条路都照常通过，且推断出的形状与执行结果一致。
test "s208 a modest pad is accepted by both paths" {
  let (g, xs) = s208_pad([1.0, 2.0, 0.5], [1, 1, 3])
  let shapes = xs.map(fn(t) { t.shape })
  assert_eq(s208_infer(g, shapes), "<accepted>")
  assert_eq(g.infer_shapes(shapes)[1], [1, 1, 6])
  assert_eq(s208_exec(g, xs), "<accepted>")
}
