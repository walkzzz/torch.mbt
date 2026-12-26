///|
/// S207：`conv2d` 的拒绝面在装载校验与执行两条路上不是同一份判据。
///
/// 0.1.317（S161）把负 padding 的判据挪到参数那一行，0.1.312（S156）把输出尺寸算术抬到
/// `Int64` 并加 `numel_cap` 上限——两处都只改了执行侧（`ops/conv.mbt`）。形状推断那一侧
/// （`ir/shape_infer.mbt`）仍是老的 `Int32` 写法，于是同一张手搭的图：
///
/// ```
/// conv2d padding = -1（4x4 输入、1x1 kernel）
///   infer_shapes -> 接受（oh = (4 - 2 - 1) + 1 = 2），图装载成功
///   execute      -> 拒：conv2d padding must not be negative
/// ```
///
/// 而 `padding = 2^30` 时推断侧的 `x[2] + 2 * padding` 在 `Int32` 里回绕成负数，
/// 报的是「window larger than padded input」——**真实原因是输出装不下**，用户会去改 kernel。
///
/// 下面每条都先取执行侧那句话，再要求推断侧**说出同一句**：判据是「一致本身」。
fn s207_infer(g : Graph, shapes : Array[Array[Int32]]) -> String {
  try {
    ignore(g.infer_shapes(shapes))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
}

///|
fn s207_exec(g : Graph, xs : Array[@tensor.Tensor]) -> String {
  try {
    ignore(execute(g, xs))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
}

///|
fn s207_conv(
  attrs : Array[Double],
  in_shape : Array[Int32],
  w_shape : Array[Int32],
) -> (Graph, Array[@tensor.Tensor]) raise @core.TorchError {
  let n = @core.numel(in_shape)
  let wn = @core.numel(w_shape)
  let x = @tensor.Tensor::from_data(Array::make(n, 1.0), in_shape)
  let w = @tensor.Tensor::from_data(Array::make(wn, 0.5), w_shape)
  let b = @tensor.Tensor::from_data(Array::make(w_shape[0], 0.1), [w_shape[0]])
  let g = Graph::new(3)
  let y = g.add_node(Conv2d, [0, 1, 2], [1, 1, 1, 1], attrs~)
  g.set_outputs([y])
  (g, [x, w, b])
}

///|
test "s207 conv2d refusals say the same thing on both paths" {
  // stride = 0：两侧都拒，但推断侧说的是 at least 1、执行侧说的是 positive。
  let (g1, xs1) = s207_conv([0.0, 0.0], [1, 1, 4, 4], [1, 1, 1, 1])
  let r1 = s207_exec(g1, xs1)
  assert_eq(r1, "InvalidArgument: conv2d stride must be positive")
  assert_eq(s207_infer(g1, xs1.map(fn(t) { t.shape })), r1)
  // padding = -1：推断侧此前**接受**，图能装载，第一次执行才被拒。
  let (g2, xs2) = s207_conv([1.0, -1.0], [1, 1, 4, 4], [1, 1, 1, 1])
  let r2 = s207_exec(g2, xs2)
  assert_eq(r2, "InvalidArgument: conv2d padding must not be negative")
  assert_eq(s207_infer(g2, xs2.map(fn(t) { t.shape })), r2)
  // kernel 比 padded input 大：两侧都拒，泄漏的是类型与文案。
  let (g3, xs3) = s207_conv([1.0, 0.0], [1, 1, 2, 2], [1, 1, 3, 3])
  let r3 = s207_exec(g3, xs3)
  assert_eq(r3, "InvalidArgument: conv2d kernel larger than padded input")
  assert_eq(s207_infer(g3, xs3.map(fn(t) { t.shape })), r3)
  // 通道不匹配
  let (g4, xs4) = s207_conv([1.0, 0.0], [1, 2, 2, 2], [1, 1, 1, 1])
  let r4 = s207_exec(g4, xs4)
  assert_eq(r4, "ShapeMismatch: conv2d channel mismatch: 2 vs 1")
  assert_eq(s207_infer(g4, xs4.map(fn(t) { t.shape })), r4)
}

///|
/// `padding = 2^30`：推断侧的 `Int32` 加法回绕，报成「window larger」。
/// 真正的原因是输出元素数超上限——执行侧（S156 起）就是这么说的。
test "s207 a huge conv2d padding reports the cap, not the window" {
  let (g, xs) = s207_conv([1.0, 1073741824.0], [1, 1, 4, 4], [1, 1, 1, 1])
  let ran = s207_exec(g, xs)
  assert_true(ran.contains("conv2d output needs"))
  assert_true(ran.contains("above the 2147483647 limit"))
  assert_eq(s207_infer(g, xs.map(fn(t) { t.shape })), ran)
}

///|
/// 对照：合法的 `conv2d` 在两条路上都照常通过，否则上面只证明了「什么都会被拒」。
test "s207 a valid conv2d is accepted by both paths" {
  let (g, xs) = s207_conv([1.0, 1.0], [1, 1, 4, 4], [2, 1, 3, 3])
  let shapes = xs.map(fn(t) { t.shape })
  let inferred = s207_infer(g, shapes)
  assert_eq(inferred, "<accepted>")
  let ran = s207_exec(g, xs)
  assert_eq(ran, "<accepted>")
  assert_eq(g.infer_shapes(shapes)[3], [1, 2, 4, 4])
}
