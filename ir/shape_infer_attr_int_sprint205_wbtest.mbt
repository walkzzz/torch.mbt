///|
/// S205：同一张手搭的图，`infer_shapes` 与 `execute` 对同一个非整数属性给出两个结论。
///
/// S164（0.1.324）把执行路径上二十余处 `attr(...).to_int()` 收进 `int_attr_value`：
/// 先判整数、再判 Int32 范围、最后才转。但**形状推断那一侧没有跟着改**——
/// `ir/shape_infer.mbt` 里九处属性读取仍是裸 `to_int()`，于是：
///
/// ```
/// max_pool2d kernel = 2.5
///   infer_shapes  -> 接受，按 k = 2 推出 [1, 1, 2, 2]
///   execute       -> 拒：max_pool2d kernel must be an integer, got 2.5
/// ```
///
/// 一张图能通过装载前的形状校验、在第一次执行时才被拒，且拒绝的理由在装载那一刻
/// 本来就已经可见。这和 S202 的 `topk` / `row_topk` 是同一类：**同一个判断两套实现**，
/// 差别不在结论对不对，而在「谁先看到它」。
///
/// 下面每条用例都不写死两份期望，而是**要求两侧给出同一句话**——修好的判据是
/// 一致本身，不是某一句文案。
fn s205_infer(g : Graph, shapes : Array[Array[Int32]]) -> String {
  try {
    ignore(g.infer_shapes(shapes))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
}

///|
fn s205_exec(g : Graph, xs : Array[@tensor.Tensor]) -> String {
  try {
    ignore(execute(g, xs))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
}

///|
test "s205 pooling and convolution kernels are judged as integers on both paths" {
  let img = @tensor.Tensor::from_data(Array::make(16, 1.0), [1, 1, 4, 4])
  // max_pool2d kernel
  let g = Graph::new(1)
  let mp = g.add_node(MaxPool2d, [0], [1, 1, 2, 2], attrs=[2.5])
  g.set_outputs([mp])
  let ran = s205_exec(g, [img])
  assert_eq(
    ran, "InvalidArgument: max_pool2d kernel must be an integer, got 2.5",
  )
  assert_eq(s205_infer(g, [[1, 1, 4, 4]]), ran)
  // avg_pool2d kernel
  let g2 = Graph::new(1)
  let ap = g2.add_node(AvgPool2d, [0], [1, 1, 2, 2], attrs=[0.0, 1.5])
  g2.set_outputs([ap])
  let ran2 = s205_exec(g2, [img])
  assert_eq(
    ran2, "InvalidArgument: avg_pool2d stride must be an integer, got 1.5",
  )
  assert_eq(s205_infer(g2, [[1, 1, 4, 4]]), ran2)
  // conv2d stride：三个操作数
  let cube = @tensor.Tensor::from_data([1.0], [1, 1, 1, 1])
  let g3 = Graph::new(3)
  let cv = g3.add_node(Conv2d, [0, 1, 2], [1, 1, 4, 4], attrs=[1.5, 0.0])
  g3.set_outputs([cv])
  let ran3 = s205_exec(g3, [img, cube, cube])
  assert_eq(ran3, "InvalidArgument: conv2d stride must be an integer, got 1.5")
  assert_eq(s205_infer(g3, [[1, 1, 4, 4], [1, 1, 1, 1], [1]]), ran3)
}

///|
test "s205 shape-only attributes are judged as integers on both paths" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  // reshape 目标
  let g = Graph::new(1)
  let rs = g.add_node(Reshape, [0], [3], attrs=[2.5])
  g.set_outputs([rs])
  let ran = s205_exec(g, [x])
  assert_eq(ran, "InvalidArgument: reshape target must be an integer, got 2.5")
  assert_eq(s205_infer(g, [[3]]), ran)
  // topk 的 k
  let row = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [1, 4])
  let g2 = Graph::new(1)
  let tk = g2.add_node(TopK, [0], [1, 2], attrs=[1.5, 1.0])
  g2.set_outputs([tk])
  let ran2 = s205_exec(g2, [row])
  assert_eq(ran2, "InvalidArgument: topk k must be an integer, got 1.5")
  assert_eq(s205_infer(g2, [[1, 4]]), ran2)
  // pad 的宽度
  let g3 = Graph::new(1)
  let pd = g3.add_node(Pad, [0], [2, 4], attrs=[1.5, 0.0, 0.0])
  g3.set_outputs([pd])
  let ran3 = s205_exec(g3, [x])
  assert_eq(ran3, "InvalidArgument: pad width must be an integer, got 1.5")
  assert_eq(s205_infer(g3, [[3]]), ran3)
  // gather 的轴：两个操作数
  let table = @tensor.Tensor::from_data(Array::make(6, 1.0), [2, 3])
  let idx = @tensor.Tensor::from_data([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], [2, 3])
  let g4 = Graph::new(2)
  let ga = g4.add_node(Gather, [0, 1], [2, 3], attrs=[0.5])
  g4.set_outputs([ga])
  let ran4 = s205_exec(g4, [table, idx])
  assert_eq(ran4, "InvalidArgument: gather dim must be an integer, got 0.5")
  assert_eq(s205_infer(g4, [[2, 3], [2, 3]]), ran4)
  // narrow 的长度
  let g5 = Graph::new(1)
  let nr = g5.add_node(Narrow, [0], [1], attrs=[0.0, 0.0, 1.5])
  g5.set_outputs([nr])
  let ran5 = s205_exec(g5, [x])
  assert_eq(ran5, "InvalidArgument: narrow length must be an integer, got 1.5")
  assert_eq(s205_infer(g5, [[3]]), ran5)
  // permute 的轴表：轴表的长度先被对上（rank 2 → 两个轴），再判每个轴是不是整数
  let sq = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let g6 = Graph::new(1)
  let pm = g6.add_node(Permute, [0], [2, 2], attrs=[0.5, 1.0])
  g6.set_outputs([pm])
  let ran6 = s205_exec(g6, [sq])
  assert_eq(ran6, "InvalidArgument: permute dim must be an integer, got 0.5")
  assert_eq(s205_infer(g6, [[2, 2]]), ran6)
}

///|
/// 对照：整数属性在两侧都照常通过——否则上面的用例只证明了「什么都会被拒」。
test "s205 integer attributes are accepted by both paths" {
  let img = @tensor.Tensor::from_data(Array::make(16, 4.0), [1, 1, 4, 4])
  let g = Graph::new(1)
  let mp = g.add_node(MaxPool2d, [0], [1, 1, 2, 2], attrs=[2.0, 2.0])
  g.set_outputs([mp])
  assert_eq(s205_exec(g, [img]), "<accepted>")
  assert_eq(s205_infer(g, [[1, 1, 4, 4]]), "<accepted>")
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let g2 = Graph::new(1)
  let rs = g2.add_node(Reshape, [0], [3], attrs=[3.0])
  g2.set_outputs([rs])
  assert_eq(s205_exec(g2, [x]), "<accepted>")
  assert_eq(s205_infer(g2, [[3]]), "<accepted>")
}
