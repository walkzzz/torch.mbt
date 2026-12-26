///|
/// S209：`narrow` 的范围判据在 `Int32` 里算上界，`start + length` 回绕后两端都放行。
///
/// 两侧（`ops/index.mbt` 与 `ir/shape_infer.mbt`）写的是同一句
/// `start + length > dim_size`，**同一份缺陷**，所以这一次不是「两条路两个结论」，
/// 而是两条路一起判错：
///
/// ```
/// narrow(zeros([3]), dim=0, start = 2^31 - 1, length = 1)
///   start + length = 2^31 -> 回绕成 -2^31
///   -2^31 > 3 为假   -> 判据通过
///   out_shape[0] = 1 -> n = 1 -> 读 xdata[0 + (2^31 - 1) * 1]
///   越界读不是 TorchError，是 panic：调用方的 try 救不了
/// ```
///
/// 与 S156（`pad` 的单轴和回绕）同型：参数里写一个够大的数，就能让宿主进程退出。
fn s209_infer(g : Graph, shapes : Array[Array[Int32]]) -> String {
  try {
    ignore(g.infer_shapes(shapes))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
}

///|
fn s209_exec(g : Graph, xs : Array[@tensor.Tensor]) -> String {
  try {
    ignore(execute(g, xs))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
}

///|
fn s209_narrow(
  attrs : Array[Double],
  in_shape : Array[Int32],
) -> (Graph, Array[@tensor.Tensor]) raise @core.TorchError {
  let n = @core.numel(in_shape)
  let x = @tensor.Tensor::from_data(Array::make(n, 1.0), in_shape)
  let g = Graph::new(1)
  let y = g.add_node(Narrow, [0], in_shape, attrs~)
  g.set_outputs([y])
  (g, [x])
}

///|
test "s209 a narrow whose end overflows Int32 is refused" {
  // start = 2^31 - 1、length = 1：上界是 2^31，`Int32` 里回绕成 -2^31。
  let (g, xs) = s209_narrow([0.0, 2147483647.0, 1.0], [3])
  let shapes = xs.map(fn(t) { t.shape })
  assert_eq(
    s209_infer(g, shapes),
    "InvalidArgument: narrow [2147483647, 2147483648) out of range for size 3",
  )
  // 执行侧同一句：判据在两条路上各有一份，结论与文案都必须一致。
  assert_eq(s209_exec(g, xs), s209_infer(g, shapes))
}

///|
test "s209 a modest narrow is still accepted" {
  let (g, xs) = s209_narrow([0.0, 1.0, 2.0], [3])
  let shapes = xs.map(fn(t) { t.shape })
  assert_eq(s209_infer(g, shapes), "<accepted>")
  assert_eq(g.infer_shapes(shapes)[1], [2])
  assert_eq(s209_exec(g, xs), "<accepted>")
}
