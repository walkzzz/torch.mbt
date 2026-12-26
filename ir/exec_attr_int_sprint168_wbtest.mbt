///|
/// S168：图属性的整数转换也必须在 `Double` 域判，与 S167 修的索引是同一件事。
///
/// `ir/exec.mbt` 里有二十余处 `attr(n.attrs, i, d).to_int()`，把图属性（`Double`）
/// 转成 `Int32` 交给 ops：轴、stride、pool kernel、reshape 目标、topk 的 k。
/// `ir/serialize.mbt::ints_of` 在读 JSON 时判过整数性与范围——但那只覆盖
/// **从文档读进来的**图。程序直接 `add_node` 构造的图不经过它，同一条饱和路径还在：
/// `2^32` 的 stride 到达 ops 时是 `2147483647`，一个巨大的正数，pool 会拿它去算
/// 输出尺寸，`kernel larger than padded input` 这类消息会绕一圈才出现。
///
/// 现在所有属性转换都走 `attr_int` / `int_attr_value`：先判整数、再判 Int32 范围、
/// 最后才转，消息点名是哪个属性、并原样回引用户给的值。
test "s168 graph attributes are judged as integers before the cast" {
  let msg = fn(g : Graph, t : @tensor.Tensor) -> String {
    try {
      ignore(execute(g, [t]))
      "<accepted>"
    } catch {
      e => e.to_str()
    }
  }
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  // softmax 的轴：超出 Int32 的值必须被点名为「softmax dim」，而不是饱和后传到
  // `resolve_dim` 变成一句 `dimension 2147483647 out of range for rank 1`。
  let g = Graph::new(1)
  ignore(g.add_node(Softmax, [0], [3], attrs=[10000000000.0]))
  assert_eq(
    msg(g, x),
    "InvalidArgument: softmax dim 10000000000 is outside the Int32 range",
  )
  // 非整数轴：`1.5` 不能悄悄变成 1。
  let g2 = Graph::new(1)
  ignore(g2.add_node(Softmax, [0], [3], attrs=[1.5]))
  assert_eq(
    msg(g2, x),
    "InvalidArgument: softmax dim must be an integer, got 1.5",
  )
  // `inf` 的 floor 是它自己，整数检查放行，由范围检查落网。
  let g3 = Graph::new(1)
  ignore(g3.add_node(Softmax, [0], [3], attrs=[1.0 / 0.0]))
  assert_eq(
    msg(g3, x),
    "InvalidArgument: softmax dim Infinity is outside the Int32 range",
  )
  // `NaN` 连整数检查都过不去。
  let g4 = Graph::new(1)
  ignore(g4.add_node(Softmax, [0], [3], attrs=[0.0 / 0.0]))
  assert_eq(
    msg(g4, x),
    "InvalidArgument: softmax dim must be an integer, got NaN",
  )
  // stride：conv2d 要三个操作数（input / weight / bias），所以单独给一个双输入的执行体。
  let pair_msg = fn(g : Graph, a : @tensor.Tensor) -> String {
    try {
      ignore(execute(g, [a, a, a]))
      "<accepted>"
    } catch {
      e => e.to_str()
    }
  }
  let cube = @tensor.Tensor::from_data([1.0], [1, 1, 1, 1])
  let g5 = Graph::new(3)
  ignore(
    g5.add_node(Conv2d, [0, 1, 2], [1, 1, 1, 1], attrs=[10000000000.0, 0.0]),
  )
  assert_eq(
    pair_msg(g5, cube),
    "InvalidArgument: conv2d stride 10000000000 is outside the Int32 range",
  )
  // 多个轴一起坏时，第一个被点名的就是真正出问题的那个属性。
  let g6 = Graph::new(1)
  ignore(g6.add_node(Transpose, [0], [3], attrs=[0.5, 0.0]))
  assert_eq(
    msg(g6, x),
    "InvalidArgument: transpose dim0 must be an integer, got 0.5",
  )
  // reshape 的目标是一串属性，逐个判。
  let g7 = Graph::new(1)
  ignore(g7.add_node(Reshape, [0], [3], attrs=[10000000000.0]))
  assert_eq(
    msg(g7, x),
    "InvalidArgument: reshape target 10000000000 is outside the Int32 range",
  )
  // 对照：合法属性照常算。softmax 沿最后一轴，和为 1。
  let g8 = Graph::new(1)
  ignore(g8.add_node(Softmax, [0], [3], attrs=[-1.0]))
  let y = execute(g8, [x])[0]
  assert_true((y.data[0] + y.data[1] + y.data[2] - 1.0).abs() < 1.0e-6)
}

///|
/// `take_rows` 的索引走的是另一条通道：它们是**张量数据**，不是属性。
/// `int_values` 原来只判整数性，范围交给下游 `take_rows`——而下游看到的是
/// 饱和后的 `Int32`，于是它拒得对、说得错。
test "s168 take_rows indices are judged as Int32 before the cast" {
  let t = @tensor.Tensor::from_data([10.0, 11.0, 12.0], [3])
  // 经 `execute` 跑一遍 TakeRows 节点，走的就是 `int_values`。
  let g = Graph::new(2)
  ignore(g.add_node(TakeRows, [0, 1], [3]))
  let bad = @tensor.Tensor::from_data([4294967296.0], [1])
  let out = try {
    ignore(execute(g, [t, bad]))
    "<accepted>".to_string()
  } catch {
    e => e.to_str()
  }
  assert_eq(
    out, "InvalidArgument: take_rows index 4294967296 is outside the Int32 range",
  )
  // 对照：范围内的索引照常取行。
  let good = @tensor.Tensor::from_data([2.0], [1])
  assert_eq(execute(g, [t, good])[0].data, [12.0])
}
