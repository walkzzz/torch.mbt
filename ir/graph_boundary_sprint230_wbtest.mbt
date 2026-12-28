///|
/// S230: 三条守卫都是 `>=` 上界，而用例只喂过「远远越界」的 id。
///
/// `ir/graph.mbt` 的三处上界：
///
/// ```text
/// :51  if offset < 0 || offset >= self.nodes.length() { "graph node {id} does not exist" }
/// :80  if idx < 0 || idx >= limit { "node input {idx} is not yet defined" }
/// :112 if idx < 0 || idx >= limit { "graph output {idx} is not defined" }
/// ```
///
/// 既有用例（`ir/graph_refusals_sprint182_wbtest.mbt:39`、`ir/shape_refusals_sprint185_wbtest.mbt:66`、
/// `ir/serialize_wbtest.mbt:135`）分别用的是输出 `99`、输入 `9`、`node(0)` —— 也就是
/// **远远越界**与**负号那一侧**。把三处的 `>=` 全部改成 `>` 之后，全套 1399 条用例仍然全绿。
///
/// 差的那一格是 `idx == limit`：它恰好是「最后一个合法 id 的后面一个」，也是判别
/// `>` 与 `>=` 的唯一输入。这一条把三处守卫的**两侧**都钉住：
///
/// - `limit` 被拒（`==` 归入「不存在」一侧）；
/// - `limit - 1` 被接受（最后一个合法 id 仍然合法）——只压拒绝面的话，把守卫改成
///   `idx > limit` 一类的放宽仍然无人看守。
///
/// 与 S229 同一形状：区间写法、文案、拒绝路径都对，唯独**边界本身**从未被构造。

///|
fn s230_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.IndexOutOfBounds(m) => "IndexOutOfBounds: " + m
    _ => "other error"
  }
}

///|
/// 一个输入 + 两个节点：合法 id 是 `0`（输入）、`1`、`2`，`limit == 3`。
fn s230_two_node_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let b = g.add_node(Relu, [a], [2])
  g.set_outputs([b])
  g
}

///|
test "Graph::node refuses exactly one past the last node, and still reads the last" {
  let g = s230_two_node_graph()
  // 最后一个合法 id 是 2：它必须读得出来（两侧里的「接受」那一侧）。
  assert_eq(g.node(2).id, 2)
  // `3 == input_count + size` 是唯一能把 `>=` 与 `>` 区分开的输入。
  assert_eq(
    s230_err(() => ignore(g.node(3))),
    "IndexOutOfBounds: graph node 3 does not exist",
  )
}

///|
test "add_node refuses the one-past input id and accepts the last defined one" {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  // 此刻 limit == 2：输入 `1`（刚定义的节点）可用，输入 `2` 还没有定义。
  assert_eq(s230_err(() => ignore(g.add_node(Relu, [1], [2]))), "no error")
  // 上一步之后 limit == 3，所以 `2` 变成合法的「最后一个已定义 id」。
  assert_eq(g.node(2).inputs, [1])
  assert_eq(
    s230_err(() => ignore(g.add_node(Relu, [3], [2]))),
    "IndexOutOfBounds: node input 3 is not yet defined",
  )
  ignore(a)
}

///|
test "set_outputs refuses the one-past id and accepts the last defined one" {
  let g = s230_two_node_graph()
  // limit == 3：`2` 是最后一个合法输出，`3` 是一格之外。
  assert_eq(s230_err(() => ignore(g.set_outputs([2]))), "no error")
  assert_eq(
    s230_err(() => ignore(g.set_outputs([3]))),
    "IndexOutOfBounds: graph output 3 is not defined",
  )
  // 拒绝之后已登记的输出不变：守卫在写之前就退出了。
  assert_eq(g.outputs(), [2])
}
