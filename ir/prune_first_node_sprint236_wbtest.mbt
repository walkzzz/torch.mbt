///|
/// S236: `Graph::prune` 的「第一个节点」那一格。
///
/// `ir/prune.mbt`
///
/// ```text
/// :29  if id >= input_count          // 输出是不是节点
/// :31  if pos >= 0 && pos < n        // 下标
/// :60  if src >= input_count         // 边来自节点还是输入
/// :78  if id >= input_count          // 输出重映射
/// :104 if id >= input_count          // dead_node_count 的同一条
/// :106 if pos >= 0 && pos < n
/// ```
///
/// 既有用例（`ir/prune_wbtest.mbt`）的图是 `x -> relu -> {dead relu, add}`，
/// 输出指向 `add`（id 3），第一个节点 id 1 只是**被消费的一方**，从来不是输出本身。
/// 于是「输出就是第一个节点」（`id == input_count`、`pos == 0`）那一格没人构造过，
/// `>=` 改成 `>` 之后 `:29` `:31` `:78` `:104` `:106` 全部存活。
///
/// `:60` 另有理由，见本文件最后一条注释。

///|
/// 一个节点、输出就是它：`x -> relu`。
fn s236_single_node_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  g.set_outputs([a])
  g
}

///|
test "an output that names the first node keeps it and only it" {
  let g = s236_single_node_graph()
  assert_eq(g.size(), 1)
  assert_eq(g.dead_node_count(), 0)
  let p = g.prune()
  assert_eq(p.size(), 1)
  assert_eq(p.outputs().length(), 1)
  assert_eq(p.outputs()[0], 1)
  assert_eq(p.dead_node_count(), 0)
  // 剪完之后行为必须一模一样：输出就是第一个节点的图最容易在这里「剪没了」。
  let x = @tensor.Tensor::from_data([-1.5, 2.0], [2])
  let eager = execute(g, [x])
  let slim = execute(p, [x])
  assert_eq(slim.length(), 1)
  assert_eq(slim[0].data[0], 0.0)
  assert_eq(slim[0].data[1], 2.0)
  assert_true(same_values(slim[0].data, eager[0].data))
}

///|
/// `x -> relu(a) -> relu(b)`，但输出只要 `a`：尾巴上一个节点该被剪掉。
fn s236_chain_ending_at_first() -> Graph raise @core.TorchError {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let b = g.add_node(Relu, [a], [2])
  ignore(b)
  g.set_outputs([a])
  g
}

///|
test "a tail node is dropped while the first node stays as the output" {
  let g = s236_chain_ending_at_first()
  assert_eq(g.size(), 2)
  assert_eq(g.dead_node_count(), 1)
  let p = g.prune()
  assert_eq(p.size(), 1)
  assert_eq(p.outputs()[0], 1)
  let x = @tensor.Tensor::from_data([-3.0, 4.0], [2])
  let eager = execute(g, [x])
  let slim = execute(p, [x])
  assert_true(same_values(slim[0].data, eager[0].data))
  assert_eq(slim[0].data[0], 0.0)
  assert_eq(slim[0].data[1], 4.0)
}
