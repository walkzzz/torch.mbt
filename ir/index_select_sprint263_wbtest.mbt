///|
/// S263: `IndexSelect` 进图 —— 0.1.415 补的 eager 内核里，只有它能在图上说清楚。
///
/// `nonzero` 留在 eager 不是遗漏：它的输出宽度由**数据**决定，而节点声明形状必须
/// 在前进之前给出，`[count, rank]` 里的 `count` 那时还不存在。要接线得先给一个上界
/// 再加运行期裁剪，那是另一版的事。`index_select` 没有这个问题——片数是索引张量的
/// 长度，形状推断看得到。
///
/// 三条判据：推断的轴解析（含负轴）、声明与推断不一致必须拒、执行与 eager 逐位相同。
test "inference replaces the selected axis and keeps the rest" {
  // 轴 1：`[2,3]` 数据被长度 4 的索引取片 → `[2,4]`。
  assert_eq(IndexSelect.infer_shape([[2, 3], [4]], [1.0]), [2, 4])
  // 轴 0：首轴被索引长度替换，其余不动。
  assert_eq(IndexSelect.infer_shape([[2, 3], [5]], [0.0]), [5, 3])
  // 负轴从右数，与 `dim_of` 的既有口径一致：`-1` 在 rank 2 上就是轴 1。
  assert_eq(IndexSelect.infer_shape([[2, 3], [2]], [-1.0]), [2, 2])
  // rank-0 没有轴可切。
  let scalar = try {
    ignore(IndexSelect.infer_shape([[], [3]], [0.0]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(scalar, "index_select needs at least one axis")
  // 索引必须是 rank-1：形状规则只能看到形状，看到 rank 2 就得拒，
  // 否则「按行取片」与「按二维索引取片」这两种意思会被同一条规则蒙混过去。
  let index_rank = try {
    ignore(IndexSelect.infer_shape([[2, 3], [2, 2]], [0.0]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(
    index_rank, "index_select expects a rank-1 index tensor, got rank 2",
  )
  // 轴越界报的是调用方写的那个轴号。
  let axis = try {
    ignore(IndexSelect.infer_shape([[2, 3], [2]], [2.0]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  // 前缀是 `dim_of` 的通用句子（`gather` 等算子也走同一处打印），不是带算子名的版本 ——
  // 开发期自然红 ① 就是这里：我按消息形态手写了一个带 `index_select` 的期望。
  assert_eq(axis, "dimension 2 out of range for rank 2")
}

///|
test "the graph runs the same slices as eager, axis 0 and axis 1" {
  let data = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let cpu : &Backend = CpuRefBackend::new()
  // 两条轴各用一组**落在各自轴长之内**的索引：轴 0 只有 2 行、轴 1 有 3 列，
  // 同一组 `[2, 0]` 在轴 0 上就是越界（开发期自然红 ②）。
  let cases : Array[(Double, Int32, Array[Int32], Array[Int32])] = [
    (0.0, 0, [1, 0], [2, 3]),
    (1.0, 1, [2, 0], [2, 2]),
    (-1.0, 1, [2, 0], [2, 2]),
  ]
  for c in cases {
    let (axis, d, picks, out_shape) = c
    let idx = @tensor.Tensor::from_data(
      [picks[0].to_double(), picks[1].to_double()],
      [2],
      dtype=@core.I32,
    )
    let g = Graph::new(2)
    let node = g.add_node(IndexSelect, [0, 1], out_shape, attrs=[axis])
    g.set_outputs([node])
    let out = execute_with_plan(g, [data, idx], plan(g, [cpu])).outputs()[0]
    let want = @ops.index_select(data, d, picks)
    assert_eq(out.shape, want.shape)
    for i in 0..<want.numel() {
      assert_eq(out.data[i], want.data[i])
    }
  }
}

///|
test "a declaration that disagrees with inference is refused on the way in" {
  // 声明 `[2,3]` 而推断 `[2,2]`：能在读入时拒，说明推断真的算了这条规则，
  // 而不是把声明原样传下去。
  let g = Graph::new(2)
  let node = g.add_node(IndexSelect, [0, 1], [2, 3], attrs=[1.0])
  g.set_outputs([node])
  let refused = try {
    ignore(graph_from_json_string(g.to_json_string(input_shapes=[[2, 3], [2]])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(refused.has_prefix("ShapeMismatch"))
}

///|
test "an out-of-range index is caught at execution, quoting the caller's number" {
  // 形状规则看不到值，所以越界只能在执行时判 —— 而执行时判的那句必须报调用方写的数。
  let data = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let idx = @tensor.Tensor::from_data([5.0], [1], dtype=@core.I32)
  let g = Graph::new(2)
  let node = g.add_node(IndexSelect, [0, 1], [2, 1], attrs=[1.0])
  g.set_outputs([node])
  let msg = try {
    ignore(
      execute_with_plan(g, [data, idx], plan(g, [CpuRefBackend::new()])).outputs(),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "IndexOutOfBounds: index_select index 5 outside [0, 2) on axis 1",
  )
}

///|
test "the operator survives a document round trip and still runs" {
  let g = Graph::new(2)
  let node = g.add_node(IndexSelect, [0, 1], [2, 2], attrs=[-1.0])
  g.set_outputs([node])
  let doc = g.to_json_string(input_shapes=[[2, 3], [2]])
  // 拼写是 `index_select`，与 `OpKind::to_str` 同一张表；读回来的图再跑一遍，
  // 结果与直接执行该节点逐位相同。
  assert_true(doc.contains("\"index_select\""))
  let back = graph_from_json_string(doc)
  let data = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let idx = @tensor.Tensor::from_data([2.0, 0.0], [2], dtype=@core.I32)
  let cpu : &Backend = CpuRefBackend::new()
  let out = execute_with_plan(back, [data, idx], plan(back, [cpu])).outputs()[0]
  let want = @ops.index_select(data, 1, [2, 0])
  for i in 0..<want.numel() {
    assert_eq(out.data[i], want.data[i])
  }
  // wasm 也在声明之内：它只搬数据不做算术，f32 模拟是精确的。
  let wasm = WasmBackend::new()
  assert_true((wasm : &Backend).supports_op(IndexSelect))
}
