///|
/// S160：`ops/util.mbt::numel_of` 是库里第三份「形状一共多少元素」的实现。
///
/// 0.1.316 之前它和 `@core.numel` 长得不像：那边 Int64 累乘、超限抛错，
/// 这边 `n = n * d` 的 Int32 累乘、超限静默回绕。三份实现（`core/shape.mbt`、
/// `tensor/view.mbt`、`ops/util.mbt`）早就该是同一个判据，只是一直没人把它们摆在一起看。
///
/// 静默回绕的伤害不在「算错了」——算错了下游 `tracked_output` 会拒。
/// 伤害在**它算出来的那个小数字是一个看起来合法的缓冲长度**：`[65536, 65536]` 回绕成 0，
/// `Array::make(0)` 顺利返回，而坐标按 4 亿个位置展开。等到下游拒的时候，
/// 报错地点离出错地点隔了好几层，读栈的人先怀疑自己的形状写错了。

///|
fn s160_message(shape : Array[Int32]) -> String {
  try {
    numel_of(shape) |> ignore
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "other"
  }
}

///|
test "s160 numel_of rejects an over-limit shape instead of wrapping" {
  // 2^32 回绕成 0：旧实现返回 0，`Array::make(0)` 是一块空缓冲。
  assert_eq(
    s160_message([65536, 65536]),
    "shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // 越限发生在第二步，第一步是合法的——就地停，报的是「算到这一步的积累值」，
  // 不是全部乘完的结果（后者会再绕一圈，判据自己就成了缺陷）。
  assert_eq(
    s160_message([2, 1073741824, 2]),
    "shape [2, 1073741824, 2] needs 2147483648 elements, above the 2147483647 limit",
  )
  // 两轴相乘刚好越过上限 1 个元素（单轴写不出 2^31——Int32 表示不了）。
  assert_eq(
    s160_message([1073741824, 2]),
    "shape [1073741824, 2] needs 2147483648 elements, above the 2147483647 limit",
  )
}

///|
test "s160 numel_of keeps the zero-axis and legal cases intact" {
  // 有 0 轴的形状一共 0 个元素：哪怕别的轴写得多大也不该报越限。
  // 这条单独钉住，是因为按轴累乘会先在 `2^30 * 2` 这步超限，
  // 把一个「空张量」判成越界——判据的顺序本身就是缺陷。
  assert_eq(s160_message([1073741824, 2, 0]), "no error")
  assert_eq(s160_message([0]), "no error")
  // 上限那一点仍然合法。
  assert_eq(s160_message([2147483647]), "no error")
  // 常规形状不变。
  assert_eq(s160_message([2, 3, 4]), "no error")
  assert_eq(s160_message([]), "no error")
}

///|
test "s160 broadcast_index_map inherits the same judge" {
  // 越限形状不再静默给出一块空 map，而是同一句诊断。
  assert_eq(
    s160_message([65536, 65536]),
    "shape [65536, 65536] needs 4294967296 elements, above the 2147483647 limit",
  )
  // 合法广播不受影响：map 的长度就是输出元素数。
  let map = broadcast_index_map([2, 3], [3])
  assert_eq(map.length(), 6)
  assert_eq(map, [0, 1, 2, 0, 1, 2])
}
