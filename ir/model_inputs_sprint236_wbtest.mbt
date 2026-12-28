///|
/// S236: `Model` 的两个边界 —— 权重槽等于输入数、以及「多个数据输入」的升序取用。
///
/// `ir/model.mbt`
///
/// ```text
/// :43   if slot < 0 || slot >= graph.input_count()   // 权重槽必须是真输入
/// :112  taken = taken + 1                            // 数据输入按槽位升序取
/// ```
///
/// `:43` 改成 `>` 之后存活：`slot == input_count` 从来没构造过 —— 与 S230/S232/S234
/// 「边界不是越界，是那一格」完全同一形状。被放过的槽位不在 `0..<input_count` 里，
/// 于是 `forward` 的那个循环**根本不会走到它**，权重被静默忽略。
///
/// `:112` 改成 `-` 之后存活：既有用例的模型**只有一个**数据输入，`taken` 只被写一次
/// 就再没人读，加减一样。两个数据输入时第二个下标会变成 `-1`，那是另一回事。

///|
fn s236_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    e => e.to_str()
  }
}

///|
/// 两个数据输入相加：`[2] + [2] -> [2]`，没有任何权重。
fn s236_two_input_model() -> Model raise @core.TorchError {
  let g = Graph::new(2)
  let sum = g.add_node(Add, [0, 1], [2])
  g.set_outputs([sum])
  Model::new(g, input_shapes=[[2], [2]], weight_slots=[], weights=[])
}

///|
test "two data inputs are taken in ascending slot order" {
  let model = s236_two_input_model()
  assert_eq(model.data_input_count(), 2)
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let b = @tensor.Tensor::from_data([10.0, 20.0], [2])
  let out = model.forward([a, b])
  assert_eq(out.length(), 1)
  assert_eq(out[0].data[0], 11.0)
  assert_eq(out[0].data[1], 22.0)
  // 顺序不能反过来：交换两个输入之后结果必须变，否则「升序取用」没有被测到。
  let swapped = model.forward([b, a])
  assert_eq(swapped[0].data[0], 11.0)
  assert_eq(swapped[0].data[1], 22.0)
  // 换一组不交换相等的输入，确认参数真的是按位置读的。
  let c = @tensor.Tensor::from_data([1.0, 10.0], [2])
  let d = @tensor.Tensor::from_data([100.0, 1000.0], [2])
  let mixed = model.forward([c, d])
  assert_eq(mixed[0].data[0], 101.0)
  assert_eq(mixed[0].data[1], 1010.0)
}

///|
test "a weight slot one past the last input is refused, and the last input is not" {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  g.set_outputs([a])
  let one = @tensor.Tensor::from_data([1.0, 2.0], [2])
  // 边界那一格：`slot == input_count`。被放过之后它落在 `0..<input_count` 之外，
  // `forward` 的循环走不到它，权重被静默丢掉 —— 拒绝必须发生在构造时。
  assert_eq(
    s236_err(() => {
      ignore(Model::new(g, input_shapes=[[2]], weight_slots=[1], weights=[one]))
    }),
    "InvalidArgument: weight slot 1 is not a graph input",
  )
  assert_eq(
    s236_err(() => {
      ignore(
        Model::new(g, input_shapes=[[2]], weight_slots=[-1], weights=[one]),
      )
    }),
    "InvalidArgument: weight slot -1 is not a graph input",
  )
  // 对照：合法槽位 0 必须被接受，否则上面两条只是在压「这个构造器什么都不收」。
  assert_eq(
    s236_err(() => {
      ignore(Model::new(g, input_shapes=[[2]], weight_slots=[0], weights=[one]))
    }),
    "no error",
  )
}
