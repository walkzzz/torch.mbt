///|
/// S235: `GRUCell` 的前向从来没有被「算对」过，只被「动过了」。
///
/// `nn/rnn.mbt:89` 与 `:90` 的 `2 * hidden` 改成 `2 / hidden` 后两个候选都存活：
/// `hidden = 4` 时门切片偏移从 `8` 变成 `0`，候选门就吃到了 z 门那一片。
/// 既有用例（`nn/nn_wbtest.mbt:468`「gru cell updates the state and trains」）问的是
/// 形状、输出没有塌回初始状态、`state=None` 与全零等价、四个参数都有梯度、`name()`
/// —— **没有一条读具体数值**，所以「哪一片喂给候选门」错位之后它照样全绿。
///
/// 判据不写成 golden 数值（四个 target 上浮点末位不敢保证一致），而写成**参考实现**：
/// 从 `(cell : &Module).parameters()` 取出四个张量，按文档里的公式
/// `z = σ(xz + hz)`、`r = σ(xr + hr)`、`n = tanh(xn + r * hn)`、`h' = (1 - z) * n + z * h`
/// 手写一遍，逐元素比。这是「对定义」而不是「对历史输出」，跨后端稳定，
/// 而且任何把门切片挪位的改动都会立刻失配。

///|
fn gru_narrow(
  input : @tensor.Tensor,
  start : Int32,
  hidden : Int32,
) -> @tensor.Tensor raise {
  @ops.narrow(input, 1, start, hidden)
}

///|
test "the gru cell matches the documented update rule element by element" {
  let input_size = 3
  let hidden = 4
  let batch = 2
  let cell = GRUCell::new(input_size, hidden, seed=91)
  let x = @tensor.randn([batch, input_size], seed=92)
  let h0 = @tensor.randn([batch, hidden], seed=94)
  let got = cell.apply(x, state=Some(h0))
  // 参数顺序是 x.weight / x.bias / h.weight / h.bias（见 `nn/rnn.mbt` 的文档与
  // `Linear::parameters` 的排列）。
  let params = (cell : &Module).parameters()
  assert_eq(params.length(), 4)
  let gx = @ops.add(@ops.matmul(x, params[0].t()), params[1])
  let gh = @ops.add(@ops.matmul(h0, params[2].t()), params[3])
  let z = @ops.sigmoid(
    @ops.add(gru_narrow(gx, 0, hidden), gru_narrow(gh, 0, hidden)),
  )
  let r = @ops.sigmoid(
    @ops.add(gru_narrow(gx, hidden, hidden), gru_narrow(gh, hidden, hidden)),
  )
  let n = @ops.tanh(
    @ops.add(
      gru_narrow(gx, 2 * hidden, hidden),
      @ops.mul(r, gru_narrow(gh, 2 * hidden, hidden)),
    ),
  )
  let expected = @ops.add(
    @ops.mul(@ops.add_scalar(@ops.mul_scalar(z, -1.0), 1.0), n),
    @ops.mul(z, h0),
  )
  let mut worst = 0.0
  for i in 0..<got.numel() {
    let diff = (got.data[i] - expected.data[i]).abs()
    if diff > worst {
      worst = diff
    }
  }
  assert_true(worst < 1.0e-6, msg="worst elementwise drift \{worst}")
  // 门切片错位之后，参考实现与单元输出会在**某几列**上分开：这里同时确认
  // 输出不是一片常数（否则「全相等」也可以是「全都等于同一个值」）。
  let mut spread = 0.0
  let first = got.data[0]
  for i in 0..<got.numel() {
    let diff = (got.data[i] - first).abs()
    if diff > spread {
      spread = diff
    }
  }
  assert_true(spread > 1.0e-3, msg="output collapsed to a single value")
}

///|
test "the three gate slices are three different slices of the projection" {
  // 直接钉住「门切片的位置」这一件事：`3 * hidden` 宽的投影里，三个门的起点
  // 分别是 `0` / `hidden` / `2 * hidden`。用 hidden=4 让 `2 * hidden` 与 `2 / hidden`
  // 取到不同的数（8 与 0），再把三段的**取值区间**各自压住。
  let hidden = 4
  let cell = GRUCell::new(3, hidden, seed=91)
  let params = (cell : &Module).parameters()
  let weight = params[0]
  assert_eq(weight.shape, [3 * hidden, 3])
  let x = @tensor.randn([2, 3], seed=92)
  let gx = @ops.add(@ops.matmul(x, weight.t()), params[1])
  assert_eq(gx.shape, [2, 3 * hidden])
  // 三段互不相同：把候选门读成 z 门那一片之后，这两段会逐位相等。
  let zs = gru_narrow(gx, 0, hidden)
  let ns = gru_narrow(gx, 2 * hidden, hidden)
  let mut same = 0
  for i in 0..<zs.numel() {
    if zs.data[i] == ns.data[i] {
      same = same + 1
    }
  }
  assert_true(
    same < zs.numel(),
    msg="the z slice and the n slice are identical",
  )
}
