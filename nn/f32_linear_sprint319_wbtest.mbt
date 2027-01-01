///|
/// S319 / 0.1.472：`nn.F32Linear` —— 把 0.1.469 的 f32 权重通路接进模型层
///
/// 之前 f32 权重只能直接调 `@ops.linear_transposed_f32`，模型层拿不到：`Linear`
/// 的权重是 `Tensor`（8 字节/元素、在 `parameters()` 里），而 f32 权重不是 `Tensor`。
/// 本版新增 `nn.F32Linear`（常量 f32 权重 + 可选 bias），判据分三组，互不替代：
///
/// 1. **数值**：权重落在 f32 可精确表示的网格上时，这一层与 f64 路径**逐位相同**
///    （证明 nn 层没有偷偷多舍入一次）；一般权重时与 `Linear` 的相对差 ≤ 5e-6
///    （给出上界，`in = 64` 实测 1.06e-6）。
/// 2. **形状**：rank-2 与 rank-3 输入的输出形状与 `Linear` 完全一致——替换层时不能
///    出现「一个吃 `[B,T,C]`、另一个只吃 `[B,C]`」。
/// 3. **接口**：`parameters()` 只含 bias（权重不在参数表里）、`parameter_names()`
///    与之对齐、`count_parameters` 因此只数 bias；需要梯度的输入被**拒绝**而不是
///    静默断链；错的 bias 长度在构造期就报。

///|
fn s319_weight(
  out_features : Int32,
  in_features : Int32,
  grid : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let n = out_features * in_features
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = ((i * 7 % 13).to_double() - 6.0) * grid
  }
  @tensor.Tensor::from_data(data, [out_features, in_features])
}

///|
test "s319 exact-grid weights go through the layer bit-identically to the f64 route" {
  // 0.125 的整数倍在 f32 里精确，乘加也落在 2^-3 网格上，所以这一层与 f64 路径
  // 必须逐位相同：如果 nn 层多舍入一次（比如建层时先 to_tensor 再回来）就会红。
  let w = s319_weight(24, 16, 0.125)
  let xdata = Array::make(16, 0.5)
  let x = @tensor.Tensor::from_data(xdata, [1, 16])
  let layer = F32Linear::new(w)
  let got = layer.apply(x)
  let want = @ops.linear_transposed(x, w, None)
  assert_eq(got.shape, [1, 24])
  for i in 0..<24 {
    assert_eq(got.data[i], want.data[i])
  }
}

///|
test "s319 from_linear stays within 5e-6 relative of the f64 layer" {
  // 一般权重（随机初始化）走 f32 存贮 + f32 累加，与 f64 层的差随 `in` 增长。
  let source = Linear::new(64, 96, seed=7)
  let layer = F32Linear::from_linear(source)
  let xdata = Array::makei(2 * 64, i => {
    (i * 3 % 11).to_double() * 0.0625 - 0.3125
  })
  let x = @tensor.Tensor::from_data(xdata, [2, 64])
  let got = layer.apply(x)
  let want = source.apply(x)
  assert_eq(got.shape, [2, 96])
  let mut scale_max = 0.0
  for i in 0..<(2 * 96) {
    let a = if want.data[i] < 0.0 { -want.data[i] } else { want.data[i] }
    if a > scale_max {
      scale_max = a
    }
  }
  let mut worst = 0.0
  for i in 0..<(2 * 96) {
    let diff = got.data[i] - want.data[i]
    let mag = if diff < 0.0 { -diff } else { diff }
    if mag > worst {
      worst = mag
    }
  }
  assert_true(worst <= 5.0e-6 * scale_max)
}

///|
test "s319 rank-3 input keeps its leading axes, same as Linear" {
  let source = Linear::new(8, 5, seed=3)
  let layer = F32Linear::from_linear(source)
  let x = @tensor.Tensor::from_data(
    Array::makei(2 * 3 * 8, i => (i % 7).to_double() * 0.125 - 0.375),
    [2, 3, 8],
  )
  assert_eq(layer.apply(x).shape, source.apply(x).shape)
  assert_eq(layer.apply(x).shape, [2, 3, 5])
}

///|
test "s319 parameters carry only the bias, and the names line up" {
  let source = Linear::new(8, 5, seed=3)
  let with_bias = F32Linear::from_linear(source)
  let m : &Module = with_bias
  // bias 是 `[out]` 的 5 个元素，权重不在参数表里。
  assert_eq(m.parameters().length(), 1)
  assert_eq(m.parameters()[0].shape, [5])
  assert_eq(m.parameter_names(), ["bias"])
  assert_eq(count_parameters(m), 5)
  assert_eq(m.name(), "F32Linear(8, 5)")
  // 无 bias 时参数表为空：`zeros_grad` / 优化器什么都不该看见。
  let w = s319_weight(5, 8, 0.25)
  let no_bias = F32Linear::new(w)
  let m2 : &Module = no_bias
  assert_eq(m2.parameters().length(), 0)
  assert_eq(m2.parameter_names().length(), 0)
  assert_eq(count_parameters(m2), 0)
  assert_eq(no_bias.in_features(), 8)
  assert_eq(no_bias.out_features(), 5)
}

///|
test "s319 a grad-carrying input is refused, not silently detached" {
  let w = s319_weight(4, 6, 0.25)
  let layer = F32Linear::new(w)
  let g = @tensor.Tensor::from_data(
    Array::make(6, 0.5),
    [1, 6],
    requires_grad=true,
  )
  let msg = try {
    ignore(layer.apply(g))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(msg.contains("needs a detached input"))
}

///|
test "s319 a wrong bias length is judged at construction, and the footprint halves" {
  let w = s319_weight(16, 8, 0.125)
  let bad_bias = @tensor.Tensor::from_data(Array::make(9, 1.0), [9])
  let msg = try {
    ignore(F32Linear::new(w, bias=Some(bad_bias)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(msg.contains("bias must be [16]"))
  // f32 存贮是 4 字节/元素：与同形状 f64 权重比正好一半。
  let layer = F32Linear::new(w)
  assert_eq(layer.weight_bytes(), 16 * 8 * 4)
  assert_eq(layer.weight_tensor().numel(), 16 * 8)
}
