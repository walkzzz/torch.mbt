///|
/// 一个**常量 f32 权重**的全连接层：`y = x Wᵀ + b`，`W` 是 `[out, in]` 的 f32 存贮。
///
/// 与 `Linear` 的差别只有一条，但这条决定了它能用在哪儿：`Linear` 的权重是一个
/// 可训练的 `Tensor`（`Array[Double]`，8 字节/元素，在 `parameters()` 里），
/// `F32Linear` 的权重是 `@ops.F32Weight`（4 字节/元素，**不在** `parameters()` 里）。
/// 所以它是**推理专用**的一层：装载量化权重后，decode 投影读一半字节，代价是
/// 梯度不会流回权重——`x` 需要梯度时 `@ops.linear_transposed_f32` 直接报错，
/// 而不是静默断链。
///
/// 两个精度口径，别混：
/// - 权重只在 `new` / `from_linear` 那一次按 f32 舍入，之后每次前向不再拷贝；
/// - **累加全程 f32**，所以答案是「f32 累加」的答案：`in = 768` 时与 f64 路径的相对
///   差在 1e-6 量级（0.1.469 的实测 1.06e-6）。
///
/// 为什么不是给 `Linear` 加一个 `f32` 开关：`Module::parameters` 的类型是
/// `Array[@tensor.Tensor]`，f32 权重放不进去；硬塞就要在 `Tensor` 里换存贮容器，
/// 那是跨全仓的口径变更（`Tensor.data` 恒为 `Array[Double]`），不在一片里收。
pub struct F32Linear {
  weight : @ops.F32Weight
  bias : @tensor.Tensor?
  in_features : Int32
  out_features : Int32
}

///|
/// 从一张 `[out, in]` 的 f64 权重张量构造（这一次按 f32 舍入），`bias` 可选且必须是
/// `[out]`。
///
/// 权重只读一遍就再不进图，所以这里允许传一张 `requires_grad` 的权重：它只是数值
/// 来源，梯度不会回来（要保留可训练性就别用这一层）。
pub fn F32Linear::new(
  weight : @tensor.Tensor,
  bias~ : @tensor.Tensor? = None,
) -> F32Linear raise @core.TorchError {
  if bias is Some(b) {
    // 形状与 `in` 无关，所以在构造期就判掉：一个错的 bias 长度要到前向才炸，
    // 那时调用方已经在跑整个模型了。
    if b.rank() != 1 || b.shape[0] != weight.shape[0] {
      raise @core.ShapeMismatch(
        "F32Linear bias must be [\{weight.shape[0]}], got \{@core.shape_to_str(b.shape)}",
      )
    }
  }
  let w = @ops.F32Weight::from_tensor(weight)
  { weight: w, bias, in_features: w.cols(), out_features: w.rows(), }
}

///|
/// 把一张已有的 `Linear` 原样转成 f32 存贮的层：权重与 bias **引用同一份张量**，
/// 不复制、不改调用方手里的那份。用来「训练完再量化」这条最常见路径：
///
/// ```moonbit nocheck
/// let trained = @nn.Linear::new(768, 768)
/// // …训练…
///
/// let infer = @nn.F32Linear::from_linear(trained)
/// ```
///
/// 转换是有损的（f32 舍入一次），且此后 `trained.weight` 的更新不会再反映到这里——
/// 这是刻意的：两层的存贮宽度不同，静默共享会让「改了权重却不变」变成一个谜。
pub fn F32Linear::from_linear(
  layer : Linear,
) -> F32Linear raise @core.TorchError {
  F32Linear::new(layer.weight(), bias=layer.bias_tensor())
}

///|
/// `y = x Wᵀ + b`；`x` 的最后一维必须是 `in`，其余维度原样保留。
///
/// 语义与 `Linear::apply` 相同——同样 reshape 成 `[-1, in]`、算完再 reshape 回去，
/// 所以两个层的输出形状规则一致，替换时不会出现「一个接受 `[B, T, C]` 另一个只
/// 接受 `[B, C]`」这种岔子。
pub fn F32Linear::apply(
  self : F32Linear,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() < 1 || x.shape[x.rank() - 1] != self.in_features {
    raise @core.ShapeMismatch(
      "F32Linear expects last dim \{self.in_features}, got \{@core.shape_to_str(x.shape)}",
    )
  }
  let flat = x.reshape([-1, self.in_features])
  let y = @ops.linear_transposed_f32(flat, self.weight, self.bias)
  let out_shape = Array::make(x.rank(), 0)
  for i in 0..<(x.rank() - 1) {
    out_shape[i] = x.shape[i]
  }
  out_shape[x.rank() - 1] = self.out_features
  y.reshape(out_shape)
}

///|
/// 权重按 f32 存贮后的字节数（与 `weight().bytes()` 相同），给「这一层占多少显存」用。
pub fn F32Linear::weight_bytes(self : F32Linear) -> Int32 {
  self.weight.bytes()
}

///|
/// `[out, in]` 的维度，按 `(out, in)` 顺序——与 `Linear` 的 `in` / `out` 同名同义。
pub fn F32Linear::in_features(self : F32Linear) -> Int32 {
  self.in_features
}

///|
pub fn F32Linear::out_features(self : F32Linear) -> Int32 {
  self.out_features
}

///|
/// 还原成 f64 张量。只给对拍与调试用：它会把一半字节再胀回去，前向里不该出现。
pub fn F32Linear::weight_tensor(
  self : F32Linear,
) -> @tensor.Tensor raise @core.TorchError {
  self.weight.to_tensor()
}

///|
pub fn F32Linear::bias_tensor(self : F32Linear) -> @tensor.Tensor? {
  self.bias
}

///|
pub impl Module for F32Linear with fn forward(self, x) {
  self.apply(x)
}

///|
/// 只有 bias 是参数：权重是常量存贮，`zeros_grad` / `count_parameters` / 优化器都
/// 不该看见它。这条是这一层与原 `Linear` 的**唯一**接口级差异，写在这里是为了让
/// 「参数少了一个」变成文档而不是意外。
pub impl Module for F32Linear with fn parameters(self) {
  match self.bias {
    Some(b) => [b]
    None => []
  }
}

///|
pub impl Module for F32Linear with fn parameter_names(self) {
  match self.bias {
    Some(_) => ["bias"]
    None => []
  }
}

///|
pub impl Module for F32Linear with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for F32Linear with fn name(self) {
  "F32Linear(\{self.in_features}, \{self.out_features})"
}
