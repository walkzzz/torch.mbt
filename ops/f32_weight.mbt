///|
/// `[out, in]` 行主序权重，元素按 f32 存贮——同样形状比 `Tensor` 少一半字节。
///
/// 为什么单独一个类型而不是让 `Tensor` 换容器：`Tensor.data` 是 `Array[Double]`，
/// 全库 1800 多条用例、每个算子都直接读它；换容器是一次跨全仓的改动。decode 的
/// 瓶颈只在「读权重」这一步，所以先把这一条路单独做成 f32，其它算子照旧 f64：
/// **存贮层的一次局部改造，不是全库口径变更**。
///
/// 只用于推理：没有反向、不接图。`from_tensor` 是唯一入口（一次性转换，之后每次
/// 前向只搬一半字节）；`to_tensor` 供对拍与调试。
///
/// 收益的前提是**乘加也在 f32 上**：内核用 `Float` 累加，只在写回时 `to_double`。
/// 同轮比值实测见 .csiv/evidence/s315-f32-weight.md（12 轮交错测量，最差一轮 1.25x、均值 1.56x；
/// 若把累加放回 f64，每个元素一次 `to_double` 就把收益吃掉，比值跌到 1.0x 上下）。
pub struct F32Weight {
  rows : Int32
  cols : Int32
  data : Array[Float]
}

///|
/// 行数（`[out, in]` 的 `out`）。
pub fn F32Weight::rows(self : F32Weight) -> Int32 {
  self.rows
}

///|
/// 列数（`[out, in]` 的 `in`）。
pub fn F32Weight::cols(self : F32Weight) -> Int32 {
  self.cols
}

///|
/// 元素个数。
pub fn F32Weight::numel(self : F32Weight) -> Int32 {
  self.rows * self.cols
}

///|
/// 字节数：f32 是 4 字节/元素。
pub fn F32Weight::bytes(self : F32Weight) -> Int32 {
  self.numel() * 4
}

///|
/// 把一张 rank-2 的 `[out, in]` 权重转成 f32 存贮。转换只有这一次，之后每次前向
/// 不再整块摊平、也不再整块拷贝。
pub fn F32Weight::from_tensor(
  weight : @tensor.Tensor,
) -> F32Weight raise @core.TorchError {
  if weight.rank() != 2 {
    raise @core.InvalidArgument(
      "F32Weight needs a rank-2 weight, got rank \{weight.rank()}",
    )
  }
  if weight.dtype == @core.BOOL {
    raise @core.InvalidArgument("F32Weight cannot hold a BOOL weight")
  }
  let rows = weight.shape[0]
  let cols = weight.shape[1]
  let n = rows * cols
  let src = weight.data
  let data : Array[Float] = Array::make(n, 0.0)
  let mut i = 0
  // 读侧不检查：`i < n` 且 `src` 就是这张权重自己的缓冲（`data.length() == n`）。
  while i < n {
    data.unsafe_set(i, Float::from_double(src.unsafe_get(i)))
    i = i + 1
  }
  { rows, cols, data, }
}

///|
/// 还原成 f64 的 `Tensor`（同一份数值，f32 精度的）。只给对拍与调试用：它会把
/// 一半字节再胀回去，前向里不该出现。
pub fn F32Weight::to_tensor(
  self : F32Weight,
) -> @tensor.Tensor raise @core.TorchError {
  let n = self.numel()
  let out = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    out.unsafe_set(i, self.data.unsafe_get(i).to_double())
    i = i + 1
  }
  @tensor.Tensor::from_data(out, [self.rows, self.cols])
}

///|
/// 一行输入点一行 f32 权重：`out[j] = Σ_p x[p] · w[j, p]`，八行输出一组。
///
/// 与 `linear_row_into` 同构，区别在**整条链都在 f32 上**：权重按 f32 读、输入按
/// f32 读、八个累加器也是 `Float`，每轮这一步只有一次 4 字节载入和一次 f32 乘加，
/// 写回输出时才 `to_double`。累加仍是 `p` 递增的单链，舍入误差见
/// `ops/f32_weight_wbtest.mbt`（`in=768` 时相对误差 1e-6 量级）。
fn linear_row_f32_into(
  wd : Array[Float],
  w_off : Int32,
  k : Int32,
  n : Int32,
  xf : Array[Float],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let mut j = 0
  while j + 8 <= n {
    let w0 = w_off + j * k
    let w1 = w0 + k
    let w2 = w1 + k
    let w3 = w2 + k
    let w4 = w3 + k
    let w5 = w4 + k
    let w6 = w5 + k
    let w7 = w6 + k
    let mut a0 : Float = 0.0
    let mut a1 : Float = 0.0
    let mut a2 : Float = 0.0
    let mut a3 : Float = 0.0
    let mut a4 : Float = 0.0
    let mut a5 : Float = 0.0
    let mut a6 : Float = 0.0
    let mut a7 : Float = 0.0
    let mut p = 0
    while p < k {
      let v = xf.unsafe_get(x_off + p)
      a0 = a0 + wd.unsafe_get(w0 + p) * v
      a1 = a1 + wd.unsafe_get(w1 + p) * v
      a2 = a2 + wd.unsafe_get(w2 + p) * v
      a3 = a3 + wd.unsafe_get(w3 + p) * v
      a4 = a4 + wd.unsafe_get(w4 + p) * v
      a5 = a5 + wd.unsafe_get(w5 + p) * v
      a6 = a6 + wd.unsafe_get(w6 + p) * v
      a7 = a7 + wd.unsafe_get(w7 + p) * v
      p = p + 1
    }
    out.unsafe_set(o_off + j, a0.to_double())
    out.unsafe_set(o_off + j + 1, a1.to_double())
    out.unsafe_set(o_off + j + 2, a2.to_double())
    out.unsafe_set(o_off + j + 3, a3.to_double())
    out.unsafe_set(o_off + j + 4, a4.to_double())
    out.unsafe_set(o_off + j + 5, a5.to_double())
    out.unsafe_set(o_off + j + 6, a6.to_double())
    out.unsafe_set(o_off + j + 7, a7.to_double())
    j = j + 8
  }
  while j < n {
    let base = w_off + j * k
    let mut acc : Float = 0.0
    let mut p = 0
    while p < k {
      acc = acc + wd.unsafe_get(base + p) * xf.unsafe_get(x_off + p)
      p = p + 1
    }
    out.unsafe_set(o_off + j, acc.to_double())
    j = j + 1
  }
}

///|
/// `x @ wᵀ + b`，`w` 是 f32 存贮的 `[out, in]` 权重——decode 投影读一半字节的那条路。
///
/// 语义与 `linear_transposed(x, w, bias)` 相同：`x` 的最后一维是 `in`，输出把
/// 最后一维换成 `out`，`bias` 是 `[out]`（可选，按 `x.dtype` 舍入后相加，与
/// `linear_transposed` 同一份掩码规则）。
///
/// 只用于推理：权重不在图里，因此**梯度不会流回 `weight`**；`x` 需要梯度的调用
/// 直接报错而不是静默断链（`linear_transposed_f32 needs a detached input`）。
///
/// 两个精度口径，别混：权重只在 `from_tensor` 那一次按 f32 舍入；**累加全程 f32**，
/// 所以结果是「f32 累加」的答案，与 f64 路径的差随 `in` 增长，`in=768` 时相对
/// 1e-6 量级（`ops/f32_weight_wbtest.mbt` 按 1e-5 卡）。
pub fn linear_transposed_f32(
  x : @tensor.Tensor,
  weight : F32Weight,
  bias : @tensor.Tensor?,
) -> @tensor.Tensor raise @core.TorchError {
  let xr = x.rank()
  if xr < 1 {
    raise @core.InvalidArgument(
      "linear_transposed_f32 needs at least one input axis",
    )
  }
  let n = weight.rows()
  let k = weight.cols()
  if x.shape[xr - 1] != k {
    raise @core.ShapeMismatch(
      "linear_transposed_f32 expects last dim \{k}, got \{x.shape[xr - 1]}",
    )
  }
  let xd = x.data
  if @core.is_grad_enabled() && x.requires_grad {
    raise @core.InvalidArgument(
      "linear_transposed_f32 needs a detached input: an f32 weight has no gradient",
    )
  }
  match bias {
    Some(b) => {
      if b.rank() != 1 || b.shape[0] != n {
        raise @core.ShapeMismatch(
          "linear_transposed_f32 bias must be [\{n}], got \{@core.shape_to_str(b.shape)}",
        )
      }
      if b.dtype != x.dtype || b.device != x.device {
        raise @core.ShapeMismatch(
          "linear_transposed_f32 bias must match the input dtype and device",
        )
      }
    }
    None => ()
  }
  let mut rows = 1
  for i in 0..<(xr - 1) {
    rows = rows * x.shape[i]
  }
  // 输入按 f32 摊一份：`rows × k` 个元素，比输出缓冲还小，且省掉内层每次
  // `to_double`——这一份转换是整条 f32 链能成立的前提。
  let xf : Array[Float] = Array::make(rows * k, 0.0)
  let mut q = 0
  while q < rows * k {
    xf.unsafe_set(q, Float::from_double(xd.unsafe_get(q)))
    q = q + 1
  }
  let data = Array::make(rows * n, 0.0)
  let mut r = 0
  while r < rows {
    linear_row_f32_into(weight.data, 0, k, n, xf, r * k, data, r * n)
    r = r + 1
  }
  match bias {
    Some(b) => {
      let bd = b.data
      let dt = x.dtype
      let mut r2 = 0
      while r2 < rows {
        let base = r2 * n
        let mut j = 0
        while j < n {
          data.unsafe_set(
            base + j,
            dt.cast_value(
              dt.cast_value(data.unsafe_get(base + j)) + bd.unsafe_get(j),
            ),
          )
          j = j + 1
        }
        r2 = r2 + 1
      }
    }
    None => ()
  }
  let out_shape = Array::make(xr, 0)
  for i in 0..<(xr - 1) {
    out_shape[i] = x.shape[i]
  }
  out_shape[xr - 1] = n
  @tensor.Tensor::from_data(data, out_shape, dtype=x.dtype, device=x.device)
}
