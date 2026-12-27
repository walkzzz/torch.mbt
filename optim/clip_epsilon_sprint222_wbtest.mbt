///|
/// S222: 两条裁剪路径都用 `max_norm / (norm + 1.0e-6)` 这个式子。那个 `1e-6` 的
/// 作用是把分母推离 0，所以它必须**加**在范数上：改成减，唯一看不见的地方恰好是
/// 既有用例覆盖的那片——范数远大于 1e-6 时，加减 1e-6 的差别淹没在容差里。
///
/// 能看见的区域是 `max_norm < norm < 1e-6`：此时 `norm - 1e-6 < 0`，缩放因子变负，
/// 梯度被**反向并放大**（`norm` 越接近 `1e-6`，放大越多），而 `norm == 1e-6` 正好
/// 除以 0，整条梯度变 `inf`。裁剪存在的理由是「把爆炸的一步压回预算内」，
/// 反向放大是它最不该做的事。
///
/// 判据写在契约层而不是算式层：**方向不变、结果有限、幅度不超预算**。
/// 这样换成 `norm.max(1e-6)` 一类等价写法仍然通过。
fn s222_param(values : Array[Double]) -> @tensor.Tensor raise @core.TorchError {
  let p = @tensor.Tensor::from_data(
    values,
    [values.length()],
    requires_grad=true,
  )
  match p.grad {
    Some(_) => ()
    None => {
      let loss = @ops.mul(p, p)
      loss.backward()
    }
  }
  p
}

///|
fn s222_set_grad(
  p : @tensor.Tensor,
  value : Double,
) -> Unit raise @core.TorchError {
  match p.grad {
    Some(g) => g[0] = value
    None => raise @core.InvalidArgument("gradient missing")
  }
}

///|
fn s222_grad0(p : @tensor.Tensor) -> Double raise @core.TorchError {
  match p.grad {
    Some(g) => g[0]
    None => raise @core.InvalidArgument("gradient missing")
  }
}

///|
/// `5e-7 > max_norm = 1e-7`：裁剪该发生，而分母在 `1e-6` 之下。
/// 右答案 `1e-7 / 1.5e-6 ≈ 6.67e-2` 是正的且小于 1；减号写法给出 `-0.2`，
/// 也就是方向反了、幅度还涨了 25 倍。
test "clip_grad_norm keeps the direction when the norm is under the epsilon" {
  let w = s222_param([1.0])
  s222_set_grad(w, 5.0e-7)
  let norm = clip_grad_norm([w], 1.0e-7)
  assert_true(norm > 0.0)
  let g = s222_grad0(w)
  assert_true(g > 0.0)
  assert_true(g.abs() <= 1.0e-7)
}

///|
/// `norm == 1e-6` 是分母的那个零点：加号写法给 `1e-7 / 2e-6`，减号写法除以 0，
/// 整条梯度变 `inf`。判据只问「结果有限」。
test "clip_grad_norm stays finite when the norm equals the epsilon" {
  let w = s222_param([1.0])
  s222_set_grad(w, 1.0e-6)
  ignore(clip_grad_norm([w], 1.0e-7))
  let g = s222_grad0(w)
  assert_true(!g.is_inf())
  assert_true(!g.is_nan())
  assert_true(g > 0.0)
  assert_true(g.abs() <= 1.0e-7)
}

///|
/// 逐参数版本是同一条式子的第二份实现，同一个零点也同样能到：
/// 参数自己的范数 `5e-7` 低于 `1e-6`，而预算 `1e-7` 更小。
test "clip_grad_norm_per_param keeps the direction under the epsilon" {
  let w = s222_param([1.0])
  s222_set_grad(w, 5.0e-7)
  let report = clip_grad_norm_per_param([w], 1.0e-7)
  assert_true(report > 0.0)
  let g = s222_grad0(w)
  assert_true(g > 0.0)
  assert_true(g.abs() <= 1.0e-7)
  // 记账也必须说「裁到了 1e-7」，不能因为放大而报一个更大的数。
  assert_true(report <= 1.0e-7)
}
