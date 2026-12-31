///|
/// 快路径与参考实现的逐位对拍（`einsum_sweep` vs `einsum_sweep_reference`）。
///
/// 换掉参考实现的前提是「同一个输入、同一串加法顺序」，所以这里的判据是
/// `atol=0, rtol=0` 的**逐位相等**，不是容差内接近：前向与两侧梯度都比。
/// 覆盖到的形状正是生产里在跑的：矩阵乘、注意力 `scores`（5 维 × 4 维）、
/// `attn@v`（5 维 × 4 维）、外积（无收缩轴）、多轴收缩、以及一侧缺轴的广播。

///|
fn sweep_pair(
  shape_a : Array[Int32],
  shape_b : Array[Int32],
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let na = @core.numel(shape_a)
  let nb = @core.numel(shape_b)
  let da = Array::make(na, 0.0)
  let db = Array::make(nb, 0.0)
  for i in 0..<na {
    da[i] = (i * 7 % 13).to_double() * 0.25 - 1.5
  }
  for i in 0..<nb {
    db[i] = (i * 5 % 11).to_double() * 0.5 - 2.0
  }
  (
    @tensor.Tensor::from_data(da, shape_a, requires_grad=true),
    @tensor.Tensor::from_data(db, shape_b, requires_grad=true),
  )
}

///|
fn sweep_check(
  spec : String,
  shape_a : Array[Int32],
  shape_b : Array[Int32],
) -> Bool raise @core.TorchError {
  let (fa, fb) = sweep_pair(shape_a, shape_b)
  let (ra, rb) = sweep_pair(shape_a, shape_b)
  let fast = einsum_impl(spec, fa, fb)
  let slow = einsum_impl(spec, ra, rb, reference=true)
  if fast.shape != slow.shape {
    return false
  }
  let mut i = 0
  while i < fast.numel() {
    if fast.data[i] != slow.data[i] {
      return false
    }
    i = i + 1
  }
  // 梯度：同一个 `sum(out)` 上游，两侧都要逐位相同
  let lf = sum(fast)
  let ls = sum(slow)
  lf.backward()
  ls.backward()
  let gfa = fa.grad.unwrap()
  let gra = ra.grad.unwrap()
  let gfb = fb.grad.unwrap()
  let grb = rb.grad.unwrap()
  if gfa.length() != gra.length() || gfb.length() != grb.length() {
    return false
  }
  let mut j = 0
  while j < gfa.length() {
    if gfa[j] != gra[j] {
      return false
    }
    j = j + 1
  }
  let mut k = 0
  while k < gfb.length() {
    if gfb[k] != grb[k] {
      return false
    }
    k = k + 1
  }
  true
}

///|
test "fast sweep is bit-identical to the reference on every production shape" {
  // 矩阵乘
  assert_true(sweep_check("ij,jk->ik", [2, 3], [3, 4]))
  // 注意力 scores：q [b, n_kv, n_rep, t, hd] × k [b, n_kv, s, hd] -> [b, n_kv, n_rep, t, s]
  assert_true(sweep_check("bgrtd,bgsd->bgrts", [1, 4, 3, 2, 5], [1, 4, 6, 5]))
  // 注意力加权：p [b, n_kv, n_rep, t, s] × v [b, n_kv, s, hd] -> [b, n_kv, n_rep, t, hd]
  assert_true(sweep_check("bgrts,bgsd->bgrtd", [1, 4, 3, 2, 6], [1, 4, 6, 5]))
  // 外积：没有收缩轴
  assert_true(sweep_check("i,j->ij", [2], [3]))
  // 多轴收缩：a、b、c 三个轴一起消掉
  assert_true(sweep_check("abcd,abce->de", [2, 2, 2, 3], [2, 2, 2, 4]))
  // 一侧缺输出轴（广播）
  assert_true(sweep_check("ij,j->i", [2, 3], [3]))
  // 批内单轴收缩，输出顺序与输入不同
  assert_true(sweep_check("bik,bjk->bij", [2, 2, 3], [2, 2, 3]))
  // 单元素退化
  assert_true(sweep_check("i,i->", [3], [3]))
  // 单收缩轴不是 a 的末轴：`j` 在 a 里的步长是第二维长度（4），不是 1。
  // 缺这条时「步长写死成 1」的变异能活下来（M1，实测 SURVIVED）。
  assert_true(sweep_check("jk,jk->k", [3, 4], [3, 4]))
  // 同上但两侧都不是末轴：`j` 在 a 里步长 4、在 b 里步长 3
  assert_true(sweep_check("jk,kj->k", [3, 4], [4, 3]))
}
