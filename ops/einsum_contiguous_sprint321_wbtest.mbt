///|
/// S321 / 0.1.474：`einsum` 不再对**已经连续**的操作数白拷一遍
///
/// `Tensor::contiguous()` 是 `copy()` 的同义词——不看 `is_contiguous()`，无条件复制整块
/// buffers，而 `from_data` 内部还会再逐元素 `cast_value` 一遍。于是每次 `einsum` 对两个
/// 操作数各拷两次：`scores` 形状（8448 个 double）实测 65 µs / 94 µs 的调用时间，而其中
/// 真正的算术只有 0.006 µs。修法只在调用点（`ops/einsum.mbt`）：先问 `is_contiguous()`，
/// 连续就直接用原张量，不连续才拷。
///
/// 本仓的张量**全是连续布局**（`transpose` 之类都物化数据，`strides` 一律由
/// `@core.contiguous_strides` 生成），所以这条分支在生产里只会走「不拷」那一侧。用例因此
/// 不钉「非连续也对」（本仓造不出来，见 `docs/limits.md`），而是钉**跳过拷贝之后不能顺手
/// 借输入当输出**——那才是这个改动唯一能引入的新错。

///|
test "s321 skipping the copy never aliases the output onto an input" {
  // 最省事的「不做拷贝」是把 `out` 直接指向 `a.data`，那样输出与输入同块内存：
  // 反向时 `acc_grad(a, ...)` 会把梯度加到自己身上，而且调用方改输出会悄悄改输入。
  let r : Int32 = 2
  let n_s : Int32 = 6
  let d : Int32 = 9
  let pdata = Array::makei(r * n_s, i => (i * 4 % 9).to_double() * 0.25 - 1.0)
  let vdata = Array::makei(n_s * d, i => (i * 6 % 11).to_double() * 0.125 - 0.5)
  let p = @tensor.Tensor::from_data(pdata, [r, n_s])
  let v = @tensor.Tensor::from_data(vdata, [n_s, d])
  let out = einsum("rs,sd->rd", p, v)
  // 写输出：输入必须一个元素都不动。
  out.data[0] = out.data[0] + 1000.0
  assert_eq(p.data[0], pdata[0])
  assert_eq(v.data[0], vdata[0])
  // 输入也不能被前向改写过（快路只读）。
  for i in 0..<(r * n_s) {
    assert_eq(p.data[i], pdata[i])
  }
  for i in 0..<(n_s * d) {
    assert_eq(v.data[i], vdata[i])
  }
}

///|
test "s321 the contiguous shortcut leaves the reference oracle and the fast path in step" {
  // 跳过拷贝是「用哪个缓冲区」的问题，不该动数值。这一条在连续输入上把 oracle、生产路径、
  // 以及「显式先 contiguous() 一遍再算」三者对齐——第三者是修复前的实际输入形态，若修复
  // 顺手改了什么（比如少了一次 dtype 舍入），这里就会分叉。
  let b_ : Int32 = 1
  let g : Int32 = 3
  let s : Int32 = 5
  let d : Int32 = 10
  let adata = Array::makei(b_ * g * s, i => (i * 3 % 7).to_double() * 0.5 - 1.5)
  let bdata = Array::makei(b_ * g * s * d, i => {
    (i * 9 % 5).to_double() * 0.25 - 0.5
  })
  let a = @tensor.Tensor::from_data(adata, [b_, g, s])
  let b = @tensor.Tensor::from_data(bdata, [b_, g, s, d])
  let fast = einsum("bgs,bgsd->bgd", a, b)
  let oracle = einsum_impl("bgs,bgsd->bgd", a, b, reference=true)
  let precopied = einsum("bgs,bgsd->bgd", a.contiguous(), b.contiguous())
  assert_eq(fast.shape, [b_, g, d])
  for i in 0..<(b_ * g * d) {
    assert_eq(fast.data[i], oracle.data[i])
    assert_eq(fast.data[i], precopied.data[i])
  }
}
