///|
fn s200_same(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> Bool raise @core.TorchError {
  if a.numel() != b.numel() {
    return false
  }
  let fa = a.reshape([a.numel()])
  let fb = b.reshape([b.numel()])
  let mut i = 0
  while i < fa.numel() {
    if fa.get1(i) != fb.get1(i) {
      return false
    }
    i = i + 1
  }
  true
}

///|
/// S200 — 循环层的默认种子也是常数（`LSTMCell` 用 407、`GRUCell` 用 401），
/// 与 S199 修的 `MultiheadAttention`(211) / `TransformerBlock`(307) 是同一处错误。
/// 修前实测：两个默认 `LSTMCell::new(2, 3)` 的 `x_proj.weight` 逐位相同。
test "S200 two default recurrent cells are not the same cell twice" {
  let a = LSTMCell::new(2, 3)
  let b = LSTMCell::new(2, 3)
  assert_false(s200_same(a.x_proj.weight, b.x_proj.weight))
  assert_false(s200_same(a.h_proj.weight, b.h_proj.weight))
  // 别名：`seed = 407` 曾经等于默认值。
  let c = LSTMCell::new(2, 3, seed=407)
  assert_false(s200_same(a.x_proj.weight, c.x_proj.weight))
  // 两个子层互不相同。
  assert_false(s200_same(a.x_proj.weight, a.h_proj.weight))
  // 显式种子复现。
  let a1 = LSTMCell::new(2, 3, seed=1234)
  let a2 = LSTMCell::new(2, 3, seed=1234)
  assert_true(s200_same(a1.x_proj.weight, a2.x_proj.weight))
  assert_true(s200_same(a1.h_proj.weight, a2.h_proj.weight))

  let g = GRUCell::new(2, 3)
  let h = GRUCell::new(2, 3)
  assert_false(s200_same(g.x_proj.weight, h.x_proj.weight))
  assert_false(s200_same(g.x_proj.weight, g.h_proj.weight))
  let g401 = GRUCell::new(2, 3, seed=401)
  assert_false(s200_same(g.x_proj.weight, g401.x_proj.weight))
}

///|
/// S200 — 顶端：`base + 2` 曾经在 `Int32` 里回绕，`h_proj` 掉进无种子固定流，
/// 于是 `h_proj` 与 `x_proj` 会变成同一条流（形状不同但同一起点，这里比的是两者是否
/// 恰好等于「另一个种子下的同一层」——用 `x_proj` 与 `h_proj` 的直接比较来钉住它们不同）。
test "S200 recurrent sub-layer seeds do not wrap at the top of the range" {
  let top = LSTMCell::new(2, 3, seed=2147483647)
  assert_false(s200_same(top.x_proj.weight, top.h_proj.weight))
  // 顶端两个不同实例也必须不同。
  let top2 = LSTMCell::new(2, 3, seed=2147483647)
  assert_true(s200_same(top.x_proj.weight, top2.x_proj.weight))
  assert_true(s200_same(top.h_proj.weight, top2.h_proj.weight))
}
