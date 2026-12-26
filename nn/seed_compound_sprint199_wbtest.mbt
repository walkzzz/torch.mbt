///|
fn s199_same(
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
/// S199 — 复合层的默认种子。
///
/// 修前：`MultiheadAttention::new` 用 `if seed < 0 { 211 } else { seed }`，
/// 于是两个默认构造的注意力**逐位相同**（实测 `q_default_same = true`），
/// 堆叠两层等于把同一层复制两遍；而 `seed = 211` 又与不传 seed 得到同一个模型。
test "S199 two default attentions are not the same layer twice" {
  let a = MultiheadAttention::new(4, 2)
  let b = MultiheadAttention::new(4, 2)
  // 原缺陷：默认构造是同一个初始化。
  assert_false(s199_same(a.q_proj.weight, b.q_proj.weight))
  assert_false(s199_same(a.out_proj.weight, b.out_proj.weight))
  // 别名：显式 `seed = 211` 曾经等于默认值。
  let c = MultiheadAttention::new(4, 2, seed=211)
  assert_false(s199_same(a.q_proj.weight, c.q_proj.weight))
  // 四个子层之间也不能互相相同（同一条派生锚点，不同偏移）。
  assert_false(s199_same(a.q_proj.weight, a.k_proj.weight))
  assert_false(s199_same(a.q_proj.weight, a.out_proj.weight))
  // 显式种子仍然复现。
  let a1 = MultiheadAttention::new(4, 2, seed=9001)
  let a2 = MultiheadAttention::new(4, 2, seed=9001)
  assert_true(s199_same(a1.q_proj.weight, a2.q_proj.weight))
  assert_true(s199_same(a1.out_proj.weight, a2.out_proj.weight))
}

///|
/// S199 — 顶端：`base + 6` 也在 `Int32` 里回绕，`out_proj` 会掉进无种子固定流。
/// 修前 `seed = 2147483646` 时 `base + 2 / +4 / +6` 全部回绕成负数，
/// 于是 `k_proj`、`v_proj`、`out_proj` 三者**互相逐位相同**（都走同一条固定流）。
test "S199 sub-layer seeds do not wrap at the top of the range" {
  let top = MultiheadAttention::new(4, 2, seed=2147483646)
  assert_false(s199_same(top.k_proj.weight, top.v_proj.weight))
  assert_false(s199_same(top.k_proj.weight, top.out_proj.weight))
  assert_false(s199_same(top.v_proj.weight, top.out_proj.weight))
  // 四个子层全不同。
  let layers = [
    top.q_proj.weight,
    top.k_proj.weight,
    top.v_proj.weight,
    top.out_proj.weight,
  ]
  let mut i = 0
  while i < layers.length() {
    let mut j = i + 1
    while j < layers.length() {
      assert_false(s199_same(layers[i], layers[j]))
      j = j + 1
    }
    i = i + 1
  }
}

///|
/// S199 — 同一个魔法常数在 `TransformerBlock` 上是 `307`。
test "S199 two default transformer blocks are not the same block twice" {
  let a = TransformerBlock::new(4, 2, ffn_dim=8)
  let b = TransformerBlock::new(4, 2, ffn_dim=8)
  assert_false(s199_same(a.fc1.weight, b.fc1.weight))
  assert_false(s199_same(a.attn.q_proj.weight, b.attn.q_proj.weight))
  // block 自己的子层之间也不同（attn 的锚点偏移 0，fc1 是 8）。
  assert_false(s199_same(a.attn.q_proj.weight, a.fc1.weight))
  // 显式种子复现。
  let c = TransformerBlock::new(4, 2, ffn_dim=8, seed=4242)
  let d = TransformerBlock::new(4, 2, ffn_dim=8, seed=4242)
  assert_true(s199_same(c.fc1.weight, d.fc1.weight))
  assert_true(s199_same(c.attn.out_proj.weight, d.attn.out_proj.weight))
}
