///|
/// Multi-head self-attention over a single `[1, T, D]` sequence.
///
/// Four projections (`q`, `k`, `v`, `out`) plus a split/merge pair: the
/// projected tensor is viewed as `[T, H, Dh]`, each head is sliced out with
/// `narrow`, attended with `scaled_dot_product_attention`, and the heads are
/// joined back with `concat`. No bespoke kernel is involved, so the backward
/// pass runs through the same autograd graph as everything else.
pub struct MultiheadAttention {
  heads : Int32
  head_dim : Int32
  q_proj : Linear
  k_proj : Linear
  v_proj : Linear
  out_proj : Linear
}

///|
pub fn MultiheadAttention::new(
  embed_dim : Int32,
  heads : Int32,
  seed~ : Int32 = -1,
) -> MultiheadAttention raise @core.TorchError {
  // `embed_dim = 0` slipped through the divisibility test below — `0 % heads`
  // is 0, so "divisible" was true — and then reached `Linear::new(0, 0)`. Named
  // here so the message names the layer the caller built wrong.
  if embed_dim < 1 {
    raise @core.InvalidArgument(
      "MultiheadAttention needs a positive embed_dim, got \{embed_dim}",
    )
  }
  if heads < 1 {
    raise @core.InvalidArgument("MultiheadAttention needs at least one head")
  }
  if embed_dim % heads != 0 {
    raise @core.InvalidArgument(
      "embed_dim \{embed_dim} must be divisible by heads \{heads}",
    )
  }
  // S199: 这里原来是 `if seed < 0 { 211 } else { seed }` —— 一个固定常数。
  // 它让默认构造的 `MultiheadAttention` 永远同一初始化（两层堆叠会逐位相同），
  // 也让 `seed = 211` 成了默认值的隐藏别名。派生的规则收进 `nn/seed.mbt`。
  let anchor = sub_layer_anchor(seed)
  {
    heads,
    head_dim: embed_dim / heads,
    q_proj: Linear::new(embed_dim, embed_dim, seed=sub_layer_seed(anchor, 0L)),
    k_proj: Linear::new(embed_dim, embed_dim, seed=sub_layer_seed(anchor, 2L)),
    v_proj: Linear::new(embed_dim, embed_dim, seed=sub_layer_seed(anchor, 4L)),
    out_proj: Linear::new(embed_dim, embed_dim, seed=sub_layer_seed(anchor, 6L)),
  }
}

///|
/// Splits `[T, D]` into `[1, T, Dh]` attention inputs, one per head.
fn split_heads(
  t : @tensor.Tensor,
  heads : Int32,
  head_dim : Int32,
) -> Array[@tensor.Tensor] raise @core.TorchError {
  let rows = t.shape[0]
  let per_head = t.reshape([rows, heads, head_dim])
  let out : Array[@tensor.Tensor] = []
  let mut h = 0
  while h < heads {
    out.push(@ops.narrow(per_head, 1, h, 1).reshape([1, rows, head_dim]))
    h = h + 1
  }
  out
}

///|
/// `x` is `[1, T, D]`; returns `out_proj(concat(heads))` of the same shape.
pub fn MultiheadAttention::apply(
  self : MultiheadAttention,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() != 3 || x.shape[0] != 1 {
    raise @core.InvalidArgument(
      "MultiheadAttention expects a [1, T, D] input, got \{@core.shape_to_str(x.shape)}",
    )
  }
  let t_len = x.shape[1]
  let flat = x.reshape([t_len, x.shape[2]])
  let q = split_heads(self.q_proj.apply(flat), self.heads, self.head_dim)
  let k = split_heads(self.k_proj.apply(flat), self.heads, self.head_dim)
  let v = split_heads(self.v_proj.apply(flat), self.heads, self.head_dim)
  let mut heads_acc = @ops.scaled_dot_product_attention(q[0], k[0], v[0])
  let mut h = 1
  while h < self.heads {
    let head = @ops.scaled_dot_product_attention(q[h], k[h], v[h])
    heads_acc = @ops.concat(heads_acc, head, dim=0)
    h = h + 1
  }
  // [H, T, Dh] -> [T, H, Dh] -> [T, D]
  let merged = @ops.permute(heads_acc, [1, 0, 2])
  let rows = merged.shape[0]
  let joined = merged.reshape([rows, self.heads * self.head_dim])
  self.out_proj.apply(joined).reshape([1, t_len, self.heads * self.head_dim])
}

///|
pub impl Module for MultiheadAttention with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for MultiheadAttention with fn parameters(self) {
  let out : Array[@tensor.Tensor] = []
  for p in (self.q_proj : &Module).parameters() {
    out.push(p)
  }
  for p in (self.k_proj : &Module).parameters() {
    out.push(p)
  }
  for p in (self.v_proj : &Module).parameters() {
    out.push(p)
  }
  for p in (self.out_proj : &Module).parameters() {
    out.push(p)
  }
  out
}

///|
pub impl Module for MultiheadAttention with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for MultiheadAttention with fn name(self) {
  "MultiheadAttention(h=\{self.heads}, d_head=\{self.head_dim})"
}
