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
/// `[B, T, D]` -> `[B, H, T, Dh]`: the layout `scaled_dot_product_attention_4d`
/// wants, produced by reshape + one permute rather than H `narrow` + `concat`
/// round trips. The old per-head slicing turned a batched call into `4 * H` slices
/// and the `concat` that put them back was the same arithmetic as `permute`.
fn to_heads(
  t : @tensor.Tensor,
  heads : Int32,
  head_dim : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let b = t.shape[0]
  let len = t.shape[1]
  let per = t.reshape([b, len, heads, head_dim])
  @ops.permute(per, [0, 2, 1, 3])
}

///|
/// `[B, H, T, Dh]` -> `[B, T, D]`.
fn from_heads(
  t : @tensor.Tensor,
  heads : Int32,
  head_dim : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let b = t.shape[0]
  let len = t.shape[2]
  let merged = @ops.permute(t, [0, 2, 1, 3])
  merged.reshape([b, len, heads * head_dim])
}

///|
/// `x` is `[B, T, D]`; returns `out_proj(attention)` of the same shape.
///
/// The audit (`mtorch-缺口总清单-0.1.397.md`, G10) recorded that batch > 1 was
/// refused outright (`MultiheadAttention expects a [1, T, D] input`) and that
/// there was no mask parameter at all. Both are fixed here:
///
///   - `B` is whatever the caller passes; `B = 1` behaves exactly as before;
///   - `mask` is passed straight to `scaled_dot_product_attention_4d`, so a
///     `BOOL` mask means "keep" and a float mask is added to the scores;
///   - `causal` builds the strict lower-triangular mask, which is what a decoder
///     needs and what every caller was writing by hand as a `[T, T]` constant.
///
/// `mask` and `causal` are independent: passing both conjoins them, so a padding
/// mask plus causality works without the caller materialising the union.
pub fn MultiheadAttention::apply(
  self : MultiheadAttention,
  x : @tensor.Tensor,
  mask~ : @tensor.Tensor? = None,
  causal~ : Bool = false,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() != 3 {
    raise @core.InvalidArgument(
      "MultiheadAttention expects a [B, T, D] input, got \{@core.shape_to_str(x.shape)}",
    )
  }
  let b = x.shape[0]
  let t_len = x.shape[1]
  let d = x.shape[2]
  if d != self.heads * self.head_dim {
    raise @core.InvalidArgument(
      "MultiheadAttention expects a last axis of \{self.heads * self.head_dim}, got \{@core.shape_to_str(x.shape)}",
    )
  }
  let flat = x.reshape([b * t_len, d])
  let q = to_heads(
    self.q_proj.apply(flat).reshape([b, t_len, d]),
    self.heads,
    self.head_dim,
  )
  let k = to_heads(
    self.k_proj.apply(flat).reshape([b, t_len, d]),
    self.heads,
    self.head_dim,
  )
  let v = to_heads(
    self.v_proj.apply(flat).reshape([b, t_len, d]),
    self.heads,
    self.head_dim,
  )
  let ctx = @ops.scaled_dot_product_attention_4d(q, k, v, mask?, causal~)
  let joined = from_heads(ctx, self.heads, self.head_dim)
  self.out_proj.apply(joined.reshape([b * t_len, d])).reshape([b, t_len, d])
}

///|
/// One decode step against a `KVCache`: `x` is `[B, T, D]` (usually `T = 1`), the
/// new keys/values are appended, and the query rows attend to everything cached,
/// aligned causally across the cache boundary.
///
/// The identity that makes this checkable: feeding a sequence one token at a time
/// through `apply_cached` must reproduce `apply(x, causal=true)` on the whole
/// sequence, token for token. The natural mistakes — forgetting to append, using
/// `past` instead of `past + row` in the alignment, or resetting the cache between
/// steps — all keep the shapes legal and all break that identity.
///
/// `keep` is the caller's `[S]` mask over the *whole* key axis (`1` = attend), the
/// shape a padding mask has while decoding: left padding from the prefill must
/// stay masked for every later step, so the mask has to span `past + T`, not `T`.
pub fn MultiheadAttention::apply_cached(
  self : MultiheadAttention,
  x : @tensor.Tensor,
  cache : KVCache,
  keep~ : @tensor.Tensor? = None,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() != 3 {
    raise @core.InvalidArgument(
      "MultiheadAttention expects a [B, T, D] input, got \{@core.shape_to_str(x.shape)}",
    )
  }
  let b = x.shape[0]
  let t_len = x.shape[1]
  let d = x.shape[2]
  if d != self.heads * self.head_dim {
    raise @core.InvalidArgument(
      "MultiheadAttention expects a last axis of \{self.heads * self.head_dim}, got \{@core.shape_to_str(x.shape)}",
    )
  }
  let past = cache.len()
  let flat = x.reshape([b * t_len, d])
  let q = to_heads(
    self.q_proj.apply(flat).reshape([b, t_len, d]),
    self.heads,
    self.head_dim,
  )
  let k_new = to_heads(
    self.k_proj.apply(flat).reshape([b, t_len, d]),
    self.heads,
    self.head_dim,
  )
  let v_new = to_heads(
    self.v_proj.apply(flat).reshape([b, t_len, d]),
    self.heads,
    self.head_dim,
  )
  cache.append(k_new, v_new)
  let total = past + t_len
  let align = alignment_mask(t_len, past, total, keep)
  let ctx = @ops.scaled_dot_product_attention_4d(
    q,
    cache.keys(),
    cache.values(),
    mask=align,
    causal=false,
  )
  let joined = from_heads(ctx, self.heads, self.head_dim)
  self.out_proj.apply(joined.reshape([b * t_len, d])).reshape([b, t_len, d])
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
