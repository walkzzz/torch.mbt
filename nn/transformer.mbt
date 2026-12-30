///|
/// A pre-norm transformer encoder block over `[1, T, D]`.
///
/// `x = x + attn(norm1(x))` then `x = x + ff(norm2(x))`, where `ff` is the
/// two-layer `Linear -> ReLU -> Linear` feed-forward network. Both residual
/// branches reuse the ordinary ops, so the backward pass needs no special
/// case.
pub struct TransformerBlock {
  embed_dim : Int32
  ffn_dim : Int32
  norm1 : LayerNorm
  attn : MultiheadAttention
  norm2 : LayerNorm
  fc1 : Linear
  fc2 : Linear
}

///|
pub fn TransformerBlock::new(
  embed_dim : Int32,
  heads : Int32,
  ffn_dim~ : Int32 = 0,
  seed~ : Int32 = -1,
) -> TransformerBlock raise @core.TorchError {
  // `embed_dim` and `heads` are judged first, and by this layer, for two
  // separate reasons.
  //
  // Order: `ffn_dim` defaults to 0, which *means* "4 x embed_dim". With
  // `embed_dim = 0` the derived width is also 0, so the ffn judgement fired
  // first and reported "needs a positive ffn width" — about a parameter the
  // caller left at its default. Same shape as the `accum` family in 0.1.325:
  // the judgement is right, the sentence names the wrong argument.
  //
  // Blame: a bad `heads` reached `MultiheadAttention` and was reported under
  // that name. The reader wrote a `TransformerBlock`; sending them to a layer
  // they did not construct is what 0.1.327 fixed for `BatchNorm1d`.
  if embed_dim < 1 {
    raise @core.InvalidArgument(
      "TransformerBlock needs a positive embed_dim, got \{embed_dim}",
    )
  }
  if heads < 1 {
    raise @core.InvalidArgument("TransformerBlock needs at least one head")
  }
  let inner = if ffn_dim == 0 { 4 * embed_dim } else { ffn_dim }
  if inner < 1 {
    raise @core.InvalidArgument("TransformerBlock needs a positive ffn width")
  }
  // S199: 同 `MultiheadAttention` —— 原来是 `if seed < 0 { 307 } else { seed }`，
  // 默认构造永远同一初始化，且 `seed = 307` 是隐藏别名。
  let anchor = sub_layer_anchor(seed)
  {
    embed_dim,
    ffn_dim: inner,
    norm1: LayerNorm::new(embed_dim),
    attn: MultiheadAttention::new(
      embed_dim,
      heads,
      seed=sub_layer_seed(anchor, 0L),
    ),
    norm2: LayerNorm::new(embed_dim),
    fc1: Linear::new(embed_dim, inner, seed=sub_layer_seed(anchor, 8L)),
    fc2: Linear::new(inner, embed_dim, seed=sub_layer_seed(anchor, 10L)),
  }
}

///|
/// `[1, T, D]` in, `[1, T, D]` out.
pub fn TransformerBlock::apply(
  self : TransformerBlock,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() != 3 || x.shape[2] != self.embed_dim {
    raise @core.InvalidArgument(
      "TransformerBlock expects [1, T, \{self.embed_dim}], got \{@core.shape_to_str(x.shape)}",
    )
  }
  let attended = self.attn.apply(self.norm1.apply(x))
  let after_attn = @ops.add(x, attended)
  let t_len = x.shape[1]
  let flat = self.norm2.apply(after_attn).reshape([t_len, self.embed_dim])
  let hidden = self.fc1.apply(flat)
  let projected = self.fc2.apply(@ops.relu(hidden))
  let restored = projected.reshape([1, t_len, self.embed_dim])
  @ops.add(after_attn, restored)
}

///|
pub impl Module for TransformerBlock with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for TransformerBlock with fn parameters(self) {
  let out : Array[@tensor.Tensor] = []
  for p in (self.norm1 : &Module).parameters() {
    out.push(p)
  }
  for p in (self.attn : &Module).parameters() {
    out.push(p)
  }
  for p in (self.norm2 : &Module).parameters() {
    out.push(p)
  }
  for p in (self.fc1 : &Module).parameters() {
    out.push(p)
  }
  for p in (self.fc2 : &Module).parameters() {
    out.push(p)
  }
  out
}

///|
pub impl Module for TransformerBlock with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for TransformerBlock with fn name(self) {
  "TransformerBlock(d=\{self.embed_dim}, ffn=\{self.ffn_dim})"
}

///|
pub impl Module for TransformerBlock with fn parameter_names(self) {
  let out : Array[String] = []
  for n in prefix_names("norm1", (self.norm1 : &Module).parameter_names()) {
    out.push(n)
  }
  for n in prefix_names("attn", (self.attn : &Module).parameter_names()) {
    out.push(n)
  }
  for n in prefix_names("norm2", (self.norm2 : &Module).parameter_names()) {
    out.push(n)
  }
  for n in prefix_names("fc1", (self.fc1 : &Module).parameter_names()) {
    out.push(n)
  }
  for n in prefix_names("fc2", (self.fc2 : &Module).parameter_names()) {
    out.push(n)
  }
  out
}
