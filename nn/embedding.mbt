///|
/// Lookup table: indices -> embedding vectors.
///
/// `apply` takes a tensor of indices (read as integers) of any rank and returns
/// `indices.shape ++ [dim]`, the layout a sequence model wants: a `[batch,
/// time]` index tensor becomes `[batch, time, dim]` without a reshape at the
/// call site.
///
/// The table is the only parameter. The gather and its scatter-add backward
/// live in `ops.embedding_gather`, so the IR executes exactly the same code
/// path instead of re-deriving it.
pub struct Embedding {
  weight : @tensor.Tensor
  num_embeddings : Int32
  dim : Int32
  padding_idx : Int32
}

///|
pub fn Embedding::new(
  num_embeddings : Int32,
  dim : Int32,
  seed~ : Int32 = -1,
  padding_idx~ : Int32 = -1,
) -> Embedding raise @core.TorchError {
  if num_embeddings < 1 || dim < 1 {
    raise @core.InvalidArgument(
      "Embedding needs positive sizes, got \{num_embeddings} rows and dim \{dim}",
    )
  }
  if padding_idx < -1 || padding_idx >= num_embeddings {
    raise @core.IndexOutOfBounds(
      "Embedding padding_idx \{padding_idx} outside [-1, \{num_embeddings}); -1 means no padding row",
    )
  }
  let bound = 1.0 / dim.to_double().sqrt()
  let weight = @tensor.uniform(
    [num_embeddings, dim],
    -bound,
    bound,
    requires_grad=true,
    seed~,
  )
  // The pad row starts at zero, as in PyTorch, so a position that is not a word
  // contributes nothing to a sum over the sequence. It is also the only row the
  // gradient never reaches (see `embedding_gather`), so it stays where this line
  // puts it.
  if padding_idx >= 0 {
    for d in 0..<dim {
      weight.set_at([padding_idx, d], 0.0)
    }
  }
  { weight, num_embeddings, dim, padding_idx, }
}

///|
/// The placeholder row this table reserves, or `-1` when every row is a word.
pub fn Embedding::padding(self : Embedding) -> Int32 {
  self.padding_idx
}

///|
/// The table itself, so a caller can inspect or export the vectors.
pub fn Embedding::table(self : Embedding) -> @tensor.Tensor {
  self.weight
}

///|
/// Copies vectors into the table, which is how a pretrained table gets
/// installed without sharing the caller's buffer.
pub fn Embedding::load_table(
  self : Embedding,
  table : @tensor.Tensor,
) -> Unit raise @core.TorchError {
  if table.shape != self.weight.shape {
    raise @core.ShapeMismatch(
      "Embedding table must be \{@core.shape_to_str(self.weight.shape)}, got \{@core.shape_to_str(table.shape)}",
    )
  }
  // The loader copies element by element, so the values themselves decide what
  // the table means: an `i32` or `bool` tensor would install integers as if
  // they were vectors.  Low-precision floats stay legal -- `f16` / `bf16` values
  // are exact in the `f32` weight, the same direction the checkpoint loader
  // documents.
  //
  // 这里不做 `dtype.cast_value`，因为它在这一行是恒等：`weight.dtype` 只可能是
  // `F32`（`Embedding::new` 走 `uniform` 的默认 dtype，S88 的用例断言了
  // `emb.table().dtype == @core.F32`），而通过上面那道检查的浮点表只有
  // `F32` / `F16` / `BF16`，后两者是 `F32` 的子集，`F32.cast_value` 对它们的值
  // 是恒等映射。**若将来给 `Embedding` 加低精度权重**（`new(dtype = F16)`），
  // 这行必须改成 `self.weight.dtype.cast_value(table.data[i])`：那时表的 `f32`
  // 值装不进 `f16` 权重，直接搬 Double 会留下「dtype 说 f16、data 是 f32 精度」
  // 的张量，序列化再读回就变值。
  if !table.dtype.is_float() {
    raise @core.InvalidArgument(
      "Embedding table must hold floating-point values, got \{table.dtype.to_str()}",
    )
  }
  for i in 0..<self.weight.numel() {
    self.weight.data[i] = table.data[i]
  }
  self.weight.mark_modified()
}

///|
pub fn Embedding::apply(
  self : Embedding,
  indices : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if indices.numel() == 0 {
    raise @core.InvalidArgument("Embedding needs at least one index")
  }
  @ops.embedding_gather(self.weight, indices, padding_idx=self.padding_idx)
}

///|
pub impl Module for Embedding with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for Embedding with fn parameters(self) {
  [self.weight]
}

///|
/// A lookup table behaves the same in training and inference, so this is a
/// no-op kept for trait symmetry.
pub impl Module for Embedding with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for Embedding with fn name(self) {
  "Embedding(\{self.num_embeddings}, \{self.dim})"
}

///|
pub impl Module for Embedding with fn parameter_names(self) {
  ignore(self)
  ["weight"]
}
