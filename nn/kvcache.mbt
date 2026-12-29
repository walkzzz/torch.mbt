///|
/// KV cache for incremental decoding: the growing `key` / `value` tensors one
/// attention layer keeps between steps, so a decoder does not recompute the whole
/// prefix for every new token.
///
/// Why this is a `nn` type and not an `ops` one: `ops` is stateless, and a cache
/// is nothing but state. The attention arithmetic stays in
/// `scaled_dot_product_attention_4d`; this file only owns "what has been appended
/// so far" and "which keys may the new rows see".
///
/// The shape is the 4-D one the kernel wants: `[B, H, S, Dh]`, `S` growing by `T`
/// per append. `B`, `H` and `Dh` are fixed by the first append, and a later append
/// that disagrees is refused — a cache silently mixing two shapes produces an
/// answer that is wrong in a way no shape error will ever report.
pub struct KVCache {
  mut keys : @tensor.Tensor?
  mut values : @tensor.Tensor?
  heads : Int32
  head_dim : Int32
}

///|
/// `heads` and `head_dim` are checked here rather than at the first `append`
/// because they describe the layer that owns the cache, and a cache built for the
/// wrong layer is wrong for its whole life.
pub fn KVCache::new(
  heads : Int32,
  head_dim : Int32,
) -> KVCache raise @core.TorchError {
  if heads < 1 {
    raise @core.InvalidArgument("KVCache needs at least one head, got \{heads}")
  }
  if head_dim < 1 {
    raise @core.InvalidArgument(
      "KVCache needs a positive head_dim, got \{head_dim}",
    )
  }
  // `keys: None` is the "nothing appended yet" state, not an empty tensor: an
  // empty `[B, H, 0, Dh]` needs a `B` the cache does not know until the first
  // append arrives.
  { keys: None, values: None, heads, head_dim, }
}

///|
/// Number of key/value positions held so far. This is the position of the *next*
/// token, which is exactly what `apply_rope(offset=…)` wants.
pub fn KVCache::len(self : KVCache) -> Int32 {
  match self.keys {
    None => 0
    Some(k) => k.shape[2]
  }
}

///|
/// Drops everything appended so far, keeping the layer's `heads` / `head_dim`.
/// A fresh sequence must not inherit the previous one's keys — that is a wrong
/// answer that looks like a memory leak, not like a shape error.
pub fn KVCache::reset(self : KVCache) -> Unit {
  self.keys = None
  self.values = None
}

///|
/// Appends one step of `[B, H, T, Dh]` keys and values. `T` may be more than 1
/// (prefill), and any batch/head/head-dim mismatch with what is already stored is
/// refused with the two shapes in the message.
pub fn KVCache::append(
  self : KVCache,
  keys : @tensor.Tensor,
  values : @tensor.Tensor,
) -> Unit raise @core.TorchError {
  if keys.rank() != 4 || values.rank() != 4 {
    raise @core.InvalidArgument(
      "KVCache::append expects [B, H, T, Dh] tensors, got \{@core.shape_to_str(keys.shape)}, \{@core.shape_to_str(values.shape)}",
    )
  }
  if keys.shape[1] != self.heads || keys.shape[3] != self.head_dim {
    raise @core.InvalidArgument(
      "KVCache::append got [\{keys.shape[0]}, \{keys.shape[1]}, \{keys.shape[2]}, \{keys.shape[3]}] for a cache of \{self.heads} heads × \{self.head_dim}",
    )
  }
  if values.shape[0] != keys.shape[0] ||
    values.shape[1] != keys.shape[1] ||
    values.shape[2] != keys.shape[2] {
    raise @core.ShapeMismatch(
      "KVCache::append needs matching key/value shapes, got \{@core.shape_to_str(keys.shape)} and \{@core.shape_to_str(values.shape)}",
    )
  }
  match (self.keys, self.values) {
    (Some(kept_k), Some(kept_v)) => {
      if kept_k.shape[0] != keys.shape[0] {
        raise @core.ShapeMismatch(
          "KVCache batch \{kept_k.shape[0]} cannot take a batch of \{keys.shape[0]}",
        )
      }
      // `concat` on axis 2 also carries the gradient of every earlier step, so a
      // cached decode can be backpropagated through the prefix it reuses.
      self.keys = Some(@ops.concat(kept_k, keys, dim=2))
      self.values = Some(@ops.concat(kept_v, values, dim=2))
    }
    _ => {
      self.keys = Some(keys)
      self.values = Some(values)
    }
  }
}

///|
/// The whole cached keys, `[B, H, S, Dh]`. Refused while empty: a decode step
/// that never appended anything would otherwise attend to nothing, and the
/// softmax of an empty key axis has no meaning to fall back on.
pub fn KVCache::keys(self : KVCache) -> @tensor.Tensor raise @core.TorchError {
  match self.keys {
    Some(k) => k
    None => raise @core.InvalidArgument("KVCache is empty, nothing to read")
  }
}

///|
/// The whole cached values, same shape contract as `keys`.
pub fn KVCache::values(self : KVCache) -> @tensor.Tensor raise @core.TorchError {
  match self.values {
    Some(v) => v
    None => raise @core.InvalidArgument("KVCache is empty, nothing to read")
  }
}

///|
/// Which keys may each of `t` new rows see, when `past` keys are already cached.
///
/// Row `i` is the token at absolute position `past + i`, so it may see keys
/// `0 ..< past + i` — that is causal alignment across the cache boundary. This is
/// the one place a cache can go quietly wrong, and it is wrong by exactly one:
/// `causal=true` inside `scaled_dot_product_attention_4d` cannot express this,
/// because it builds `col > row` for `S = T`, and here `S = past + T > T`.
///
/// `keep` (the caller's `[S]` padding mask, `1` = attend) is conjoined over the
/// whole key axis, so padding from earlier steps stays masked in later ones.
fn alignment_mask(
  t : Int32,
  past : Int32,
  total : Int32,
  keep : @tensor.Tensor?,
) -> @tensor.Tensor raise @core.TorchError {
  match keep {
    None => ()
    Some(m) =>
      if m.rank() != 1 || m.shape[0] != total {
        raise @core.InvalidArgument(
          "cached attention mask must be [\{total}] over all keys, got \{@core.shape_to_str(m.shape)}",
        )
      }
  }
  let data : Array[Double] = Array::make(t * total, 0.0)
  let mut row = 0
  while row < t {
    let mut kept = 0
    let mut col = 0
    while col < total {
      let aligned = col <= past + row
      let allowed = match keep {
        None => true
        Some(m) => m.data[col] != 0.0
      }
      if aligned && allowed {
        data[row * total + col] = 1.0
        kept = kept + 1
      }
      col = col + 1
    }
    // A row with nothing to attend to is refused here rather than answered with
    // the uniform distribution — same rule as `scaled_dot_product_attention_4d`.
    if kept == 0 {
      raise @core.InvalidArgument(
        "cached attention leaves query row \{row} with no key",
      )
    }
    row = row + 1
  }
  @tensor.Tensor::from_data(data, [t, total], dtype=@core.BOOL)
}
